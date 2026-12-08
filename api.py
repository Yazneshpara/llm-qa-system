import logging
import shutil
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from qa.autotest import generate_eval_items
from qa.checks import check_grounding
from qa.config import get_settings
from qa.evaluation import evaluate_item, summarize
from qa.llm import OpenAIChat, OpenAIEmbedder
from qa.loaders import MAX_UPLOAD_BYTES, SUPPORTED_SUFFIXES, read_document, safe_name
from qa.rag import QAPipeline, ensure_index
from qa.store import SearchResult, VectorStore

STATIC_DIR = Path(__file__).resolve().parent / "static"
log = logging.getLogger("uvicorn.error")
state = {}
jobs = {}
index_lock = threading.Lock()


def make_embedder(settings):
    return OpenAIEmbedder(settings.embed_model)


def make_chat(settings, model):
    return OpenAIChat(model, temperature=settings.temperature)


def build_pipeline(settings, ingest=True):
    embedder = make_embedder(settings)
    if ingest:
        store, rebuilt = ensure_index(settings, embedder)
        log.info("%s index with %d chunks", "Built a new" if rebuilt else "Reusing the", len(store))
    else:
        store = VectorStore.load(settings.index_dir)
    llm = make_chat(settings, settings.chat_model)
    return QAPipeline(store, embedder, llm, settings.top_k, hybrid=settings.hybrid)


def start_pipeline(settings):
    return build_pipeline(settings, ingest=settings.auto_ingest)


def try_start(settings):
    try:
        state["pipeline"] = start_pipeline(settings)
        state["error"] = None
        return True
    except Exception as exc:
        state["error"] = str(exc)
        log.error("Could not load the index: %s", exc)
        return False


def keep_retrying(settings, stop, first_delay=5, max_delay=60):
    delay = first_delay
    while not stop.wait(delay):
        log.info("Trying to load the index again")
        if try_start(settings):
            log.info("Index loaded")
            return
        delay = min(delay * 2, max_delay)


def reindex():
    settings = state["settings"]
    with index_lock:
        pipeline = build_pipeline(settings, ingest=True)
        state["pipeline"] = pipeline
        state["error"] = None
    return pipeline


@asynccontextmanager
async def lifespan(app):
    settings = get_settings()
    settings.docs_dir.mkdir(parents=True, exist_ok=True)
    state["settings"] = settings
    stop = threading.Event()
    if not try_start(settings):
        threading.Thread(target=keep_retrying, args=(settings, stop), daemon=True).start()
    yield
    stop.set()
    state.clear()


app = FastAPI(title="LLM QA System", version="0.4.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class Source(BaseModel):
    id: str
    source: str
    score: float
    text: str


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]


class CheckRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(min_length=1, max_length=10000)
    source_ids: list[str] = Field(default_factory=list, max_length=20)


class EvaluationRequest(BaseModel):
    questions: int = Field(default=10, ge=2, le=30)


def require_pipeline():
    pipeline = state.get("pipeline")
    if pipeline is None:
        raise HTTPException(status_code=503, detail=state.get("error") or "The index is not loaded yet.")
    return pipeline


def documents_payload():
    settings = state["settings"]
    pipeline = state.get("pipeline")
    counts = {}
    if pipeline:
        for chunk in pipeline.store.chunks:
            counts[chunk.source] = counts.get(chunk.source, 0) + 1
    documents = []
    for path in sorted(settings.docs_dir.iterdir()) if settings.docs_dir.exists() else []:
        if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in SUPPORTED_SUFFIXES:
            documents.append({"name": path.name, "size": path.stat().st_size, "chunks": counts.get(path.name, 0)})
    return {"documents": documents, "supported": sorted(SUPPORTED_SUFFIXES), "max_bytes": MAX_UPLOAD_BYTES}


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    pipeline = state.get("pipeline")
    settings = state.get("settings")
    return {
        "status": "ok",
        "index_loaded": pipeline is not None,
        "chunks": len(pipeline.store) if pipeline else 0,
        "documents": pipeline.store.sources if pipeline else [],
        "chat_model": settings.chat_model if settings else None,
        "error": state.get("error"),
    }


@app.get("/ready")
def ready():
    if state.get("pipeline") is None:
        return JSONResponse({"ready": False, "error": state.get("error")}, status_code=503)
    return {"ready": True}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    pipeline = require_pipeline()
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="question must not be blank")
    try:
        return pipeline.ask(request.question).to_dict()
    except Exception as exc:
        log.exception("Answering failed")
        raise HTTPException(status_code=502, detail=f"The model call failed: {exc}") from exc


@app.post("/check")
def check(request: CheckRequest):
    pipeline = require_pipeline()
    by_id = {c.id: c for c in pipeline.store.chunks}
    results = [SearchResult(by_id[i], 0.0) for i in request.source_ids if i in by_id]
    judge = make_chat(state["settings"], state["settings"].judge_model)
    try:
        return check_grounding(judge, request.question, request.answer, results)
    except Exception as exc:
        log.exception("Grounding check failed")
        raise HTTPException(status_code=502, detail=f"The check failed: {exc}") from exc


@app.get("/documents")
def list_documents():
    return documents_payload()


@app.post("/documents")
def upload_documents(files: list[UploadFile] = File(...)):
    settings = state["settings"]
    added, errors = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for upload in files:
            name = safe_name(upload.filename)
            suffix = Path(name).suffix.lower()
            if suffix not in SUPPORTED_SUFFIXES:
                errors.append({"name": upload.filename, "error": "Only PDF, Word (.docx), .txt and .md files are supported."})
                continue
            data = upload.file.read(MAX_UPLOAD_BYTES + 1)
            if len(data) > MAX_UPLOAD_BYTES:
                errors.append({"name": upload.filename, "error": "The file is larger than 25 MB."})
                continue
            temp_path = Path(tmp) / name
            temp_path.write_bytes(data)
            try:
                text = read_document(temp_path)
            except Exception as exc:
                errors.append({"name": upload.filename, "error": f"Could not read it: {exc}"})
                continue
            if not text.strip():
                errors.append({"name": upload.filename, "error": "No text found. Scanned PDFs need OCR before they can be used."})
                continue
            shutil.move(str(temp_path), settings.docs_dir / name)
            added.append(name)
    if added:
        try:
            reindex()
        except Exception as exc:
            log.exception("Indexing failed")
            raise HTTPException(status_code=502, detail=f"The files were saved but indexing failed: {exc}") from exc
    if not added and errors:
        return JSONResponse({"added": [], "errors": errors, **documents_payload()}, status_code=400)
    return {"added": added, "errors": errors, **documents_payload()}


@app.delete("/documents/{name}")
def delete_document(name: str):
    settings = state["settings"]
    docs_dir = settings.docs_dir.resolve()
    path = (docs_dir / name).resolve()
    if path.parent != docs_dir or not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise HTTPException(status_code=404, detail="Document not found.")
    path.unlink()
    try:
        reindex()
    except Exception as exc:
        log.exception("Indexing failed")
        raise HTTPException(status_code=502, detail=f"The file was removed but indexing failed: {exc}") from exc
    return documents_payload()


def run_evaluation_job(job_id, total):
    job = jobs[job_id]
    settings = state["settings"]
    try:
        pipeline = require_pipeline()
        judge = make_chat(settings, settings.judge_model)
        job["stage"] = "Writing test questions from your documents"
        items = generate_eval_items(judge, pipeline.store, total)
        job["total"] = len(items)
        job["stage"] = "Asking the questions and checking every answer"
        results = []
        for item in items:
            result = evaluate_item(item, pipeline, judge, pipeline.embedder)
            results.append(result)
            job["items"].append(asdict(result))
            job["done"] = len(results)
        job["summary"] = summarize(results)
        job["status"] = "finished"
        job["stage"] = "Finished"
    except HTTPException as exc:
        job["status"], job["error"] = "failed", exc.detail
    except Exception as exc:
        log.exception("Evaluation failed")
        job["status"], job["error"] = "failed", str(exc)
    finally:
        job["finished_at"] = time.time()


@app.post("/evaluations")
def start_evaluation(request: EvaluationRequest):
    pipeline = require_pipeline()
    if len(pipeline.store) == 0:
        raise HTTPException(status_code=400, detail="Upload at least one document before running a test.")
    if any(j["status"] == "running" for j in jobs.values()):
        raise HTTPException(status_code=409, detail="A test is already running. Wait for it to finish.")
    for old in [k for k, j in jobs.items() if j["status"] != "running"][:-4]:
        jobs.pop(old, None)
    job_id = uuid.uuid4().hex[:12]
    jobs[job_id] = {
        "id": job_id,
        "status": "running",
        "stage": "Starting",
        "done": 0,
        "total": request.questions,
        "items": [],
        "summary": None,
        "error": None,
        "started_at": time.time(),
    }
    threading.Thread(target=run_evaluation_job, args=(job_id, request.questions), daemon=True).start()
    return jobs[job_id]


@app.get("/evaluations/{job_id}")
def get_evaluation(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Test run not found.")
    return job
