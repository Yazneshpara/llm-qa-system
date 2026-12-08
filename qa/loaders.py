import logging
import re
from pathlib import Path

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf", ".docx"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

log = logging.getLogger(__name__)


def read_pdf(path):
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError("this PDF is password protected") from exc
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(p for p in pages if p)


def read_docx(path):
    import docx

    document = docx.Document(str(path))
    blocks = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = (paragraph.style.name or "").lower() if paragraph.style is not None else ""
        if style == "title":
            blocks.append(f"# {text}")
        elif style.startswith("heading"):
            level = style.split()[-1]
            depth = int(level) + 1 if level.isdigit() else 2
            blocks.append(f"{'#' * min(depth, 6)} {text}")
        else:
            blocks.append(text)
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                blocks.append(", ".join(cells))
    return "\n\n".join(blocks)


def read_text(path):
    data = Path(path).read_bytes()
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def read_document(path):
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return read_pdf(path)
    if suffix == ".docx":
        return read_docx(path)
    if suffix in {".txt", ".md"}:
        return read_text(path)
    raise ValueError(f"{suffix or 'this file type'} is not supported")


def safe_name(filename):
    name = Path(filename or "").name
    suffix = Path(name).suffix.lower()
    stem = re.sub(r"[^A-Za-z0-9._ -]+", "_", Path(name).stem).strip(" ._")[:100] or "document"
    return f"{stem}{suffix}"


def load_documents(docs_dir):
    docs_dir = Path(docs_dir)
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"Documents folder not found: {docs_dir}")
    docs = {}
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file() or path.name.startswith(".") or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        try:
            docs[path.relative_to(docs_dir).as_posix()] = read_document(path)
        except Exception as exc:
            log.warning("Skipping %s: %s", path.name, exc)
    return docs
