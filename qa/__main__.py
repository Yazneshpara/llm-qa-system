import argparse
import sys

from .config import get_settings


def cmd_ingest(args, settings):
    from .llm import OpenAIEmbedder
    from .loaders import load_documents
    from .rag import build_index

    docs = load_documents(settings.docs_dir)
    if not docs:
        raise ValueError(f"No supported documents found in {settings.docs_dir}")
    store = build_index(settings, OpenAIEmbedder(settings.embed_model), docs)
    sources = sorted({c.source for c in store.chunks})
    print(f"Indexed {len(store)} chunks from {len(sources)} documents into {settings.index_dir}")
    for source in sources:
        print(f"  {source}")
    return 0


def print_answer(answer, show_sources):
    print(f"\n{answer.text}\n")
    if show_sources and answer.sources:
        print("Sources:")
        for result in answer.sources:
            print(f"  {result.score:.3f}  {result.chunk.id}")
        print()


def cmd_ask(args, settings):
    from .rag import load_pipeline

    pipeline = load_pipeline(settings)
    print_answer(pipeline.ask(" ".join(args.question)), args.sources)
    return 0


def cmd_chat(args, settings):
    from .rag import load_pipeline

    pipeline = load_pipeline(settings)
    print("Ask a question about your documents. Type exit or press Ctrl+D to quit.")
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"exit", "quit"}:
            return 0
        if question:
            print_answer(pipeline.ask(question), args.sources)


def cmd_eval(args, settings):
    from .evaluation import load_eval_set, run_evaluation, save_report
    from .llm import OpenAIChat
    from .rag import load_pipeline

    pipeline = load_pipeline(settings)
    items = load_eval_set(args.eval_set or settings.eval_set)
    judge_llm = OpenAIChat(settings.judge_model, temperature=settings.temperature)

    def progress(i, total, result):
        status = "PASS" if result.passed else "FAIL"
        print(f"[{i:>2}/{total}] {status}  {result.question}")

    print(f"Evaluating {len(items)} questions with {settings.chat_model}\n")
    report = run_evaluation(items, pipeline, judge_llm, pipeline.embedder, progress)
    meta = {
        "chat_model": settings.chat_model,
        "judge_model": settings.judge_model,
        "embed_model": settings.embed_model,
        "top_k": settings.top_k,
        "hybrid_search": settings.hybrid,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
    }
    json_path, md_path = save_report(report, settings.reports_dir, meta)

    print("\nSummary")
    for key, value in report.summary.items():
        print(f"  {key:<22} {value if value is not None else 'n/a'}")
    print(f"\nReport saved to {md_path}")

    pass_rate = report.summary["pass_rate"] or 0.0
    if args.min_pass_rate is not None and pass_rate < args.min_pass_rate:
        print(f"\nFailed: pass rate {pass_rate:.2f} is below the required {args.min_pass_rate:.2f}")
        return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m qa", description="Question answering over your documents")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="build the search index from the documents folder")

    ask = sub.add_parser("ask", help="answer a single question")
    ask.add_argument("question", nargs="+")
    ask.add_argument("--sources", action="store_true", help="show the chunks that were used")

    chat = sub.add_parser("chat", help="ask questions in a loop")
    chat.add_argument("--sources", action="store_true", help="show the chunks that were used")

    evaluate = sub.add_parser("eval", help="run the evaluation set and save a report")
    evaluate.add_argument("--eval-set", help="path to a JSONL file of test questions")
    evaluate.add_argument("--min-pass-rate", type=float, help="exit with code 1 if the pass rate is lower than this, between 0 and 1")

    args = parser.parse_args(argv)
    settings = get_settings()
    handlers = {"ingest": cmd_ingest, "ask": cmd_ask, "chat": cmd_chat, "eval": cmd_eval}
    try:
        return handlers[args.command](args, settings)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
