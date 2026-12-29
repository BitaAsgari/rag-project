import argparse

from faq_rag import config


def _ask_loop():
    from faq_rag.pipeline import ask
    from faq_rag.retrieval.search import get_retriever
    retrieve = get_retriever()

    while True:
        question = input("\nسؤال (خروج: exit): ")
        if question.strip() == "exit":
            break
        print(ask(question, retrieve))


def main():
    parser = argparse.ArgumentParser(prog="faq-rag")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="build the vector database")
    sub.add_parser("ask", help="ask questions interactively")
    synth = sub.add_parser("synth", help="generate synthetic test questions")
    synth.add_argument("--n", type=int, default=3, help="questions per chunk")
    synth.add_argument("--limit", type=int, default=None, help="only this many chunks")
    ev = sub.add_parser("eval", help="evaluate retrieval on the synthetic set")
    ev.add_argument("--k", type=int, default=config.TOP_K)
    gen = sub.add_parser("eval-gen", help="evaluate answers with RAGAS")
    gen.add_argument("--n", type=int, default=20, help="number of questions")
    gen.add_argument("--pause", type=float, default=10, help="seconds between questions")
    serve = sub.add_parser("serve", help="run the OpenAI-compatible API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.command == "build":
        from faq_rag.retrieval.store import build_index

        print("rows indexed:", build_index())
    elif args.command == "ask":
        _ask_loop()
    elif args.command == "synth":
        from faq_rag.evaluation.synthetic import generate_synthetic

        generate_synthetic(n_per_chunk=args.n, limit=args.limit)
    elif args.command == "eval":
        from faq_rag.evaluation.retrieval_eval import evaluate_retrieval

        evaluate_retrieval(k=args.k)
    elif args.command == "eval-gen":
        from faq_rag.evaluation.generation_eval import evaluate_generation

        evaluate_generation(n=args.n, pause=args.pause)
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("faq_rag.api:app", host=args.host, port=args.port)