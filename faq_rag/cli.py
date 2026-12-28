import argparse

from faq_rag import config


def _ask_loop():
    from faq_rag.generation.llm import answer
    from faq_rag.retrieval.search import get_retriever
    retrieve = get_retriever()

    while True:
        question = input("\nسؤال (خروج: exit): ")
        if question.strip() == "exit":
            break
        print(answer(question, retrieve(question)))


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