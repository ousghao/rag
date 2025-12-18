import sys

from rag_app.embeddings_store import load_vectorstore
from rag_app.llm_loader import load_llm
from rag_app.rag_chain import build_retriever, build_rag_chain


def main() -> None:
    print("Starting RAG CLI. Loading resources...")
    vect = load_vectorstore()
    retriever = build_retriever(vect)
    llm = load_llm()
    qa = build_rag_chain(llm, retriever)

    print("Ready. Type questions (or 'exit' to quit).")
    while True:
        try:
            q = input("Q: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if q.lower() in {"exit", "quit"}:
            print("Bye.")
            break
        if not q:
            continue
        res = qa.run(q)
        print("A:")
        print(res)
        print("---")


if __name__ == "__main__":
    main()
