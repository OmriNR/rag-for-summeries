import os

from llm.rag_pipeline import RAGPipeline
from vector_indexing.sync import VaultSync
from vector_indexing.vector_store import NotesVectorStore


def main():
    store = NotesVectorStore()
    vault = VaultSync(store, os.environ["VAULT_PATH"])
    vault.sync()
    vault.watch(interval=float(os.getenv("SYNC_INTERVAL", "10")))

    rag = RAGPipeline(store)
    print("Ready. Ask a question (Ctrl+D to quit).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        try:
            result = rag.ask(question)
            for token in result["stream"]:
                print(token, end="", flush=True)
            print()
            for s in result["sources"]:
                print(f"  - {s['source']} | {s['lecture']} > {s['subtopic']}")
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
