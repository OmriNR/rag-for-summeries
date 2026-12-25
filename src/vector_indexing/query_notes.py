from vector_indexing.vector_store import NotesVectorStore


def main():
    store = NotesVectorStore()

    results = store.search(
        query="מה ההגדרה של התכנסות במידה שווה?",
        limit=3,
        # אפשר להפעיל סינונים לפי הצורך:
        course="אינפי 2",
        block_type="definition",
    )

    for i, res in enumerate(results, 1):
        print(f"#{i} | rerank: {res.get('rerank_score', float('nan')):.3f} | rrf: {res['score']:.3f} | {res['course']} | {res['lecture']} > {res['subtopic']} ({res['type']})")
        print(res["text"])
        print("-" * 60)


if __name__ == "__main__":
    main()