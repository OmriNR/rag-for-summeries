import json
from pathlib import Path
from vector_store import NotesVectorStore

def build_index(json_path: str = "parsed_chunks.json"):
    chunks = json.loads(Path(json_path).read_text(encoding="utf-8"))
    print(f"Loaded {len(chunks)} chunks")

    store = NotesVectorStore()
    store.index_chunks(chunks)

if __name__ == "__main__":
    build_index()