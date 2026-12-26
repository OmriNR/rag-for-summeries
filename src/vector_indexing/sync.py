import hashlib
import threading
import time
from pathlib import Path

from triton.backends.amd.compiler import file_hash

from notes_parsing.note_parser import parse_file
from notes_parsing.vault_scanner import find_markdown_files
from vector_indexing.vector_store import NotesVectorStore

INDEX_VERSION = "1"

class VaultSync:
    def __init__(self, store: NotesVectorStore, vault_path: str):
        self.store = store
        self.vault_root = Path(vault_path)
        self._indexed = store.indexed_files()
        self._seen: dict[str, tuple[str, int]] = {}

    def sync(self) -> None:
        files = {str(f.relative_to(self.vault_root)): f for f in find_markdown_files(self.vault_root)}
        if not files:
            print(f"[sync] no notes found in {self.vault_root}, skipping")
            return

        for source, path in files.items():
            try:
                self._sync_file(source, path)
            except FileNotFoundError:
                continue
            except Exception as e:
                print(f"[sync] failed on {source}: {e}")

        for source in self._indexed.keys() - files.keys():
            self.store.delete_by_source(source)
            del self._indexed[source]
            self._seen.pop(source, None)
            print(f"[sync] deleted {source}")

    def _sync_file(self, source: str, path: Path) -> None:
        stat = path.stat()
        fingerprint = (stat.st_mtime_ns, stat.st_size)
        if self._seen.get(source) == fingerprint:
            return

        file_hash = hashlib.sha256(INDEX_VERSION.encode() + path.read_bytes()).hexdigest()
        if self._indexed.get(source) != file_hash:
            try:
                chunks = parse_file(path, self.vault_root)
            except Exception:
                self._seen[source] = fingerprint  # retry only after the next edit
                raise
            for chunk in chunks:
                chunk["metadata"]["file_hash"] = file_hash
            self.store.replace_source(source, chunks)
            self._indexed[source] = file_hash
            print(f"[sync] indexed {source} ({len(chunks)} chunks)")
        self._seen[source] = fingerprint

    def watch(self, interval: float = 10) -> None:
        def loop():
            while True:
                time.sleep(interval)
                try:
                    self.sync()
                except Exception as e:
                    print(f"[sync] {e}")