import json
from collections import Counter
from pathlib import Path
from notes_parsing.note_parser import parse_file

IGNORE_DIRS = {".obsidian", ".git", ".trash", "templates", "_system"}

def find_markdown_files(vault_root: Path) -> list[Path]:
    return [
        md_file
        for md_file in sorted(vault_root.rglob("*.md"))
        if not any(part in IGNORE_DIRS for part in md_file.parts)
    ]

def scan_and_parse_vault(vault_path: str, output_json: str = "parsed_chunks.json"):
    vault_root = Path(vault_path)
    md_files = find_markdown_files(vault_root)

    all_chunks = []
    errors = []

    for md_file in md_files:
        try:
            all_chunks.extend(parse_file(md_file, vault_root))
        except Exception as e:
            errors.append((str(md_file), str(e)))

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    type_counts = Counter(c["metadata"]["type"] for c in all_chunks)
    print(f"Scanned files: {len(md_files) - len(errors)} / {len(md_files)}")
    print(f"Chunks: {len(all_chunks)}")
    print(f"Types: {dict(type_counts)}")
    if errors:
        print(f"Errors: {errors}")

if __name__ == "__main__":
    vault_path = input("Enter your vault path:")
    scan_and_parse_vault(vault_path)