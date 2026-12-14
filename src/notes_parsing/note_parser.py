import re
from pathlib import Path
import frontmatter

# התאם לשמות המדויקים של ה-Properties אצלך ב-Obsidian
PROP_KEYS = {
    "topic": ["topic", "נושא"],
    "lecturer": ["lecturer", "מרצה"],
    "created": ["created", "date", "תאריך"],
    "related": ["related", "related_topics", "נושאים קשורים", "tags"],
}

CALLOUT_TYPES = {
    ("abstract", ""): "definition",
    ("attention", ""): "remark",
    ("note", ""): "theorem",
    ("note", "-"): "proof",
}


def clean_wikilinks(text: str) -> str:
    text = re.sub(r"%%.*?%%", "", text, flags=re.DOTALL)
    text = re.sub(r"!\[\[.*?\]\]", "", text)
    text = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    return text.strip()


def _get_first_prop(fm: dict, keys: list[str], default=None):
    for k in keys:
        if k in fm and fm[k] is not None:
            return fm[k]
    return default


def _normalize_list(val) -> list[str]:
    if not val:
        return []
    if isinstance(val, str):
        return [clean_wikilinks(val)]
    return [clean_wikilinks(str(item)) for item in val if item]


def _strip_blockquote(lines: list[str]) -> str:
    return "\n".join(re.sub(r"^>\s?", "", line) for line in lines).strip()


def extract_metadata(md_file: Path, vault_root: Path, fm: dict) -> dict:
    parts = md_file.relative_to(vault_root).parts
    year = parts[0] if len(parts) > 3 else "unknown"
    semester = parts[1] if len(parts) > 3 else "unknown"
    course = parts[2] if len(parts) > 3 else md_file.parent.name

    raw_topic = _get_first_prop(fm, PROP_KEYS["topic"], md_file.stem)
    raw_lecturer = _get_first_prop(fm, PROP_KEYS["lecturer"], "unknown")
    raw_created = _get_first_prop(fm, PROP_KEYS["created"], "")
    raw_related = _get_first_prop(fm, PROP_KEYS["related"], [])

    return {
        "year": year,
        "semester": semester,
        "course": course,
        "topic": clean_wikilinks(str(raw_topic)),
        "lecturer": clean_wikilinks(str(raw_lecturer)),
        "created_at": str(raw_created),
        "related_topics": _normalize_list(raw_related),
        "source": str(md_file.relative_to(vault_root)),
    }


def parse_file(md_file: Path, vault_root: Path) -> list[dict]:
    post = frontmatter.load(md_file)
    base_meta = extract_metadata(md_file, vault_root, post.metadata)
    lines = post.content.splitlines()

    lecture, subtopic = "", ""
    chunks = []
    i = 0

    while i < len(lines):
        line = lines[i]

        if line.startswith("## "):
            lecture = line[3:].strip()
            subtopic = ""
            i += 1
            continue

        if line.startswith("### "):
            subtopic = line[4:].strip()
            i += 1
            continue

        match = re.match(r"^>\s*\[!(abstract|attention|note)\](-?)\s*(.*)", line)
        if match:
            raw_type, fold_sign, title = match.groups()
            block_type = CALLOUT_TYPES.get((raw_type, fold_sign), raw_type)

            body_lines = []
            i += 1
            while i < len(lines) and lines[i].startswith(">"):
                body_lines.append(lines[i])
                i += 1

            content = clean_wikilinks(_strip_blockquote(body_lines))
            if not content:
                continue

            header_prefix = f"קורס: {base_meta['course']} | נושא: {base_meta['topic']}"
            if lecture:
                header_prefix += f" | {lecture}"
            if subtopic:
                header_prefix += f" > {subtopic}"

            # חיבור הוכחה ([!note]-) למשפט ([!note]) שמעליה באותו תת-נושא
            if (
                block_type == "proof"
                and chunks
                and chunks[-1]["metadata"]["type"] == "theorem"
                and chunks[-1]["metadata"]["subtopic"] == subtopic
            ):
                chunks[-1]["text"] += f"\n\nהוכחה ({title or 'ללא כותרת'}):\n{content}"
                chunks[-1]["metadata"]["has_proof"] = True
            else:
                label = f"{block_type}: {title}" if title else block_type
                chunks.append({
                    "text": f"{header_prefix}\n[{label}]\n{content}",
                    "metadata": {
                        **base_meta,
                        "lecture": lecture,
                        "subtopic": subtopic,
                        "type": block_type,
                        "title": title,
                        "has_proof": False,
                    },
                })
            continue

        i += 1

    return chunks