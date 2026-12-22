"""Which papers in the index have a given author.

A search for passages would also find people who are only cited, and shows only the best few. So
this reads the start of every indexed PDF, up to the abstract, and looks for the name there.
"""
import json
import re
from pathlib import Path

ABOUT_AUTHORS = re.compile(r"\b(authors?|authored|co-?authors?|wrote|written by|(?:papers?|articles?) (?:by|from|of))\b", re.I)
END_OF_AUTHORS = re.compile(r"\babstract\b|\bpurpose\s*[.:]", re.I)
SHORT_PAGE = 1000  # a first page without an abstract heading is a title page if it is this short
NAMES = """Does the question ask for papers by a certain author? Give the names of the authors it asks for,
copied from the question. Give no names if it asks about something else."""
SCHEMA = {"type": "object", "required": ["names"], "properties": {
    "names": {"type": "array", "maxItems": 3, "items": {"type": "string"}}}}


def names_asked(question: str, chat_with, tries: int = 2) -> list[str]:
    """The names, each checked to be in the question. Empty if no author is named."""
    rejected = ""
    for _ in range(tries):
        names = [n.strip() for n in chat_with(NAMES, f"Question: {question}{rejected}", SCHEMA)["names"] if n.strip()]
        wrong = [n for n in names if not re.search(rf"\b{re.escape(n)}\b", question, re.I)]
        if not wrong:
            return names
        rejected = f"\n\nYour last answer was rejected: {wrong} is not written in the question."
    raise ValueError(f"No author name from the question after {tries} tries. Last problem: {wrong}")


def first_pages(index_dir: Path) -> dict[str, str]:
    """The start of each indexed PDF."""
    path = index_dir / "vectors" / "chunks.jsonl"
    if not path.exists():
        raise FileNotFoundError("No index yet. Run scripts/index.py first.")
    pages = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            chunk = json.loads(line)
            if chunk["path"].lower().endswith(".pdf") and chunk["section"] == "page 1":
                pages.setdefault(chunk["path"], " ".join(chunk["text"].split()))
    return pages


def author_part(page: str) -> str | None:
    """Title, authors and affiliations, or None if it is not clear where they end."""
    if end := END_OF_AUTHORS.search(page):
        return page[:end.start()]
    return page if len(page) <= SHORT_PAGE else None


def find_papers(names: list[str], pages: dict[str, str]) -> dict:
    found, unread = [], []
    for path in sorted(pages, key=lambda p: Path(p).name.lower()):
        part = author_part(pages[path])
        if part is None:
            unread.append(Path(path).name)
            continue
        # PDFs glue the affiliation mark to a name ("Smitha" for Smith, affiliation a)
        hits = [re.search(rf"\b{re.escape(name)}(?=[a-e]?(?![A-Za-z]))[^,;\d*\[]{{0,40}}", part, re.I) for name in names]
        if all(hits):
            at = hits[0].start()
            found.append((Path(path).name, [h.group().strip() for h in hits],
                          part[max(0, at - 60):at + 120].strip()))
    lines = [f"Read as: papers with {' and '.join(names)} in the author part of the first page",
             f"{len(found)} of {len(pages)} papers in the index, sorted by file name:"]
    for i, (name, full, evidence) in enumerate(found, 1):
        lines += [f"{i}. {name}", f"   name there: {'; '.join(full)}", f"   first page: \"...{evidence}...\""]
    if unread:
        lines.append(f"Authors could not be read for {len(unread)}: {'; '.join(unread)}")
    lines.append("Only papers in the local index are known here.")
    return {"answered": bool(found), "lines": lines}
