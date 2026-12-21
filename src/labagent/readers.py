"""Step 1: open a file (read only), classify it, and return its text by section."""
import csv
import re
from pathlib import Path

KINDS = {
    "pdf": {".pdf"},
    "image": {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".dcm", ".nii", ".gz"},
    "code": {".py", ".m", ".r", ".cpp", ".c", ".h", ".js", ".ts", ".sh", ".ps1", ".ipynb"},
    "table": {".csv", ".tsv"},
    "text": {".md", ".txt", ".rst", ".json", ".yaml", ".yml", ".toml"},
}
HEADINGS = {
    "text": re.compile(r"^#{1,6}\s+(.+)$", re.M),
    "code": re.compile(r"^(?:def|class|function)\s+(\w+)", re.M),
}


def classify(path: Path) -> str:
    for kind, suffixes in KINDS.items():
        if path.suffix.lower() in suffixes:
            return kind
    return "other"


def redact(text: str) -> str:
    """Hide common identifiers. A safety net, NOT real de-identification."""
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]", text)
    text = re.sub(
        r"(?i)\b(patient[ _-]?(?:name|id)|mrn|dob|date of birth)\b(\s*[:=#]\s*)[^\n,;]+",
        r"\1\2[REDACTED]", text)
    return re.sub(r"(?<!\d)\d{8,}(?!\d)", "[NUMBER]", text)


def split_sections(text: str, kind: str) -> list[tuple[str, str]]:
    pattern = HEADINGS.get(kind)
    marks = list(pattern.finditer(text)) if pattern else []
    if not marks:
        return [("whole file", text)]
    sections = [("start", text[: marks[0].start()])]
    ends = [m.start() for m in marks[1:]] + [len(text)]
    sections += [(m.group(1).strip(), text[m.start():end]) for m, end in zip(marks, ends)]
    return [(name, body) for name, body in sections if body.strip()]


def read_table(path: Path) -> list[tuple[str, str]]:
    """Column names and row count only: rows may be patient records."""
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        rows = csv.reader(f, delimiter=delimiter)
        header = next(rows, [])
        count = sum(1 for _ in rows)
    return [("columns", f"Table {path.stem} with {count} rows. Columns: {', '.join(header)}")]


REFERENCES = re.compile(r"^\W*(?:\d+\W*)?references\W*(?:\d+\W*)?$", re.I | re.M)


def drop_reference_list(pages: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Cut a paper at its References heading: titles of other papers are possible false matches.

    Off by default: scripts/evaluate.py showed no gain from it.
    """
    for i in range(len(pages) - 1, len(pages) // 2 - 1, -1):  # only in the second half
        name, text = pages[i]
        heading = REFERENCES.search(text)
        if heading:
            return pages[:i] + [(name, text[:heading.start()])]
    return pages


def read_pdf(path: Path, drop_references: bool = False) -> list[tuple[str, str]]:
    from pypdf import PdfReader
    pages = [(f"page {i}", p.extract_text() or "") for i, p in enumerate(PdfReader(path).pages, 1)]
    if drop_references:
        pages = drop_reference_list(pages)
    return [(name, text) for name, text in pages if text.strip()]


def read_file(path: Path, drop_references: bool = False) -> tuple[str, list[tuple[str, str]], str]:
    """Return (kind, sections, status). Status says why a file has no text."""
    kind = classify(path)
    if kind in ("image", "other"):
        return kind, [], "listed only"
    try:
        if kind == "pdf":
            sections = read_pdf(path, drop_references)
        elif kind == "table":
            sections = read_table(path)
        else:
            sections = split_sections(path.read_text(encoding="utf-8-sig", errors="replace"), kind)
    except ImportError:
        return kind, [], "skipped: pypdf is not installed"
    except Exception as error:  # one broken file must not stop the whole run
        return kind, [], f"error: {type(error).__name__}"
    sections = [(redact(name), redact(body)) for name, body in sections]
    return kind, sections, "indexed" if sections else "no text found"
