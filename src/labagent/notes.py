"""Find the documents in the lab data that explain it: protocols, readme files, scan notes.

The result shows file names and short pieces of text, so it is for the person's own screen.
It is never saved and must not be pasted into a chat.
"""
import os
import re
import zipfile
from pathlib import PurePath

from sqlalchemy import select
from sqlalchemy.orm import Session

from .catalog import File
from .curator import ROOT_NAME

DOCUMENT_FORMATS = ("Text", "Table (CSV)", "Config or metadata", "PDF", "Word", "Excel")
TERMS = {
    "protocol": r"protocol", "slice thickness": r"slice[\s_-]*thickness", "spacing": r"spacing|slice[\s_-]*gap",
    "scanner": r"scanner|machine|device", "field strength": r"field[\s_-]*strength|tesla|\b(1\.5|3)\s*T\b",
    "Siemens or Vida": r"siemens|vida", "Zonare": r"zonare", "transducer": r"transducer|probe",
    "MF number": r"\bMF[\s_-]*\d{3,4}\b", "300 or 500": r"\b[35]00s?\b", "volunteer": r"volunteer|subject",
    "sequence": r"sequence|dixon|vibe|flash", "resolution": r"resolution|voxel|pixel[\s_-]*size",
}
NAME_WORDS = r"readme|protocol|notes?|info|description|parameters?|summary|log|overview|explain"
STRONG = ("protocol", "slice thickness", "spacing", "scanner", "300 or 500")
MAX_BYTES = 50 * 1024 * 1024


def text_of(path: str, file_format: str) -> str:
    if file_format == "PDF":
        from pypdf import PdfReader
        return "\n".join((page.extract_text() or "") for page in PdfReader(path).pages[:10])
    if file_format == "Word":
        with zipfile.ZipFile(path) as archive:
            return re.sub(r"<[^>]+>", " ", archive.read("word/document.xml").decode("utf-8", "ignore"))
    if file_format == "Excel":
        from openpyxl import load_workbook
        book = load_workbook(path, read_only=True, data_only=True)
        cells = []
        for sheet in book.worksheets:
            for row in sheet.iter_rows(max_row=500, values_only=True):
                cells.extend(str(v) for v in row if v is not None)
        book.close()
        return " ".join(cells)
    with open(path, "rb") as handle:
        return handle.read(2 * 1024 * 1024).decode("utf-8", "ignore")


def score(name: str, text: str) -> tuple[int, list[str], str]:
    found = {term: len(re.findall(pattern, text, re.IGNORECASE)) for term, pattern in TERMS.items()}
    found = {term: n for term, n in found.items() if n}
    points = sum(min(n, 5) for n in found.values()) + 3 * len(found)
    points += 10 * len(re.findall(NAME_WORDS, name, re.IGNORECASE))
    snippet = ""
    for term in STRONG:
        if term in found:
            match = re.search(TERMS[term], text, re.IGNORECASE)
            snippet = " ".join(text[max(0, match.start() - 80):match.end() + 120].split())
            break
    return points, sorted(found, key=lambda t: -found[t]), snippet


def find_explainers(db: Session, root: str, top: int = 25, progress=lambda count: None) -> list[dict]:
    files = db.execute(select(File.path, File.format, File.size_bytes)
                       .where(File.root == ROOT_NAME, File.missing.is_(False), File.status == "ok",
                              File.format.in_(DOCUMENT_FORMATS))).all()
    found = []
    for count, (path, file_format, size) in enumerate(files, 1):
        if size > MAX_BYTES:
            continue
        try:
            text = text_of(os.path.join(root, path), file_format)
        except Exception as error:
            text = ""
            note = f"could not read ({type(error).__name__})"
        else:
            note = ""
        points, terms, snippet = score(path, text)
        if points:
            found.append({"score": points, "path": path, "format": file_format, "terms": terms,
                          "snippet": snippet, "note": note, "name": PurePath(path).name})
        if count % 200 == 0:
            progress(count)
    return sorted(found, key=lambda item: -item["score"])[:top]
