"""The librarian: build the index, then search it. Writes only inside index/."""
import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from sqlalchemy import select, update

from . import config
from .catalog import File, FileLink, open_catalog, save_file
from .chunking import chunk_text
from .embedder import embed
from .readers import classify, read_file, redact

SKIP_DIRS = {".git", ".venv", "__pycache__", "node_modules", "index"}
STOPWORDS = set("a an and are as at be by do does for from how in is it of on or that the this to "
                "was we what when where which with".split())


def find_files(source: Path):
    for folder, dirs, names in os.walk(source):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(names):
            yield Path(folder) / name


def build_index(source: Path, backend: str = "ollama", index_dir: Path | None = None,
                drop_references: bool = False) -> list[dict]:
    source, index_dir = source.resolve(), index_dir or config.INDEX_DIR
    if not source.is_dir():
        raise FileNotFoundError(f"Not a folder: {source}")
    catalog, chunks, seen = [], [], {}
    for path in find_files(source):
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest in seen:  # same content twice would fill the top 5 with copies
            kind, sections, status = classify(path), [], f"duplicate of {seen[digest]}"
        else:
            seen[digest] = path.name
            kind, sections, status = read_file(path, drop_references)
        before = len(chunks)
        for section, text in sections:
            for piece in chunk_text(text, config.CHUNK_TOKENS, config.OVERLAP_TOKENS):
                chunks.append({"path": str(path), "section": section, "text": piece})
        info = path.stat()
        catalog.append({
            "path": str(path.relative_to(source)), "extension": path.suffix.lower(), "kind": kind,
            "size_bytes": info.st_size, "modified_ns": info.st_mtime_ns, "sha256": digest,
            "chunks": len(chunks) - before, "status": status})

    if backend == "ollama" and chunks:  # before writing, so a failure keeps the old index
        for chunk, vector in zip(chunks, embed([c["text"] for c in chunks], "document"), strict=True):
            chunk["vector"] = vector

    vectors_dir = index_dir / "vectors"
    vectors_dir.mkdir(parents=True, exist_ok=True)
    save_catalog(index_dir, str(source), catalog)
    with (vectors_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks)
    (vectors_dir / "meta.json").write_text(
        json.dumps({"backend": backend, "model": config.EMBED_MODEL if backend == "ollama" else None}),
        encoding="utf-8")
    return catalog


def save_catalog(index_dir: Path, root: str, catalog: list[dict]) -> None:
    """Record the files in lab.db, and link each copy to the file that was indexed."""
    with open_catalog(index_dir) as db:
        # The index holds one folder at a time, so nothing else is searchable any more.
        db.execute(update(File).values(chunks=0))
        db.execute(update(File).where(File.root == root).values(missing=True))
        originals = {}
        for row in catalog:
            save_file(db, root, **row)
            file_id = db.scalar(select(File.id).where(File.root == root, File.path == row["path"]))
            parent = originals.setdefault(row["sha256"], file_id)
            linked = db.scalar(select(FileLink.id).where(
                FileLink.child_id == file_id, FileLink.parent_id == parent, FileLink.relation == "duplicate_of"))
            if parent != file_id and linked is None:
                db.add(FileLink(child_id=file_id, parent_id=parent, relation="duplicate_of",
                                evidence="same sha256", confirmed=False))
        db.commit()


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[^\W_]+", text.lower()) if w not in STOPWORDS]


def keyword_scores(query: str, chunks: list[dict]) -> list[float]:
    """BM25: rare words that appear often in a short chunk score highest."""
    docs = [Counter(words(c["section"] + " " + c["text"])) for c in chunks]
    average = sum(d.total() for d in docs) / len(docs) or 1
    scores = [0.0] * len(docs)
    for word in set(words(query)):
        containing = sum(word in d for d in docs)
        rarity = math.log(1 + (len(docs) - containing + 0.5) / (containing + 0.5))
        for i, doc in enumerate(docs):
            n = doc[word]
            scores[i] += rarity * n * 2.5 / (n + 1.5 * (0.25 + 0.75 * doc.total() / average))
    return scores


def ranks(scores: list[float]) -> dict[int, int]:
    """Map chunk number to its position (1 = best). Chunks scoring 0 are left out."""
    order = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])
    return {i: position for position, i in enumerate(order, 1)}


def log_search(index_dir: Path, query: str, mode: str, results: list[dict], started: float) -> None:
    """One JSON line per search, so we can see later what was asked and what came back."""
    entry = {"time": datetime.now().isoformat(timespec="seconds"), "query": redact(query),
             "mode": mode, "ms": round((time.perf_counter() - started) * 1000),
             "results": [{k: r[k] for k in ("path", "section", "why")} for r in results]}
    with (index_dir / "searches.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def search(query: str, top_k: int = config.TOP_K, index_dir: Path | None = None,
           mode: str = "hybrid", log: bool = True) -> list[dict]:
    """mode: hybrid (meaning + words) or semantic. A keyword index always uses words."""
    started, index_dir = time.perf_counter(), index_dir or config.INDEX_DIR
    vectors_dir = index_dir / "vectors"
    if not (vectors_dir / "meta.json").exists():
        raise FileNotFoundError("No index yet. Run scripts/index.py first.")
    meta = json.loads((vectors_dir / "meta.json").read_text(encoding="utf-8"))
    with (vectors_dir / "chunks.jsonl").open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    if not chunks:
        return []
    if meta["backend"] == "keyword":
        mode = "keyword"
    elif meta["model"] != config.EMBED_MODEL:
        raise ValueError(f"Index was built with {meta['model']}. Run scripts/index.py again.")

    by_method = {}
    if mode != "keyword":
        target = embed([query], "query")[0]
        by_method["meaning"] = ranks(
            [sum(a * b for a, b in zip(target, c["vector"], strict=True)) for c in chunks])
    if mode != "semantic":
        by_method["keyword"] = ranks(keyword_scores(query, chunks))

    # Reciprocal rank fusion: the two scores have different scales, so add up positions instead.
    fused = Counter()
    for positions in by_method.values():
        for i, position in positions.items():
            fused[i] += 1 / (60 + position)

    results = []
    for i, _ in fused.most_common(top_k):
        chunk = chunks[i]
        shared = sorted(set(words(query)) & set(words(chunk["section"] + " " + chunk["text"])))
        why = ", ".join(f"{name} rank {p[i]}" for name, p in by_method.items() if i in p)
        why += f"; shared words: {', '.join(shared)}" if shared else "; no shared words"
        results.append({"path": chunk["path"], "section": chunk["section"], "text": chunk["text"],
                        "snippet": " ".join(chunk["text"].split())[:240], "why": why})
    if log:
        log_search(index_dir, query, mode, results, started)
    return results
