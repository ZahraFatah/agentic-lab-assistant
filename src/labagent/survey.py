"""Curator, step 1: find out which file formats the lab data contains.

Opens files for reading only, and reads at most the first 4 KB of each. Results go to a
SQLite catalog outside the data folder. Run it again at any time: files that have not
changed are skipped, so it works while data is still being copied.
"""
import importlib.util
import os
import re
import stat
from collections import defaultdict
from pathlib import Path

from sqlalchemy import func, select, update

from .catalog import File, open_catalog, save_file, sync_projects
from .curator import curate, report
from .volunteers import guess_volunteers, report as volunteer_report
from .formats import HEAD_BYTES, IMPORT_NAMES, KNOWN_EXTENSIONS, PACKAGES, PROMISES, detect

ROOT_NAME = "LAB_DATA"
SKIP_NAMES = {"desktop.ini", "thumbs.db", ".ds_store"}
ONLINE_ONLY = 0x400000 | 0x1000  # Windows flags: opening the file would download it


def extension_of(name: str) -> str:
    return Path(name.lower().removesuffix(".gz")).suffix or Path(name.lower()).suffix


def check_folders(data: Path, catalog: Path, project: Path) -> None:
    if not data.is_dir():
        raise ValueError("LAB_DATA is not a folder. Check the path in .env.")
    if data.is_relative_to(project) or project.is_relative_to(data):
        raise ValueError("LAB_DATA must be outside this project.")
    if catalog.is_relative_to(data) or catalog.is_relative_to(project):
        raise ValueError("LAB_CATALOG must be outside LAB_DATA and outside this project.")


def inspect(path: str, extension: str, info: os.stat_result) -> tuple[str | None, str]:
    if getattr(info, "st_file_attributes", 0) & ONLINE_ONLY:
        return None, "online only"
    try:
        with open(path, "rb") as f:
            found = detect(f.read(HEAD_BYTES), extension)
    except OSError:  # locked by the copy, or no permission: try again next time
        return None, "unreadable"
    return found, "incomplete" if found in ("Only zeros", "Empty file") else "ok"


def survey(data: Path, catalog: Path, projects: list[dict] = (), progress=lambda count: None,
           headers: bool = True) -> dict:
    """Update the catalog. Returns counts for this run only."""
    run = {"checked": 0, "unchanged": 0, "folder errors": 0}
    seen = set()
    root = str(data.resolve())
    if os.name == "nt" and not root.startswith("\\\\"):
        root = "\\\\?\\" + root  # allows paths longer than 260 characters

    def folder_error(_):
        run["folder errors"] += 1

    with open_catalog(catalog) as db:
        project_of = sync_projects(db, projects)
        known = {path: (size, modified, status) for path, size, modified, status in db.execute(
            select(File.path, File.size_bytes, File.modified_ns, File.status)
            .where(File.root == ROOT_NAME, File.missing.is_(False)))}
        try:
            for folder, _, names in os.walk(root, onerror=folder_error):
                for name in names:
                    if name.lower() in SKIP_NAMES or name.startswith("~$"):
                        continue
                    full = os.path.join(folder, name)
                    path = os.path.relpath(full, root).encode("utf-8", "replace").decode()
                    try:
                        info = os.stat(full, follow_symlinks=False)
                    except OSError:
                        run["folder errors"] += 1
                        continue
                    if not stat.S_ISREG(info.st_mode):
                        continue
                    seen.add(path)
                    if known.get(path) == (info.st_size, info.st_mtime_ns, "ok"):
                        run["unchanged"] += 1
                    else:
                        extension = extension_of(name)
                        found, status = inspect(full, extension, info)
                        mismatch = status == "ok" and extension in PROMISES and found not in PROMISES[extension]
                        top = path.split(os.sep)[0] if os.sep in path else "(top level)"
                        save_file(db, ROOT_NAME, path, top_folder=top, extension=extension,
                                  size_bytes=info.st_size, modified_ns=info.st_mtime_ns,
                                  format=found, status=status, mismatch=mismatch)
                        run["checked"] += 1
                    if len(seen) % 1000 == 0:
                        db.commit()  # progress is safe if the run is stopped
                        progress(len(seen))
            if not run["folder errors"]:  # after a full walk, unseen files are gone
                for path in known.keys() - seen:
                    db.execute(update(File).where(File.root == ROOT_NAME, File.path == path).values(missing=True))
            for top, project_id in project_of.items():
                db.execute(update(File).where(File.root == ROOT_NAME, File.top_folder == top)
                           .values(project_id=project_id))
        finally:
            db.commit()
        if headers and all(importlib.util.find_spec(name) for name in ("pydicom", "nrrd")):
            run |= curate(db, root, catalog, progress)
        guess_volunteers(db)
        db.commit()
    return run


def human(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def safe_extension(extension: str) -> str:
    """Unusual extensions can be part of a name (scan.smith), so they are not printed."""
    if not extension:
        return "(none)"
    return extension if extension in KNOWN_EXTENSIONS else "(other)"


VENDORS = ("ge", "siemens", "philips", "canon", "toshiba", "samsung", "hitachi", "esaote", "mindray",
           "fujifilm", "sonosite", "verasonics", "clarius", "butterfly", "telemed", "ultrasonix", "bk",
           "supersonic", "zonare", "terason", "alpinion", "konica", "united imaging")


def scanner_name(vendor: str | None, model: str | None) -> str:
    """Known scanner makers only: free text in a header could hold anything."""
    if not vendor:
        return "(no maker in header)"
    words = vendor.lower().replace(",", " ").replace(".", " ").split()
    maker = next((v for v in VENDORS if v in words or " ".join(words).startswith(v)), None)
    if maker is None:
        return "(other maker)"
    plain_model = model if model and re.fullmatch(r"[A-Za-z0-9 .\-]{1,24}", model) else None
    return f"{vendor.split()[0][:12]} {plain_model or ''}".strip()


def rows_with_paths(db) -> list:
    return db.execute(select(File.path, File.size_bytes, File.format, File.extension)
                      .where(File.root == ROOT_NAME, File.missing.is_(False))).all()


def raw_file_groups(rows) -> list[str]:
    """For raw and unknown files: common sizes, and which other files sit next to them."""
    by_stem = defaultdict(set)
    for path, _, _, extension in rows:
        folder, name = os.path.split(path)
        by_stem[(folder, name.split(".")[0])].add(safe_extension(extension))
    groups = defaultdict(list)
    for path, size, found, extension in rows:
        if found and found.startswith(("Raw binary", "Unknown binary")):
            groups[found].append((path, size, extension))
    lines = []
    for name, files in sorted(groups.items()):
        sizes = defaultdict(int)
        partners = defaultdict(int)
        folders = defaultdict(int)
        for path, size, extension in files:
            sizes[human(size)] += 1
            folder, file_name = os.path.split(path)
            folders[folder] += 1
            for other in by_stem[(folder, file_name.split(".")[0])] - {safe_extension(extension)}:
                partners[other] += 1
        common = sorted(sizes.items(), key=lambda item: -item[1])[:5]
        lines += ["", f"{name.upper()} ({len(files)} files in {len(folders)} folders)",
                  "  most common sizes: " + ", ".join(f"{s} x{n}" for s, n in common),
                  f"  distinct sizes: {len(sizes)}",
                  "  files with the same name and another extension: "
                  + (", ".join(f"{e} x{n}" for e, n in sorted(partners.items(), key=lambda i: -i[1])) or "none")]
    return lines


def summary(catalog: Path) -> str:
    """Text without file or folder names, safe to paste into a chat."""
    with open_catalog(catalog) as db:
        rows = db.execute(
            select(File.top_folder, File.extension, File.size_bytes, File.format, File.status, File.mismatch)
            .where(File.root == ROOT_NAME, File.missing.is_(False)).order_by(File.top_folder)).all()
        missing = db.scalar(select(func.count()).select_from(File)
                            .where(File.root == ROOT_NAME, File.missing.is_(True)))
        header_lines = report(db, scanner_name) + volunteer_report(db)
        raw_groups = raw_file_groups(rows_with_paths(db))

    formats = defaultdict(lambda: [0, 0, defaultdict(int)])
    folders = defaultdict(lambda: [0, 0, defaultdict(int)])
    problems = defaultdict(int)
    for top, extension, size, found, status, mismatch in rows:
        label = found if status == "ok" else f"({status})"
        for group, key, detail in ((formats, label, safe_extension(extension)), (folders, top, label)):
            group[key][0] += 1
            group[key][1] += size
            group[key][2][detail] += 1
        if status != "ok":
            problems[status] += 1
        problems["extension does not match content"] += mismatch
    problems["no longer in the folder"] = missing

    def details(counts):
        ordered = sorted(counts.items(), key=lambda item: -item[1])
        return ", ".join(f"{name} x{count}" for name, count in ordered[:6]) + (", ..." if len(ordered) > 6 else "")

    lines = [f"LAB DATA SURVEY: {len(rows)} files, {human(sum(r[2] for r in rows))}", "", "FORMATS"]
    for name, (count, size, extensions) in sorted(formats.items(), key=lambda item: -item[1][1]):
        lines.append(f"  {name:34} {count:>8} files {human(size):>10}   {details(extensions)}")
    lines += ["", "TOP-LEVEL FOLDERS (numbered; the names stay in the local catalog)"]
    for i, (count, size, kinds) in enumerate(folders.values(), 1):
        lines.append(f"  folder {i:<4} {count:>8} files {human(size):>10}   {details(kinds)}")

    lines += ["", "PACKAGES NEEDED TO READ THESE FORMATS"]
    needed = defaultdict(list)
    for name in formats:
        if PACKAGES.get(name):
            needed[PACKAGES[name]].append(name)
    for package, names in sorted(needed.items()):
        installed = importlib.util.find_spec(IMPORT_NAMES.get(package, package)) is not None
        lines.append(f"  {package:16} {'installed' if installed else 'NOT INSTALLED':14} for {', '.join(names)}")
    for name in formats:
        if name.startswith(("Raw binary", "Unknown binary")):
            lines.append(f"  {name}: no standard reader. Needs number type, samples per line, "
                         "lines per frame and sampling rate from the scanner.")

    shown = [f"  {name}: {count}" for name, count in problems.items() if count]
    lines += ["", "TO CHECK"] + (shown or ["  nothing"])
    lines += header_lines + raw_groups
    return "\n".join(lines)
