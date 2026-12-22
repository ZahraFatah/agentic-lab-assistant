"""Curator, step 2: read headers, then make a first guess at how files belong together.

Guesses are saved with confirmed = False. Only a person sets confirmed = True.
"""
import logging
import os
import secrets
import warnings
from collections import defaultdict
from pathlib import Path, PurePath

from sqlalchemy import delete, func, or_, select
from sqlalchemy.orm import Session

from .catalog import File, FileLink, ImageInfo, Project, ScanSession, Subject
from .headers import READER_VERSION, read_dicom, read_nrrd

ROOT_NAME = "LAB_DATA"
GUESS = "curator guess: "
UNASSIGNED = "(unassigned)"


def salt_for(catalog: Path) -> str:
    """A random secret kept next to the catalog. Without it, codes cannot be traced back to IDs."""
    path = catalog / "salt.txt"
    if not path.exists():
        path.write_text(secrets.token_hex(16), encoding="utf-8")
    return path.read_text(encoding="utf-8").strip()


def read_headers(db: Session, root: str, catalog: Path, progress=lambda count: None) -> dict:
    """Read headers of new or changed DICOM and NRRD files."""
    salt = salt_for(catalog)
    pending = db.scalars(
        select(File).outerjoin(ImageInfo, ImageInfo.file_id == File.id)
        .where(File.root == ROOT_NAME, File.missing.is_(False), File.status == "ok",
               File.format.in_(("DICOM", "NRRD", "NRRD header (separate data file)")),
               or_(ImageInfo.file_id.is_(None), ImageInfo.modified_ns != File.modified_ns,
                   ImageInfo.reader_version.is_(None), ImageInfo.reader_version < READER_VERSION))).all()
    run = {"headers read": 0, "header errors": 0}
    # Reader warnings quote header values, which could be names or dates: keep them off the screen.
    warnings.simplefilter("ignore")
    logging.getLogger("pydicom").setLevel(logging.CRITICAL)
    for count, file in enumerate(pending, 1):
        full = os.path.join(root, file.path)
        try:
            values = (read_dicom(full, salt) if file.format == "DICOM"
                      else read_nrrd(full, PurePath(file.path).name))
            values["error"] = None
            run["headers read"] += 1
        except Exception as error:  # a damaged header must not stop the survey
            values = {"kind": None, "error": type(error).__name__}
            run["header errors"] += 1
        db.merge(ImageInfo(file_id=file.id, modified_ns=file.modified_ns, reader_version=READER_VERSION, **values))
        if count % 500 == 0:
            db.commit()
            progress(count)
    db.commit()
    return run


def get_or_add(db: Session, model, cache: dict, key: tuple, **values):
    if key not in cache:
        cache[key] = db.scalar(select(model).filter_by(**values))
        if cache[key] is None:
            cache[key] = model(**values)
            db.add(cache[key])
            db.flush()
    return cache[key]


def group_sessions(db: Session) -> None:
    """One subject per pseudonymous ID, one session per subject, modality and study."""
    unassigned = get_or_add(db, Project, {}, (), name=UNASSIGNED)
    subjects, sessions = {}, {}
    rows = db.execute(select(File, ImageInfo).join(ImageInfo, ImageInfo.file_id == File.id)
                      .where(File.root == ROOT_NAME, ImageInfo.subject_key.is_not(None))).all()
    for file, info in rows:
        project_id = file.project_id or unassigned.id
        subject = get_or_add(db, Subject, subjects, (project_id, info.subject_key),
                             project_id=project_id, code=info.subject_key)
        label = info.study_key or (str(info.scan_date) if info.scan_date else "")
        session = get_or_add(db, ScanSession, sessions, (subject.id, info.modality, label),
                             subject_id=subject.id, modality=info.modality or "unknown", label=label)
        if session.scan_date is None:
            session.scan_date = info.scan_date
        file.session_id = session.id


def link_labels(db: Session) -> None:
    """Guess the image each label was drawn on: same size, then same origin, folder and name."""
    db.execute(delete(FileLink).where(FileLink.relation == "label_of", FileLink.confirmed.is_(False),
                                      FileLink.evidence.startswith(GUESS)))
    confirmed = set(db.scalars(select(FileLink.child_id).where(FileLink.relation == "label_of")))
    rows = db.execute(select(File, ImageInfo).join(ImageInfo, ImageInfo.file_id == File.id)
                      .where(File.root == ROOT_NAME, File.missing.is_(False), ImageInfo.error.is_(None))).all()

    images = defaultdict(list)  # size -> candidate images
    series = defaultdict(list)
    for file, info in rows:
        if info.kind == "image" and info.series_key:
            series[info.series_key].append((file, info))
        elif info.kind == "image" and info.sizes:
            images[info.sizes].append((file, info, info.origin))
    for files in series.values():  # a DICOM series is one volume: columns x rows x slices
        file, info = min(files, key=lambda pair: pair[0].path)
        depth = info.frames or len(files)
        images[f"{info.sizes} x {depth}"].append((file, info, None))

    for file, info in rows:
        if info.kind != "label" or file.id in confirmed:
            continue
        candidates = images.get(info.sizes, [])
        if not candidates:
            continue
        folder, stem = str(PurePath(file.path).parent), PurePath(file.path).name.split(".")[0].lower()

        def closeness(candidate):
            other, _, origin = candidate
            shared = os.path.commonprefix([stem, PurePath(other.path).name.lower()])
            return (origin is not None and origin == info.origin,
                    str(PurePath(other.path).parent) == folder, len(shared))

        best = max(candidates, key=closeness)
        same_origin, same_folder, _ = closeness(best)
        reasons = ["same size"] + ["same origin"] * same_origin + ["same folder"] * same_folder
        db.add(FileLink(child_id=file.id, parent_id=best[0].id, relation="label_of", confirmed=False,
                        evidence=GUESS + ", ".join(reasons) + f" ({len(candidates)} candidates)"))


def curate(db: Session, root: str, catalog: Path, progress=lambda count: None) -> dict:
    run = read_headers(db, root, catalog, progress)
    group_sessions(db)
    link_labels(db)
    db.commit()
    return run


def report(db: Session, known_vendor) -> list[str]:
    """Counts only: no names, codes, dates or header text."""
    lines = ["", "HEADERS"]
    infos = db.execute(select(ImageInfo, File.format).join(File, File.id == ImageInfo.file_id)
                       .where(File.root == ROOT_NAME, File.missing.is_(False))).all()
    if not infos:
        return lines + ["  none read yet (is pydicom installed?)"]
    count = defaultdict(int)
    for info, fmt in infos:
        group = "DICOM" if fmt == "DICOM" else "NRRD"
        count[(group, "error" if info.error else info.modality or info.kind)] += 1
    for (group, name), n in sorted(count.items()):
        lines.append(f"  {group:6} {name:22} {n:>8} files")

    vendors = defaultdict(int)
    for info, fmt in infos:
        if fmt == "DICOM" and not info.error:
            vendors[(info.modality, known_vendor(info.vendor, info.model))] += 1
    lines += ["", "SCANNERS (from DICOM headers)"]
    for (modality, scanner), n in sorted(vendors.items(), key=lambda item: -item[1]):
        lines.append(f"  {str(modality):6} {scanner:34} {n:>8} files")

    dixon = defaultdict(int)
    for info, _ in infos:
        if info.dixon:
            dixon[info.dixon] += 1
    if dixon:
        lines.append("  MRI Dixon images: " + ", ".join(f"{k} {v}" for k, v in sorted(dixon.items())))
    multi = sum(1 for info, _ in infos if info.frames and info.frames > 1 and info.modality == "US")
    if multi:
        lines.append(f"  US files with several frames (cine loops): {multi}")

    by_subject = defaultdict(set)
    for subject_id, modality in db.execute(
            select(ScanSession.subject_id, ScanSession.modality)):
        by_subject[subject_id].add(modality)
    sessions = db.execute(select(ScanSession.modality, func.count()).group_by(ScanSession.modality)).all()
    lines += ["", "SUBJECTS AND SESSIONS (codes stay in the local catalog)",
              f"  subjects: {len(by_subject)}",
              f"  subjects with both US and MRI: {sum(1 for m in by_subject.values() if {'US', 'MRI'} <= m)}",
              "  sessions: " + (", ".join(f"{m} {n}" for m, n in sessions) or "none"),
              f"  DICOM files without a usable patient ID: "
              f"{sum(1 for info, fmt in infos if fmt == 'DICOM' and not info.error and not info.subject_key)}"]

    labels = sum(1 for info, _ in infos if info.kind == "label")
    links = db.execute(select(FileLink.evidence).where(FileLink.relation == "label_of")).scalars().all()
    lines += ["", "LABELS (guesses until you confirm them)",
              f"  NRRD files that look like labels: {labels}",
              f"  labels matched to an image: {len(links)}"
              f" (with same origin: {sum('same origin' in e for e in links)})",
              f"  labels with no image of the same size: {labels - len(links)}"]
    return lines
