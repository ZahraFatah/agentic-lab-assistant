"""Why do so few subjects have both US and MRI, and why do labels find no image?

Counts only. Candidate keys are built in memory from the headers and folder names, and
are never saved. No link found here is written to the catalog.
"""
import logging
import os
import re
import warnings
from collections import defaultdict
from datetime import timedelta
from pathlib import PurePath

from sqlalchemy import select
from sqlalchemy.orm import Session

from .catalog import File, FileLink, ImageInfo
from .curator import ROOT_NAME

SEPARATORS = re.compile(r"[\s_.,()\[\]]+")
DATE_LIKE = re.compile(r"(19|20)\d\d(\d{4})?")


def normal_id(value: str) -> str:
    """VOL-007, vol_7 and Vol 007 all become VOL7."""
    text = re.sub(r"[^A-Z0-9]", "", value.upper())
    return re.sub(r"(?<![0-9])0+(?=[0-9])", "", text)


def header_keys(path: str) -> dict:
    import pydicom

    ds = pydicom.dcmread(path, stop_before_pixels=True, force=True,
                         specific_tags=["PatientID", "PatientName", "PatientBirthDate", "PatientSex"])
    patient = str(ds.get("PatientID", "") or "")
    name = sorted(re.findall(r"[a-z]+", str(ds.get("PatientName", "") or "").lower()))
    birth = str(ds.get("PatientBirthDate", "") or "")
    digits = re.sub(r"\D", "", patient).lstrip("0")
    return {"patient ID, cleaned (case, dashes, leading zeros)": normal_id(patient) or None,
            "digits of the patient ID": digits if len(digits) >= 2 else None,
            "patient name": " ".join(name) or None,
            "birth date and sex": f"{birth}{ds.get('PatientSex', '')}" if len(birth) == 8 else None}


def folder_tokens(path: str) -> set[str]:
    """ID-like words in the folders between the top folder and the file, like 'V07' in 'scan_V07'."""
    parts = PurePath(path).parts[1:-1]
    # each word on its own (scan_V07 -> V7) and the whole folder name (VOL_8 -> VOL8)
    found = {normal_id(word) for part in parts for word in SEPARATORS.split(part)} | {normal_id(p) for p in parts}
    return {w for w in found if len(w) >= 2 and any(c.isdigit() for c in w) and not DATE_LIKE.fullmatch(w)}


def link_counts(us: dict, mri: dict) -> tuple[int, int, int]:
    """us and mri map a subject to its keys. Returns (US subjects linked, MRI subjects linked, ambiguous)."""
    owners = defaultdict(set)
    for subject, keys in mri.items():
        for key in keys:
            owners[key].add(subject)
    matches = {subject: set().union(*(owners[k] for k in keys)) for subject, keys in us.items() if keys}
    matches = {s: m for s, m in matches.items() if m}
    claimed = defaultdict(set)
    for subject, found in matches.items():
        for other in found:
            claimed[other].add(subject)
    ambiguous = sum(len(m) > 1 for m in matches.values()) + sum(len(c) > 1 for c in claimed.values())
    return len(matches), len(claimed), ambiguous


def pairing(db: Session, root: str, read_keys=header_keys) -> list[str]:
    rows = db.execute(select(File.path, ImageInfo.modality, ImageInfo.subject_key, ImageInfo.scan_date)
                      .join(ImageInfo, ImageInfo.file_id == File.id)
                      .where(File.root == ROOT_NAME, File.missing.is_(False), ImageInfo.error.is_(None),
                             ImageInfo.modality.in_(("US", "MRI")))).all()
    keys = {"US": defaultdict(lambda: defaultdict(set)), "MRI": defaultdict(lambda: defaultdict(set))}
    dates = {"US": defaultdict(set), "MRI": defaultdict(set)}
    warnings.simplefilter("ignore")
    logging.getLogger("pydicom").setLevel(logging.CRITICAL)
    unread = 0
    for path, modality, subject, scan_date in rows:
        subject = subject or f"(no ID) {PurePath(path).parent}"
        try:
            for method, key in read_keys(os.path.join(root, path)).items():
                if key:
                    keys[modality][method][subject].add(key)
        except Exception:
            unread += 1
        keys[modality]["ID-like words in folder names"][subject] |= folder_tokens(path)
        if scan_date:
            dates[modality][subject].add(scan_date)

    # a folder word shared by many subjects is a group name, not a person
    for modality in keys:
        folder = keys[modality]["ID-like words in folder names"]
        users = defaultdict(int)
        for words in folder.values():
            for word in words:
                users[word] += 1
        for subject in folder:
            folder[subject] = {w for w in folder[subject] if users[w] <= 3}

    us_subjects = set(keys["US"]["ID-like words in folder names"])
    mri_subjects = set(keys["MRI"]["ID-like words in folder names"])
    lines = ["", "US-MRI PAIRING: WHICH KEY COULD LINK THE SAME PERSON? (counts only, nothing saved)",
             f"  subjects with US: {len(us_subjects)}, with MRI: {len(mri_subjects)}",
             f"  {'key':52} {'US linked':>9} {'MRI linked':>10} {'ambiguous':>9}"]
    methods = list(keys["US"].keys() | keys["MRI"].keys())
    for method in sorted(methods):
        counts = link_counts(keys["US"][method], keys["MRI"][method])
        lines.append(f"  {method:52} {counts[0]:>9} {counts[1]:>10} {counts[2]:>9}")
    for days in (0, 7, 30):
        window = {s: {d + timedelta(n) for d in ds for n in range(-days, days + 1)} for s, ds in dates["US"].items()}
        counts = link_counts(window, dates["MRI"])
        lines.append(f"  {f'study date within {days} days':52} {counts[0]:>9} {counts[1]:>10} {counts[2]:>9}")
    lines.append("  ambiguous = a subject that would match more than one subject on the other side")
    if unread:
        lines.append(f"  files whose header could not be read again: {unread}")
    return lines


def dims(text: str | None) -> list[int]:
    return [int(float(v)) for v in text.split(" x ")] if text else []


def labels(db: Session) -> list[str]:
    rows = db.execute(select(File, ImageInfo).join(ImageInfo, ImageInfo.file_id == File.id)
                      .where(File.root == ROOT_NAME, File.missing.is_(False), ImageInfo.error.is_(None))).all()
    linked = set(db.scalars(select(FileLink.child_id).where(FileLink.relation == "label_of")))
    images, series = [], defaultdict(list)
    for file, info in rows:
        if info.kind != "image" or not info.sizes:
            continue
        if info.series_key:
            series[info.series_key].append((file, info))
        else:
            images.append((str(PurePath(file.path).parent), dims(info.sizes), "NRRD image"))
    for files in series.values():
        file, info = min(files, key=lambda pair: pair[0].path)
        size = dims(info.sizes) + [info.frames or len(files)]
        images.append((str(PurePath(file.path).parent), size, f"{info.modality} DICOM"))
    folders_with_images = {folder for folder, _, _ in images}

    reasons, partners, same_folder = defaultdict(int), defaultdict(int), 0
    unmatched = [(f, i) for f, i in rows if i.kind == "label" and f.id not in linked]
    for file, info in unmatched:
        size, folder = dims(info.sizes), str(PurePath(file.path).parent)
        same_folder += folder in folders_with_images
        plane = sorted(size[:2])
        candidates = [(name, s) for _, s, name in images if len(s) >= 2]
        if len(size) == 2:
            reason, hits = "2D label (one slice or frame)", [n for n, s in candidates if sorted(s[:2]) == plane]
        elif (hits := [n for n, s in candidates if sorted(s) == sorted(size)]):
            reason = "same numbers in another axis order"
        elif (hits := [n for n, s in candidates if sorted(s[:2]) == plane]):
            reason = "same in-plane size, different slice count"
        else:
            reason = "no image with this in-plane size"
        reasons[reason] += 1
        for name in set(hits):
            partners[(reason, name)] += 1
    lines = ["", f"LABELS WITHOUT AN IMAGE OF THE SAME SIZE: {len(unmatched)}",
             f"  with an image in the same folder: {same_folder}"]
    for reason, n in sorted(reasons.items(), key=lambda item: -item[1]):
        found = ", ".join(f"{name} {count}" for (r, name), count in sorted(partners.items()) if r == reason)
        lines.append(f"  {reason:44} {n:>6}" + (f"   possible images: {found}" if found else ""))
    return lines


def iq_neighbours(db: Session) -> list[str]:
    rows = db.execute(select(File.path, File.format, ImageInfo.modality, ImageInfo.vendor)
                      .outerjoin(ImageInfo, ImageInfo.file_id == File.id)
                      .where(File.root == ROOT_NAME, File.missing.is_(False))).all()
    iq_folders = {str(PurePath(p).parent) for p, fmt, _, _ in rows if fmt == "Raw binary .iq"}
    zonare = {str(PurePath(p).parent) for p, _, modality, vendor in rows
              if modality == "US" and vendor and "zonare" in vendor.lower()}
    zonare_parents = {str(PurePath(f).parent) for f in zonare}
    same = {f for f in iq_folders if f in zonare}
    beside = {f for f in iq_folders - same if str(PurePath(f).parent) in zonare_parents | zonare
              or any(z.startswith(f + os.sep) for z in zonare)}
    return ["", f"IQ FOLDERS AND ZONARE DICOM ({len(iq_folders)} folders with .iq files)",
            f"  ZONARE DICOM in the same folder: {len(same)}",
            f"  ZONARE DICOM in the parent, a sibling or a subfolder: {len(beside)}",
            f"  no ZONARE DICOM nearby: {len(iq_folders) - len(same) - len(beside)}"]


def diagnose(db: Session, root: str) -> str:
    return "\n".join(pairing(db, root) + labels(db) + iq_neighbours(db))
