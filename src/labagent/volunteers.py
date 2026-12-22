"""Curator, step 3: pair US and MRI files by the volunteer number in their names.

The lab gives the ultrasound and the MRI data of one volunteer the same name, such as
"MF 0398" in one folder and "MF0398" in the other. The number without leading zeros is
the volunteer. 398 and 598 are different volunteers until a person says otherwise.

Only a known prefix followed by a 3 or 4 digit number counts, so dates (MF_20240315),
series numbers (Series 5) and sizes (512 x 512) are never taken for a volunteer.
The name says nothing about the modality: it comes from the header, else from the
top folder name (ultrasound, US, MRI) or the file type (.iq is ultrasound).
A volunteer can be scanned more than once (before and after training), so the visit is
read too: PRE, POST or POST2, from the file name (MF0398PRE_...) or the folder
(Pre-Training, Post-Training2). US and MRI pair by volunteer and visit.
Guesses are saved with confirmed = False and redone on every run; confirmed rows stay.
"""
import re
from collections import defaultdict
from pathlib import PurePath

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from .catalog import File, ImageInfo, VolunteerFile
from .curator import GUESS, ROOT_NAME

PREFIXES = ("MF", "MRI")
NUMBER = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(PREFIXES) + r")[\s_\-.]*(\d{3,4})(?!\d)", re.IGNORECASE)
VISIT_FOLDER = re.compile(r"(?<![A-Za-z])(pre|post)[\s_\-]*training[\s_\-]*(\d?)(?!\d)", re.IGNORECASE)
# -POST2 after a separator is visit 2; MF0398PRE5 glued to the number is scan 5 of visit PRE
VISIT_SEPARATE = re.compile(r"(?:^|(?<=[\s_\-]))(pre|post)(\d?)(?![A-Za-z0-9])", re.IGNORECASE)
VISIT_GLUED = re.compile(r"(?<=\d)(pre|post)(?![A-Za-z])", re.IGNORECASE)
FOLDER_WORDS = {"us": "US", "mri": "MRI", "mr": "MRI"}


def numbers_in(path: str) -> set[str]:
    """Volunteer numbers in a relative path."""
    found = set()
    for part in PurePath(path).parts:
        for _, digits in NUMBER.findall(part):
            value = int(digits)
            if 0 < value <= 999:  # 0398 is fine, 2024 is a year
                found.add(str(value))
    return found


def visits_in(path: str) -> set[str]:
    """PRE, POST, POST2... from the folder names and the file name."""
    def name(word, number=""):
        return word.upper() + ("" if number in ("", "1") else number)

    parts = PurePath(path).parts
    folders = {name(w, n) for part in parts for w, n in VISIT_FOLDER.findall(part)}
    if folders:  # Pre-Training or Post-Training2 says it most clearly
        return folders
    separate = {name(w, n) for part in parts for w, n in VISIT_SEPARATE.findall(part)}
    return separate or {name(w) for part in parts for w in VISIT_GLUED.findall(part)}


def modality_from_place(top_folder: str, file_format: str | None) -> str | None:
    if file_format == "Raw binary .iq":
        return "US"
    text = top_folder.lower()
    words = {FOLDER_WORDS.get(w) for w in re.split(r"[^a-z]+", text)} - {None}
    words |= {"US"} if "ultrasound" in text else set()
    words |= {"MRI"} if re.search(r"mri(?![a-z])|cmri", text) else set()
    return words.pop() if len(words) == 1 else None


def guess_volunteers(db: Session) -> None:
    db.execute(delete(VolunteerFile).where(VolunteerFile.confirmed.is_(False)))
    confirmed = set(db.scalars(select(VolunteerFile.file_id)))
    rows = db.execute(select(File.id, File.path, File.top_folder, File.format, ImageInfo.modality)
                      .outerjoin(ImageInfo, ImageInfo.file_id == File.id)
                      .where(File.root == ROOT_NAME, File.missing.is_(False))).all()
    for file_id, path, top_folder, file_format, header_modality in rows:
        if file_id in confirmed:
            continue
        found = numbers_in(path)
        if not found:
            continue
        place = modality_from_place(top_folder or "", file_format)
        visits = visits_in(path)
        visit = next(iter(visits)) if len(visits) == 1 else None
        header = header_modality if header_modality in ("US", "MRI") else None
        if len(found) > 1:
            volunteer, evidence = None, f"conflicting numbers in the name ({len(found)})"
        else:
            volunteer, evidence = next(iter(found)), "number in the name"
            if header and place and header != place:
                evidence += "; header modality differs from the folder"
            if len(visits) > 1:
                evidence += f"; conflicting visits in the name ({len(visits)})"
        db.add(VolunteerFile(file_id=file_id, volunteer=volunteer, visit=visit, modality=header or place,
                             evidence=GUESS + evidence, confirmed=False))
    db.flush()
    # a volunteer seen at one visit only: files without a visit in their name belong to it
    visits = defaultdict(set)
    for volunteer, visit in db.execute(select(VolunteerFile.volunteer, VolunteerFile.visit)
                                       .where(VolunteerFile.visit.is_not(None))):
        visits[volunteer].add(visit)
    for guess in db.scalars(select(VolunteerFile).where(VolunteerFile.visit.is_(None),
                                                        VolunteerFile.volunteer.is_not(None),
                                                        VolunteerFile.confirmed.is_(False))):
        if len(visits[guess.volunteer]) == 1:
            guess.visit = next(iter(visits[guess.volunteer]))
            guess.evidence += "; visit taken from the volunteer's only visit"


def group_of(volunteer: str) -> str:
    return {3: "300s", 5: "500s"}.get(int(volunteer) // 100, "other")


def report(db: Session) -> list[str]:
    """Counts only: no numbers, names or paths."""
    files = db.scalar(select(func.count()).select_from(File)
                      .where(File.root == ROOT_NAME, File.missing.is_(False)))
    if not files:
        return []
    rows = db.execute(select(VolunteerFile, ImageInfo.subject_key)
                      .join(File, File.id == VolunteerFile.file_id)
                      .outerjoin(ImageInfo, ImageInfo.file_id == VolunteerFile.file_id)
                      .where(File.missing.is_(False))).all()
    modalities, visit_modalities, header_ids = defaultdict(set), defaultdict(set), defaultdict(set)
    conflicts = disagree = unknown = no_visit = 0
    for guess, subject in rows:
        if guess.volunteer is None:
            conflicts += 1
            continue
        disagree += "header modality differs" in guess.evidence
        no_visit += guess.visit is None
        if guess.modality:
            modalities[guess.volunteer].add(guess.modality)
            visit_modalities[(guess.volunteer, guess.visit or "(no visit)")].add(guess.modality)
        else:
            unknown += 1
        if subject:
            header_ids[subject].add(guess.volunteer)

    table = defaultdict(lambda: defaultdict(int))
    for volunteer, found in modalities.items():
        kind = "both" if found == {"US", "MRI"} else f"{found.pop()} only"
        table[group_of(volunteer)][kind] += 1
        table["total"][kind] += 1
    lines = ["", "VOLUNTEERS FROM NAMES (same number in US and MRI names; guesses until you confirm them)",
             f"  files with a volunteer number: {len(rows) - conflicts}",
             f"  files with no number: {files - len(rows)}",
             f"  files with conflicting numbers: {conflicts}",
             f"  files with a number but no known modality: {unknown}",
             f"  files whose header modality differs from the folder: {disagree}",
             f"  {'volunteers':12} {'US only':>8} {'MRI only':>9} {'both':>6}"]
    for group in ("300s", "500s", "other", "total"):
        counts = table[group]
        lines.append(f"  {group:12} {counts['US only']:>8} {counts['MRI only']:>9} {counts['both']:>6}")
    lines.append(f"  header patient IDs whose files carry more than one number: "
                 f"{sum(len(v) > 1 for v in header_ids.values())}")
    visits = defaultdict(lambda: defaultdict(int))
    for (volunteer, visit), found in visit_modalities.items():
        kind = "both" if found == {"US", "MRI"} else f"{next(iter(found))} only"
        visits[(group_of(volunteer), visit)][kind] += 1
    lines += [f"  files with a number but no visit (PRE/POST): {no_visit}",
              f"  {'volunteer visits':22} {'US only':>8} {'MRI only':>9} {'both':>6}"]
    for (group, visit), counts in sorted(visits.items()):
        lines.append(f"  {group + ' ' + visit:22} {counts['US only']:>8} {counts['MRI only']:>9} {counts['both']:>6}")
    return lines
