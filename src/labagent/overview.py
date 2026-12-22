"""One overview of the lab data, written as a metadata export the assistant may read.

The export holds names, sizes, dates, header fields and guesses: everything needed to sort
the data. It never holds pixel, voxel or IQ values, person names, birth dates or raw patient
IDs (those appear only as codes). It is written to private/lab_metadata/ in the project,
which git must ignore: the export refuses to run if it is not ignored.
"""
import csv
import json
import logging
import re
import subprocess
import warnings
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PurePath

from sqlalchemy import select
from sqlalchemy.orm import Session, aliased

from .catalog import File, FileLink, ImageInfo, VolunteerFile
from .curator import ROOT_NAME
from .groups import compare_groups, series_details
from .notes import find_explainers
from .page import build_page
from .volunteers import group_of, report as volunteer_report

EXPORT_FOLDER = Path("private") / "lab_metadata"
DICOM_TAGS = ["StudyDescription", "SeriesDescription", "ProtocolName", "SeriesNumber", "SeriesDate",
              "StudyDate", "ImageType", "BodyPartExamined", "ImageOrientationPatient", "ImagePositionPatient",
              "FlipAngle", "InversionTime", "EchoTrainLength", "NumberOfAverages", "PercentSampling",
              "AcquisitionMatrix", "InPlanePhaseEncodingDirection", "ReceiveCoilName", "TransducerData",
              "TransducerType", "FrameTime", "CineRate", "SOPClassUID"]
COLUMNS = ["volunteer", "visit (guess)", "group", "subgroup (guess, by MRI slice spacing)", "US cine DICOM", "IQ files", "echo tracings",
           "echo observers", "touched-up tracings", "MRI DICOM files", "MRI series", "MRI cropped images",
           "MRI segmentations by people", "MRI observers", "MRI segmentations by a model", "Dixon parts",
           "MRI pixel spacing (mm)", "MRI slice spacing (mm)", "files with a copy elsewhere",
           "labels saved in two versions", "status (guess)"]
# observer or model at the end of a name: ..._ED_15_<observer>.nrrd, ...-Segmentation-<observer>.seg.nrrd
ECHO_OBSERVER = re.compile(r"_(?:ED|ES)_\d+_([A-Za-z]+)\d*\.nrrd$", re.I)
MRI_OBSERVER = re.compile(r"Segmentation-?([^.]*)\.seg\.nrrd$", re.I)
GUESSES = ["Everything marked guess comes from names and headers and has not been checked by a person.",
           "Volunteer number: the 3 or 4 digits after MF in a folder or file name, without leading zeros.",
           "Visit: PRE, POST or POST2 from the file name or a Pre-/Post-Training folder; one row per volunteer and visit.",
           "Visit: a volunteer seen at one visit only gets that visit for files with none in their name.",
           "Versions: several observers trace the same frames; a model's segmentation is counted apart.",
           "Copies: a file with the same name and size in another folder. Counts include each such file once.",
           "Labels matched to an image: same size, then same origin and folder."]


def check_ignored(project: Path) -> None:
    """The export holds real folder names: it must never reach the public repository."""
    probe = (EXPORT_FOLDER / "files.csv").as_posix()
    try:
        code = subprocess.run(["git", "check-ignore", "-q", probe], cwd=project, capture_output=True).returncode
    except OSError:  # git is not installed
        code = None
    if code in (0, 1):
        ignored = code == 0
    else:  # not a git repository, or no git: read .gitignore ourselves
        gitignore = project / ".gitignore"
        ignored = gitignore.exists() and "private/" in gitignore.read_text(encoding="utf-8").split()
    if not ignored:
        raise ValueError(f"{EXPORT_FOLDER.as_posix()} is not ignored by git. Add private/ to .gitignore first.")


def text(value) -> str:
    if value is None or value == "":
        return ""
    if type(value).__name__ == "MultiValue" or isinstance(value, (list, tuple)):
        return "\\".join(text(v) for v in value)
    return str(value).strip()


def dicom_fields(path: str) -> dict:
    import pydicom

    ds = pydicom.dcmread(path, stop_before_pixels=True, force=True, specific_tags=DICOM_TAGS)
    return {name: text(ds.get(name)) for name in DICOM_TAGS}


def nrrd_fields(path: str) -> dict:
    import nrrd

    header = nrrd.read_header(path)
    segments = sorted((k, str(v)) for k, v in header.items() if k.startswith("Segment") and k.endswith("_Name"))
    plain = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in header.items()
             if not (k.startswith("Segment") and k[7:8].isdigit())}
    return {"segment names": "; ".join(v for _, v in segments), "segments": len(segments),
            "header": json.dumps(plain, default=str)[:4000]}


def phase(path: str) -> str:
    """ED or ES (end diastole or end systole) from the file name."""
    name = PurePath(path).name
    found = {m.upper() for m in re.findall(r"(?<![A-Za-z])(ED|ES)(?![A-Za-z])", name)}
    found |= {"ED" for _ in re.findall(r"end[\s_-]*diastol", name, re.IGNORECASE)}
    found |= {"ES" for _ in re.findall(r"end[\s_-]*systol", name, re.IGNORECASE)}
    return found.pop() if len(found) == 1 else ""


def write_csv(path: Path, header: list[str], rows) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:  # the BOM lets Excel read UTF-8
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def volunteer_rows(db: Session, series: list[dict]) -> dict[tuple, dict]:
    """One entry per volunteer and visit."""
    everything = db.execute(select(File.path, File.size_bytes)
                            .where(File.root == ROOT_NAME, File.missing.is_(False))).all()
    seen = Counter((PurePath(path).name.lower(), size) for path, size in everything)
    files = db.execute(select(File, VolunteerFile, ImageInfo)
                       .join(VolunteerFile, VolunteerFile.file_id == File.id)
                       .outerjoin(ImageInfo, ImageInfo.file_id == File.id)
                       .where(File.root == ROOT_NAME, File.missing.is_(False),
                              VolunteerFile.volunteer.is_not(None))).all()
    rows = defaultdict(lambda: {"counts": Counter(), "echo observers": set(), "mri observers": set(),
                                "dixon": set(), "pixel": set(), "slice": set(), "counted": set()})
    for file, guess, info in files:
        row = rows[(guess.volunteer, guess.visit or "")]
        c = row["counts"]
        name = PurePath(file.path).name
        kind = info.kind if info and not info.error else None
        c["files with a copy elsewhere"] += seen[(name.lower(), file.size_bytes)] > 1 and file.size_bytes > 0
        if kind == "label" and not ECHO_OBSERVER.search(name):
            # an MRI segmentation is one piece of work per name; a copy with another size is
            # a second saved version of it, not new work
            if ("label", name.lower()) in row["counted"]:
                c["labels saved in two versions"] += (name.lower(), file.size_bytes) not in row["counted"]
                row["counted"].add((name.lower(), file.size_bytes))
                continue
            row["counted"].add(("label", name.lower()))
        same = (name.lower(), file.size_bytes)
        if file.size_bytes and same in row["counted"]:
            continue  # a copy of a file already counted for this volunteer and visit
        row["counted"].add(same)
        if file.format == "Raw binary .iq":
            c["IQ files"] += 1
        elif file.format == "DICOM" and kind == "image" and guess.modality == "US":
            c["US cine DICOM"] += 1
        elif file.format == "DICOM" and kind == "image" and guess.modality == "MRI":
            c["MRI DICOM files"] += 1
        elif kind == "label" and (match := ECHO_OBSERVER.search(name)):
            c["echo tracings"] += 1
            c["touched-up tracings"] += "touched up" in file.path.lower()
            row["echo observers"].add(match.group(1).lower())
        elif kind == "label":
            who = (match.group(1) if (match := MRI_OBSERVER.search(name)) else "").strip(" .-_")
            if re.search(r"unet|model|auto|pred", who, re.I):
                c["MRI segmentations by a model"] += 1
            else:
                c["MRI segmentations by people"] += 1
                row["mri observers"].add(who.lower() or "(no name)")
        elif kind == "image" and guess.modality == "MRI":
            c["MRI cropped images"] += 1
            if info.spacing:
                parts = info.spacing.split(" x ")
                row["pixel"].add(" x ".join(parts[:2]))
                if len(parts) > 2:
                    row["slice"].add(parts[2])
    for item in series:
        if item["modality"] == "MRI":
            row = rows[(item["volunteer"], item["visit"])]
            row["counts"]["MRI series"] += 1
            if item["values"].get("Dixon part"):
                row["dixon"].add(item["values"]["Dixon part"])
    for row in rows.values():
        c = row["counts"]
        has_us = c["US cine DICOM"] + c["IQ files"] > 0
        has_mri = c["MRI DICOM files"] + c["MRI cropped images"] > 0
        place = ("US + MRI" if has_us and has_mri else "US only" if has_us else
                 "MRI only" if has_mri else "no images")
        work = [w for w, n in (("echo traced", c["echo tracings"]), ("MRI segmented", c["MRI segmentations by people"]))
                if n]
        row["status"] = place + (", " + ", ".join(work) if work else ", untouched")
    return rows


def volunteer_table(rows: dict[tuple, dict]) -> list[list]:
    out = []
    for key in sorted(rows, key=lambda k: (int(k[0]), k[1])):
        row, c = rows[key], rows[key]["counts"]
        slices = sorted(float(v) for v in row["slice"])
        subgroup = f"{group_of(key[0])}, {round(slices[0]):g} mm slices" if slices else ""
        out.append([key[0], key[1], group_of(key[0]), subgroup, c["US cine DICOM"], c["IQ files"], c["echo tracings"],
                    len(row["echo observers"]), c["touched-up tracings"], c["MRI DICOM files"], c["MRI series"],
                    c["MRI cropped images"], c["MRI segmentations by people"], len(row["mri observers"]),
                    c["MRI segmentations by a model"], ", ".join(sorted(row["dixon"])),
                    ", ".join(sorted(row["pixel"])), ", ".join(sorted(row["slice"], key=float)),
                    c["files with a copy elsewhere"], c["labels saved in two versions"], row["status"]])
    return out


def status_counts(rows: dict[str, dict]) -> list[str]:
    counts = Counter((group_of(k[0]), r["status"]) for k, r in rows.items())
    return ["", "VOLUNTEER VISITS BY GROUP AND STATUS (guesses)"] + [
        f"  {group:6} {status:28} {n:>5}" for (group, status), n in sorted(counts.items())]


def write_workbook(path: Path, sheets: dict[str, tuple[list[str], list[list]]]) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Font

    book = Workbook()
    book.remove(book.active)
    for title, (header, rows) in sheets.items():
        sheet = book.create_sheet(title[:31])
        sheet.append(header)
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        for row in rows:
            sheet.append(row)
        sheet.freeze_panes = "A2"
        for column in sheet.columns:
            width = max(len(str(c.value or "")) for c in column)
            sheet.column_dimensions[column[0].column_letter].width = min(max(width + 2, 8), 70)
    book.save(path)


def build_overview(db: Session, root: str, project: Path, progress=lambda text: None) -> tuple[str, Path]:
    """Writes the export and returns the paste-safe summary and the export folder."""
    import os

    check_ignored(project)
    out = project / EXPORT_FOLDER
    out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore")
    logging.getLogger("pydicom").setLevel(logging.CRITICAL)

    progress("reading series headers...")
    series = series_details(db, root)
    rows = volunteer_rows(db, series)
    group_lines = compare_groups(series)
    count_lines = volunteer_report(db) + status_counts(rows)

    files = db.execute(select(File, VolunteerFile, ImageInfo)
                       .outerjoin(VolunteerFile, VolunteerFile.file_id == File.id)
                       .outerjoin(ImageInfo, ImageInfo.file_id == File.id)
                       .where(File.root == ROOT_NAME, File.missing.is_(False)).order_by(File.path)).all()
    write_csv(out / "files.csv",
              ["path", "name", "top folder", "extension", "size bytes", "modified", "format", "status",
               "extension does not match", "volunteer (guess)", "visit (guess)", "phase (ED/ES)",
               "volunteer evidence", "modality", "kind",
               "subject code", "study code", "series code", "series number", "series description",
               "scan date", "sizes", "frames", "pixel spacing", "slice thickness", "dtype", "origin",
               "Dixon part", "header error"],
              ([f.path, PurePath(f.path).name, f.top_folder, f.extension, f.size_bytes,
                datetime.fromtimestamp(f.modified_ns / 1e9).isoformat(timespec="seconds"), f.format, f.status,
                f.mismatch, v.volunteer if v else "", (v.visit or "") if v else "", phase(f.path),
                v.evidence if v else "", (v.modality if v else "") or
                (i.modality if i else ""), i.kind if i else "", i.subject_key if i else "",
                i.study_key if i else "", i.series_key if i else "", i.series_number if i else "",
                i.series_description if i else "", i.scan_date if i else "", i.sizes if i else "",
                i.frames if i else "", i.spacing if i else "", i.thickness if i else "", i.dtype if i else "",
                i.origin if i else "", i.dixon if i else "", i.error if i else ""] for f, v, i in files))

    progress("reading more DICOM fields, one file per series...")
    by_series = defaultdict(list)
    for f, v, i in files:
        if f.format == "DICOM" and i and not i.error:
            by_series[i.series_key or f"file {f.id}"].append((f, v, i))
    series_rows = []
    for key, members in by_series.items():
        f, v, i = min(members, key=lambda m: m[0].path)
        try:
            extra = dicom_fields(os.path.join(root, f.path))
        except Exception as error:
            extra = {name: "" for name in DICOM_TAGS} | {"SOPClassUID": f"(unread: {type(error).__name__})"}
        technical = next((s["values"] for s in series if s.get("first") == f.id), {})
        series_rows.append([str(PurePath(f.path).parent), f.path, len(members), v.volunteer if v else "",
                            (v.visit or "") if v else "",
                            i.modality, i.vendor, i.model, i.subject_key, i.study_key, key, i.dixon,
                            i.sizes, i.frames, i.spacing, i.thickness]
                           + [technical.get(name, "") for name in TECHNICAL] + [extra[n] for n in DICOM_TAGS])
    write_csv(out / "dicom_series.csv",
              ["folder", "first file", "files", "volunteer (guess)", "visit (guess)", "modality", "vendor", "model", "subject code",
               "study code", "series code", "Dixon part", "sizes", "frames", "pixel spacing", "slice thickness"]
              + TECHNICAL + DICOM_TAGS, series_rows)

    progress("reading NRRD headers...")
    nrrd_rows = []
    for f, v, i in files:
        if f.format in ("NRRD", "NRRD header (separate data file)"):
            try:
                extra = nrrd_fields(os.path.join(root, f.path))
            except Exception as error:
                extra = {"segment names": "", "segments": "", "header": f"(unread: {type(error).__name__})"}
            nrrd_rows.append([f.path, v.volunteer if v else "", (v.visit or "") if v else "", i.kind if i else "", i.label_reason if i else "",
                              i.sizes if i else "", i.dtype if i else "", i.spacing if i else "",
                              i.origin if i else "", extra["segments"], extra["segment names"], extra["header"]])
    write_csv(out / "nrrd.csv", ["path", "volunteer (guess)", "visit (guess)", "kind", "label reason", "sizes", "dtype", "spacing",
                                 "origin", "segments", "segment names", "header fields"], nrrd_rows)

    child, parent = aliased(File), aliased(File)
    links = db.execute(select(child.path, parent.path, FileLink.relation, FileLink.evidence, FileLink.confirmed)
                       .join(child, child.id == FileLink.child_id).join(parent, parent.id == FileLink.parent_id)
                       .where(child.root == ROOT_NAME)).all()
    write_csv(out / "links.csv", ["file", "linked to", "relation", "evidence", "confirmed"], links)
    write_csv(out / "volunteers.csv", COLUMNS, volunteer_table(rows))

    progress("looking for documents that explain the data...")
    explainers = find_explainers(db, root, top=50)
    write_csv(out / "documents.csv", ["rank", "score", "format", "path", "words found", "note"],
              [[n, e["score"], e["format"], e["path"], ", ".join(e["terms"]), e["note"]]
               for n, e in enumerate(explainers, 1)])
    (out / "groups.txt").write_text("\n".join(GUESSES + count_lines + group_lines) + "\n", encoding="utf-8")
    write_workbook(out / "overview.xlsx", {
        "Volunteers": (COLUMNS, volunteer_table(rows)),
        "Groups": (["how the groups differ"], [[line] for line in count_lines + group_lines]),
        "Documents": (["rank", "score", "format", "path", "words found", "note"],
                      [[n, e["score"], e["format"], e["path"], ", ".join(e["terms"]), e["note"]]
                       for n, e in enumerate(explainers, 1)]),
        "Read me": (["notes"], [[g] for g in GUESSES]),
    })
    (out / "README.txt").write_text(
        "Metadata export of the lab data, made by scripts/overview.py. Ignored by git: never commit it.\n"
        "No pixel, voxel or IQ values, person names, birth dates or raw patient IDs (codes only).\n"
        "documents.csv lists files that may explain the data by name only; their text is not included.\n"
        + "\n".join(GUESSES) + "\n", encoding="utf-8")

    build_page(out)
    summary = "\n".join(count_lines + group_lines + ["", f"documents that may explain the data: {len(explainers)}"])
    return summary, out


TECHNICAL = ["field strength (T)", "software version", "2D or 3D", "scanning sequence", "sequence variant",
             "sequence name", "spacing between slices (mm)", "repetition time (ms)", "echo time (ms)"]
