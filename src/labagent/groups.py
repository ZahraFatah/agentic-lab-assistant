"""How do the 300s and the 500s volunteers differ? Compare their DICOM headers.

Counts only. One file of each series is read again for its technical tags, in memory.
Free text from headers is shown only if it looks like a plain technical code; series
descriptions are never shown, because they can hold anything.
"""
import logging
import os
import re
import warnings
from collections import Counter, defaultdict

from sqlalchemy import select
from sqlalchemy.orm import Session

from .catalog import File, ImageInfo, VolunteerFile
from .curator import ROOT_NAME
from .headers import shared_measure
from .survey import scanner_name
from .volunteers import group_of

PLAIN = re.compile(r"[A-Za-z0-9 ._\-*+]{1,30}")
SCANNING = {"SE", "IR", "GR", "EP", "RM"}
VARIANT = {"SK", "MTC", "SS", "TRSS", "SP", "MP", "OSP", "NONE"}
TAGS = ["MagneticFieldStrength", "SoftwareVersions", "MRAcquisitionType", "ScanningSequence",
        "SequenceVariant", "SequenceName", "SpacingBetweenSlices", "RepetitionTime", "EchoTime"]


def mm(value) -> str | None:
    try:
        return f"{round(float(value), 2):g}"
    except (TypeError, ValueError):
        return None


def codes(value, allowed: set) -> str | None:
    items = [str(v).strip().upper() for v in (value if isinstance(value, (list, tuple)) or
                                               type(value).__name__ == "MultiValue" else [value])]
    items = [v for v in items if v]
    return "\\".join(items) if items and all(v in allowed for v in items) else (None if not items else "(other)")


def plain(value) -> str | None:
    if value is None or value == "":
        return None
    text = "\\".join(str(v) for v in value) if type(value).__name__ == "MultiValue" else str(value)
    return text.strip() if PLAIN.fullmatch(text.strip()) else "(other)"


def technical_tags(path: str) -> dict:
    import pydicom

    ds = pydicom.dcmread(path, stop_before_pixels=True, force=True,
                         specific_tags=TAGS + ["SharedFunctionalGroupsSequence"])
    strength = mm(ds.get("MagneticFieldStrength"))
    return {"field strength (T)": strength,
            "software version": plain(ds.get("SoftwareVersions")),
            "2D or 3D": codes(ds.get("MRAcquisitionType"), {"2D", "3D"}),
            "scanning sequence": codes(ds.get("ScanningSequence"), SCANNING),
            "sequence variant": codes(ds.get("SequenceVariant"), VARIANT),
            "sequence name": plain(ds.get("SequenceName")),
            "spacing between slices (mm)": mm(ds.get("SpacingBetweenSlices") or shared_measure(ds, "SpacingBetweenSlices")),
            "repetition time (ms)": mm(ds.get("RepetitionTime")),
            "echo time (ms)": mm(ds.get("EchoTime"))}


def series_details(db: Session, root: str, read_tags=technical_tags) -> list[dict]:
    """One entry per DICOM series that has a volunteer number: group, modality and its settings."""
    rows = db.execute(select(File, ImageInfo, VolunteerFile.volunteer, VolunteerFile.visit)
                      .join(ImageInfo, ImageInfo.file_id == File.id)
                      .join(VolunteerFile, VolunteerFile.file_id == File.id)
                      .where(File.root == ROOT_NAME, File.missing.is_(False), File.format == "DICOM",
                             ImageInfo.error.is_(None), ImageInfo.kind == "image",
                             ImageInfo.modality.in_(("US", "MRI")),
                             VolunteerFile.volunteer.is_not(None))).all()
    series = defaultdict(list)
    for file, info, volunteer, visit in rows:
        series[(volunteer, visit or "", info.modality, info.series_key or f"file {file.id}")].append((file, info))

    warnings.simplefilter("ignore")
    logging.getLogger("pydicom").setLevel(logging.CRITICAL)
    found = []
    for (volunteer, visit, modality, _), files in series.items():
        file, info = min(files, key=lambda item: item[0].path)
        values = {"scanner": scanner_name(info.vendor, info.model),
                  "matrix (columns x rows)": info.sizes,
                  "pixel spacing (mm)": " x ".join(filter(None, map(mm, (info.spacing or "").split(" x ")))) or None,
                  "slice thickness (mm)": mm(info.thickness),
                  "slices or frames per series": str(info.frames or len(files)),
                  "Dixon part": info.dixon}
        unread = False
        try:
            values |= read_tags(os.path.join(root, file.path))
        except Exception:
            unread = True
        found.append({"first": file.id, "volunteer": volunteer, "visit": visit, "group": group_of(volunteer), "modality": modality,
                      "files": len(files), "values": values, "unread": unread})
    return found


def compare_groups(series: list[dict]) -> list[str]:
    values = defaultdict(lambda: defaultdict(Counter))  # (group, modality) -> attribute -> value counts
    volunteers, counts = defaultdict(set), Counter()
    for item in series:
        key = (item["group"], item["modality"])
        counts[key] += 1
        volunteers[key].add(item["volunteer"])
        for attribute, value in item["values"].items():
            if value:
                values[key][attribute][value] += 1

    lines = ["", "HOW THE VOLUNTEER GROUPS DIFFER (DICOM headers, counts of series; nothing saved)"]
    if not counts:
        return lines + ["  no DICOM images with a volunteer number yet"]
    order = {"300s": 0, "500s": 1, "other": 2}
    for key in sorted(counts, key=lambda k: (k[1], order[k[0]])):
        lines.append(f"  {key[0]} {key[1]}: {len(volunteers[key])} volunteers, {counts[key]} series")
        for attribute, counter in values[key].items():
            shown = ", ".join(f"{value} x{n}" for value, n in counter.most_common(5))
            if len(counter) > 5:
                shown += f", +{len(counter) - 5} more values"
            lines.append(f"    {attribute:30} {shown}")
    unread = sum(item["unread"] for item in series)
    if unread:
        lines.append(f"  series whose header could not be read again: {unread}")
    return lines
