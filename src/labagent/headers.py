"""Read the header of a DICOM or NRRD file, never the image itself."""
import hashlib
import re
from datetime import date

DIXON_WORDS = {"water": ("WATER", "W"), "fat": ("FAT", "F"),
               "in phase": ("IN_PHASE", "IP", "INPHASE"), "out of phase": ("OUT_PHASE", "OP", "OPP", "OUTPHASE")}
LABEL_TYPES = {"uint8", "int8", "uchar", "unsigned char", "signed char", "uint16", "int16", "ushort", "short",
               "unsigned short", "signed short"}
LABEL_WORDS = re.compile(r"seg|label|mask|roi|trace|contour", re.I)
# layered echo tracings are named <id>_<scan>_<ED or ES>_<frame>_<observer>.nrrd
TRACING_NAME = re.compile(r"_(ED|ES)_\d+_[A-Za-z]+\d*\.nrrd$", re.I)
READER_VERSION = 2  # raise when the rules below change, so old headers are read again


def pseudonym(value: str, salt: str) -> str:
    """A stable code instead of an ID: the same person gets the same code, but the ID cannot be read back."""
    return hashlib.sha256((salt + value).encode()).hexdigest()[:12]


def numbers(value) -> str | None:
    if value is None or value == "":
        return None
    items = value if isinstance(value, (list, tuple)) or hasattr(value, "__iter__") and not isinstance(value, str) else [value]
    return " x ".join(f"{float(v):g}" for v in items)


def dixon_part(image_type: list[str], description: str) -> str | None:
    tokens = {t.upper() for t in image_type}
    for name, codes in DIXON_WORDS.items():
        if tokens & set(codes):
            return name
    text = description.lower()
    for name in DIXON_WORDS:
        if name in text or name.replace(" ", "") in text.replace(" ", ""):
            return name
    return None


def read_dicom(path: str, salt: str) -> dict:
    import pydicom

    ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)

    def get(name, default=None):
        value = ds.get(name)
        if (value is None or value == "") and name in ("PixelSpacing", "SliceThickness", "SpacingBetweenSlices"):
            value = shared_measure(ds, name)  # enhanced (multi-frame) files keep these in a sequence
        return default if value is None or value == "" else value

    image_type = [str(t) for t in get("ImageType", [])]
    description = str(get("SeriesDescription", "") or get("ProtocolName", ""))
    patient = str(get("PatientID", "")).strip()
    study_date = str(get("StudyDate", "") or get("AcquisitionDate", ""))
    modality = str(get("Modality", "") or "unknown")
    return {
        "kind": "image", "modality": "MRI" if modality == "MR" else modality,
        "vendor": str(get("Manufacturer", "")).strip() or None,
        "model": str(get("ManufacturerModelName", "")).strip() or None,
        # an empty or placeholder ID says nothing about who it is
        "subject_key": pseudonym(patient, salt) if patient and patient.lower() not in ("anonymous", "anon", "unknown", "0") else None,
        "study_key": pseudonym(str(get("StudyInstanceUID", "")), salt) if get("StudyInstanceUID") else None,
        "series_key": pseudonym(str(get("SeriesInstanceUID", "")), salt) if get("SeriesInstanceUID") else None,
        "series_number": int(get("SeriesNumber")) if get("SeriesNumber") is not None else None,
        "series_description": description or None,
        "image_type": "\\".join(image_type) or None,
        "dixon": dixon_part(image_type, description) if modality == "MR" else None,
        "scan_date": date(int(study_date[:4]), int(study_date[4:6]), int(study_date[6:8]))
        if re.fullmatch(r"\d{8}", study_date) else None,
        "sizes": numbers([get("Columns"), get("Rows")]) if get("Columns") is not None and get("Rows") is not None else None,
        "frames": int(get("NumberOfFrames")) if get("NumberOfFrames") is not None else None,
        "spacing": numbers(get("PixelSpacing")),
        "thickness": float(get("SliceThickness")) if get("SliceThickness") is not None else None,
    }


def shared_measure(ds, name: str):
    """PixelSpacing and SliceThickness of an enhanced DICOM file, from its shared or first frame group."""
    for group in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"):
        try:
            value = ds[group][0].PixelMeasuresSequence[0].get(name)
        except (KeyError, IndexError, AttributeError, TypeError):
            continue
        if value not in (None, ""):
            return value
    return None


def read_nrrd(path: str, name: str) -> dict:
    import nrrd

    header = nrrd.read_header(path)
    sizes = [int(s) for s in header.get("sizes", [])]
    kinds = [str(k).lower() for k in header.get("kinds", [])] or ["domain"] * len(sizes)
    spatial = [s for s, k in zip(sizes, kinds) if k in ("domain", "space")] or sizes
    dtype = str(header.get("type", "")).lower()
    directions = header.get("space directions")
    spacing = None
    if directions is not None:
        lengths = [sum(float(c) ** 2 for c in row) ** 0.5 for row in directions
                   if row is not None and not any(c != c for c in row)]  # rows of NaN are not spatial
        spacing = " x ".join(f"{v:.4g}" for v in lengths) or None
    origin = header.get("space origin")
    if any(key.startswith("Segment") for key in header):
        kind, reason = "label", "Slicer segmentation fields in the header"
    elif dtype in LABEL_TYPES and LABEL_WORDS.search(name):
        kind, reason = "label", "integer type and a label-like file name"
    elif len(sizes) == 4 and TRACING_NAME.search(name):
        kind, reason = "label", "layered echo tracing (ED or ES frame in the name)"
    else:
        kind, reason = "image", None
    return {"kind": kind, "label_reason": reason, "modality": None, "dtype": dtype,
            "sizes": " x ".join(map(str, spatial)), "spacing": spacing,
            "origin": " ".join(f"{float(v):.1f}" for v in origin) if origin is not None else None}
