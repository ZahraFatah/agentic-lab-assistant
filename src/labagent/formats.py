"""Recognise a file by its first bytes, and use the extension only as a second hint."""
import zlib

HEAD_BYTES = 4096

# format name -> Python package that can read it ("" = nothing extra needed)
PACKAGES = {
    "DICOM": "pydicom", "NIfTI": "nibabel", "Analyze 7.5": "nibabel",
    "NRRD": "pynrrd", "NRRD header (separate data file)": "pynrrd",
    "MATLAB v4/v5": "scipy", "MATLAB v7.3 (HDF5)": "h5py", "HDF5": "h5py",
    "NumPy": "numpy", "PNG": "Pillow", "JPEG": "Pillow", "BMP": "Pillow", "GIF": "Pillow",
    "TIFF": "tifffile", "Video": "opencv-python", "PDF": "pypdf",
    "Word": "python-docx", "Excel": "openpyxl", "PowerPoint": "python-pptx",
    "LZO archive": "python-lzo", "PyTorch model": "torch",
    "Archive": "", "Table (CSV)": "", "Code": "", "Text": "", "Config or metadata": "",
}
IMPORT_NAMES = {"pynrrd": "nrrd", "Pillow": "PIL", "opencv-python": "cv2",
                "python-docx": "docx", "python-pptx": "pptx", "python-lzo": "lzo"}

SIGNATURES = [
    (0, b"NRRD000", "NRRD"), (0, b"MATLAB 5.0 MAT-file", "MATLAB v4/v5"),
    (0, b"MATLAB 7.3 MAT-file", "MATLAB v7.3 (HDF5)"), (0, b"\x89HDF\r\n\x1a\n", "HDF5"),
    (128, b"DICM", "DICOM"), (0, b"\x89PNG\r\n\x1a\n", "PNG"), (0, b"\xff\xd8\xff", "JPEG"),
    (0, b"II*\x00", "TIFF"), (0, b"MM\x00*", "TIFF"), (0, b"II+\x00", "TIFF"),
    (0, b"GIF8", "GIF"), (0, b"\x93NUMPY", "NumPy"), (0, b"%PDF-", "PDF"),
    (4, b"ftyp", "Video"), (0, b"\x1aE\xdf\xa3", "Video"), (0, b"0&\xb2u\x8ef\xcf\x11", "Video"),
    (0, b"\x89LZO", "LZO archive"), (0, b"7z\xbc\xaf\x27\x1c", "Archive"),
    (0, b"Rar!", "Archive"), (257, b"ustar", "Archive"),
]
ZIP_FORMATS = {".docx": "Word", ".xlsx": "Excel", ".pptx": "PowerPoint", ".npz": "NumPy",
               ".pt": "PyTorch model", ".pth": "PyTorch model"}
TEXT_FORMATS = {
    "Table (CSV)": {".csv", ".tsv"},
    "Code": {".py", ".m", ".ipynb", ".r", ".c", ".cpp", ".h", ".sh", ".ps1", ".js", ".ts"},
    "Config or metadata": {".json", ".yml", ".yaml", ".xml", ".toml", ".ini", ".cfg"},
}
# Extensions that promise one format. A different result is reported as a mismatch.
PROMISES = {
    ".dcm": {"DICOM"}, ".nii": {"NIfTI"}, ".nrrd": {"NRRD"},
    ".nhdr": {"NRRD header (separate data file)"}, ".mat": {"MATLAB v4/v5", "MATLAB v7.3 (HDF5)"},
    ".png": {"PNG"}, ".jpg": {"JPEG"}, ".jpeg": {"JPEG"}, ".tif": {"TIFF"}, ".tiff": {"TIFF"},
    ".pdf": {"PDF"}, ".avi": {"Video"}, ".mp4": {"Video"}, ".mov": {"Video"},
}
RAW_EXTENSIONS = {".iq", ".rf", ".raw", ".bin", ".dat", ".img", ".env"}
KNOWN_EXTENSIONS = (set(PROMISES) | RAW_EXTENSIONS | set(ZIP_FORMATS) | set().union(*TEXT_FORMATS.values())
                    | {".gz", ".hdr", ".h5", ".hdf5", ".npy", ".bmp", ".gif", ".wmv", ".mkv", ".zip", ".7z",
                       ".rar", ".tar", ".lzo", ".txt", ".md", ".log", ".db", ".pkl", ".fig", ".seq", ".mha", ".mhd"})


def raw_name(extension: str) -> str:
    return f"Raw binary {extension}" if extension in RAW_EXTENSIONS else "Unknown binary"


def is_text(head: bytes) -> bool:
    if b"\x00" in head:
        return False
    try:
        head.decode("utf-8")
        return True
    except UnicodeDecodeError as error:
        if error.start >= len(head) - 3:  # a character cut in half at the end of the sample
            return True
    printable = sum(b >= 32 or b in b"\t\r\n" for b in head)
    return printable / len(head) > 0.99 and sum(b < 128 for b in head) / len(head) > 0.9


def detect(head: bytes, extension: str) -> str:
    """Name the format of a file from its first HEAD_BYTES bytes."""
    if not head:
        return "Empty file"
    if not any(head):
        return "Only zeros"  # typical for a file that is still being copied
    if head[:2] == b"\x1f\x8b":
        try:
            inner = detect(zlib.decompressobj(31).decompress(head, HEAD_BYTES), "")
        except zlib.error:
            inner = ""
        return inner if inner in PACKAGES and inner not in ("Text", "Archive") else "Archive"
    for offset, signature, name in SIGNATURES:
        if head.startswith(signature, offset):
            if name == "NRRD":
                fields = head.split(b"\n\n")[0].replace(b"\r", b"").lower()
                if b"\ndata file:" in fields or b"\ndatafile:" in fields:
                    return "NRRD header (separate data file)"
            return name
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "Video"
    if head[:2] == b"BM" and extension == ".bmp":
        return "BMP"
    if head[:4] == b"PK\x03\x04":
        return ZIP_FORMATS.get(extension, "Archive")
    for order in ("little", "big"):
        size = int.from_bytes(head[:4], order)
        if size == 348 and len(head) >= 348:
            return "NIfTI" if head[344:347] in (b"n+1", b"ni1") else "Analyze 7.5"
        if size == 540 and head[4:7] in (b"n+2", b"ni2"):
            return "NIfTI"
    if extension == ".dcm" and head[:2] in (b"\x08\x00", b"\x02\x00"):
        return "DICOM"  # older files without the 128-byte preamble
    if is_text(head):
        return next((name for name, group in TEXT_FORMATS.items() if extension in group), "Text")
    if extension == ".mat":
        return "MATLAB v4/v5"  # v4 has no signature
    return raw_name(extension)
