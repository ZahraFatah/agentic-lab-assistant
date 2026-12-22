"""Copy chosen documents from the lab data into private/documents/ (ignored by git).

    python scripts/copy_documents.py LIST_FILE

LIST_FILE has one path per line, relative to LAB_DATA, as in private/lab_metadata/files.csv.
Only the listed files are read; the originals are not changed. Each copy keeps its folders,
so files with the same name stay apart.
"""
import os
import shutil
import sys
from pathlib import Path, PureWindowsPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from labagent import config
from labagent.overview import check_ignored

TARGET = Path("private") / "documents"

sys.stdout.reconfigure(encoding="utf-8")
if len(sys.argv) != 2:
    sys.exit(__doc__)
data, _ = config.lab_folders()
check_ignored(config.ROOT)  # private/ must be ignored before anything is copied into it
root = str(data)
if os.name == "nt":
    root = "\\\\?\\" + root
copied = 0
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    relative = PureWindowsPath(line.strip())
    if not line.strip() or relative.is_absolute() or ".." in relative.parts:
        continue  # only plain paths inside the data folder
    target = config.ROOT / TARGET / Path(*relative.parts)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(os.path.join(root, *relative.parts), target)
    copied += 1
print(f"copied {copied} files to {TARGET.as_posix()}")
