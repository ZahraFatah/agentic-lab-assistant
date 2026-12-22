"""Count why US and MRI subjects do not pair up, why labels find no image, and where .iq files sit.

Run python scripts/survey.py first. Data files are only read. Prints counts only.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from labagent import config
from labagent.catalog import open_catalog
from labagent.diagnose import diagnose
from labagent.survey import check_folders

sys.stdout.reconfigure(encoding="utf-8")
try:
    data, catalog = config.lab_folders()
    check_folders(data, catalog, config.ROOT)
    if not (catalog / "lab.db").exists():
        sys.exit("ERROR: no catalog yet. Run python scripts/survey.py first.")
    root = str(data)
    if os.name == "nt":
        root = "\\\\?\\" + root
    with open_catalog(catalog) as db:
        print(diagnose(db, root))
except ValueError as error:
    sys.exit(f"ERROR: {error}")
except Exception as error:  # the message could contain a path or a name, so it is not shown
    sys.exit(f"ERROR: the diagnosis stopped ({type(error).__name__}).")
