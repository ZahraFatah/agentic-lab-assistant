"""Find the documents in the lab data that explain it:  python scripts/find_notes.py

Looks through text, CSV, XML, PDF, Word and Excel files for words such as protocol,
slice thickness, spacing, scanner and the MF volunteer numbers, and lists the most likely ones.

The output shows FILE NAMES AND PIECES OF TEXT. It is for your own screen only:
do not paste it into a chat. Nothing is saved. Run python scripts/survey.py first.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from labagent import config
from labagent.catalog import open_catalog
from labagent.notes import find_explainers
from labagent.survey import check_folders

WARNING = "=" * 78 + "\n  FOR YOUR SCREEN ONLY: file names and text from the lab data. Do not paste into a chat.\n" + "=" * 78

sys.stdout.reconfigure(encoding="utf-8")
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--top", type=int, default=25, help="how many files to list (default 25)")
args = parser.parse_args()
try:
    data, catalog = config.lab_folders()
    check_folders(data, catalog, config.ROOT)
    if not (catalog / "lab.db").exists():
        sys.exit("ERROR: no catalog yet. Run python scripts/survey.py first.")
    root = str(data)
    if os.name == "nt":
        root = "\\\\?\\" + root
    with open_catalog(catalog) as db:
        results = find_explainers(db, root, args.top, lambda count: print(f"  {count} documents...", flush=True))
    print(WARNING)
    if not results:
        print("  No text, CSV, XML, PDF, Word or Excel file mentions these words.")
    for rank, item in enumerate(results, 1):
        print(f"\n{rank:>2}. score {item['score']}  [{item['format']}]  {item['path']}")
        print(f"    words found: {', '.join(item['terms']) or 'only in the name'}")
        if item["snippet"]:
            print(f"    text: ...{item['snippet']}...")
        if item["note"]:
            print(f"    {item['note']}")
    print("\n" + WARNING)
except ValueError as error:
    sys.exit(f"ERROR: {error}")
except Exception as error:
    sys.exit(f"ERROR: the search stopped ({type(error).__name__}).")
