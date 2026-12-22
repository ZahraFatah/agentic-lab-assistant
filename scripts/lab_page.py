"""Build the overview web page again from the metadata export:  python scripts/lab_page.py

scripts/overview.py already does this. This script only rereads private/lab_metadata/ (no lab
data) and writes lab_data_overview.html there. Open it with:  start private\\lab_metadata\\lab_data_overview.html
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from labagent import config
from labagent.overview import EXPORT_FOLDER, check_ignored
from labagent.page import build_page

check_ignored(config.ROOT)
out = build_page(config.ROOT / EXPORT_FOLDER)
print(f"Written: {out.relative_to(config.ROOT)}")
