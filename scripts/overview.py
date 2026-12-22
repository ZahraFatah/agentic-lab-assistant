"""Everything in one command:  python scripts/overview.py

1. Updates the survey (fast when files have not changed).
2. Pairs US and MRI by the volunteer number in the names.
3. Compares the 300s and 500s groups from the DICOM headers.
4. Looks for documents that explain the data.
5. Writes a metadata export to private/lab_metadata/ (ignored by git): file names, sizes,
   dates, header fields, NRRD segment names and guessed links. Never pixel, voxel or IQ
   values, person names, birth dates or raw patient IDs. overview.xlsx there is for you.
The text printed at the end has counts only.
"""
import os
import sys
from pathlib import Path

import yaml
from sqlalchemy.exc import SQLAlchemyError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from labagent import config
from labagent.catalog import open_catalog
from labagent.overview import build_overview
from labagent.survey import check_folders, survey

sys.stdout.reconfigure(encoding="utf-8")
try:
    data, catalog = config.lab_folders()
    check_folders(data, catalog, config.ROOT)
    try:
        projects = config.load_projects()
    except (yaml.YAMLError, KeyError, TypeError, AttributeError):
        sys.exit("ERROR: config/projects.yaml is not in the expected form. Compare it with projects.example.yaml.")
    print("Updating the survey...", flush=True)
    survey(data, catalog, projects, lambda count: print(f"  {count} files...", flush=True))
    root = str(data)
    if os.name == "nt":
        root = "\\\\?\\" + root
    with open_catalog(catalog) as db:
        summary, out = build_overview(db, root, config.ROOT, lambda text: print(text, flush=True))
    print(summary)
    print(f"\nExport written to {out.relative_to(config.ROOT)} (ignored by git). Open overview.xlsx or lab_data_overview.html there.")
except KeyboardInterrupt:
    sys.exit("\nStopped. Run the same command to continue.")
except ValueError as error:
    sys.exit(f"ERROR: {error}")
except PermissionError:
    sys.exit("ERROR: could not write the overview. Is overview.xlsx or a CSV from the export open in Excel? Close it and run again.")
except (OSError, SQLAlchemyError) as error:  # the message could contain a path, so it is not shown
    sys.exit(f"ERROR: could not read or write the catalog ({type(error).__name__}).")
