"""Find out which file formats the lab data contains:  python scripts/survey.py

Set LAB_DATA in .env first (see .env.example). Data files are only read, never changed.
The printed summary has no file or folder names. Use --summary to print it again.
"""
import argparse
import sys
from pathlib import Path

import yaml
from sqlalchemy.exc import SQLAlchemyError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from labagent import config
from labagent.survey import check_folders, summary, survey

sys.stdout.reconfigure(encoding="utf-8")
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--no-headers", action="store_true", help="only find formats; skip DICOM and NRRD headers")
parser.add_argument("--summary", action="store_true", help="print the last result without scanning")
args = parser.parse_args()
try:
    data, catalog = config.lab_folders()
    check_folders(data, catalog, config.ROOT)
    if not args.summary:
        run = survey(data, catalog, config.load_projects(),
                     lambda count: print(f"  {count} files...", flush=True), not args.no_headers)
        print(", ".join(f"{name}: {count}" for name, count in run.items()) + "\n")
    print(summary(catalog))
except KeyboardInterrupt:
    sys.exit("\nStopped. Finished files are saved; run the same command to continue.")
except ValueError as error:
    sys.exit(f"ERROR: {error}")
except (yaml.YAMLError, KeyError, TypeError, AttributeError):
    sys.exit("ERROR: config/projects.yaml is not in the expected form. Compare it with projects.example.yaml.")
except (OSError, SQLAlchemyError) as error:  # the message could contain a path, so it is not shown
    sys.exit(f"ERROR: could not read or write the catalog ({type(error).__name__}).")
