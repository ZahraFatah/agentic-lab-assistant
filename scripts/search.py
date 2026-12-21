"""Search the index:  python scripts/search.py "how is ejection fraction computed" """
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from labagent import config, librarian
from labagent.embedder import OllamaError

sys.stdout.reconfigure(encoding="utf-8")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("query")
parser.add_argument("-k", type=int, default=config.TOP_K, help="number of results")
args = parser.parse_args()
try:
    results = librarian.search(args.query, args.k)
except (OllamaError, FileNotFoundError, ValueError) as error:
    sys.exit(f"ERROR: {error}")
if not results:
    print("Nothing found.")
for i, r in enumerate(results, 1):
    print(f"{i}. {r['path']}\n   section: {r['section']}\n   snippet: {r['snippet']}\n   why:     {r['why']}\n")
