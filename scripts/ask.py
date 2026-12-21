"""Ask the tutor:  python scripts/ask.py "What is ejection fraction?" """
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from labagent import tutor
from labagent.ollama import ModelError

sys.stdout.reconfigure(encoding="utf-8")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("question")
args = parser.parse_args()
try:
    result = tutor.ask(args.question)
except (ModelError, FileNotFoundError, ValueError) as error:
    sys.exit(f"ERROR: {error}")
if not result["answered"]:
    print("I don't know: the indexed files do not answer this.")
for i, s in enumerate(result["statements"], 1):
    print(f"{i}. {s['text']}\n   source: {Path(s['path']).name}, {s['section']}\n   quote:  \"{s['quote']}\"\n")
if result["removed"]:
    print(f"({result['removed']} statement(s) removed: the quote was not found in the source.)")
