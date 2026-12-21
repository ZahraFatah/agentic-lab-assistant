"""Score the search on questions with known answers.

Public sample:  python scripts/evaluate.py sample_data
Private papers: python scripts/evaluate.py data/papers --questions eval/questions.private.json

hit@3 = share of questions whose expected file is among the first 3 results.
"""
import argparse
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from labagent import librarian

sys.stdout.reconfigure(encoding="utf-8")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions.json")
args = parser.parse_args()
questions = json.loads(args.questions.read_text(encoding="utf-8"))


def position(question: dict, index_dir: Path, mode: str) -> int | None:
    results = librarian.search(question["question"], 3, index_dir, mode, log=False)
    for i, result in enumerate(results, 1):
        if Path(result["path"]).name.startswith(tuple(question["expected"])):
            return i
    return None


with tempfile.TemporaryDirectory() as temp:
    folders = {True: Path(temp) / "dropped", False: Path(temp) / "kept"}
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda drop: librarian.build_index(
            args.source, "ollama", folders[drop], drop_references=drop), folders))
    print(f"{'setup':34} {'English hit@1':>14} {'hit@3':>8} {'Persian hit@3':>14}")
    for drop, folder in folders.items():
        for mode in ("semantic", "hybrid"):
            found = [position(q, folder, mode) for q in questions]
            en = [f for f, q in zip(found, questions) if q["language"] == "en"]
            fa = [f for f, q in zip(found, questions) if q["language"] == "fa"]
            name = f"{mode}, references {'dropped' if drop else 'kept'}"
            print(f"{name:34} {en.count(1):>11}/{len(en)} {len(en) - en.count(None):>5}/{len(en)} "
                  f"{len(fa) - fa.count(None):>12}/{len(fa)}")
print("\nMissed by the last setup:")
for q, f in zip(questions, found):
    if f is None:
        print(" -", q["question"])
