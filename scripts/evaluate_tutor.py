"""Check the tutor on questions with known answers.

Public sample:  python scripts/evaluate_tutor.py sample_data
Private papers: python scripts/evaluate_tutor.py data/papers --questions eval/tutor.private.json

A question passes if the tutor answers from the expected file and mentions the expected
words, or says "I don't know" when the files hold no answer (expected is empty).
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from labagent import librarian, tutor

sys.stdout.reconfigure(encoding="utf-8")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("--questions", type=Path, default=ROOT / "eval" / "tutor.json")
args = parser.parse_args()
questions = json.loads(args.questions.read_text(encoding="utf-8"))


def verdict(question: dict, result: dict) -> str:
    expected = question["expected"]
    if not expected:
        return "FAIL: answered without a source" if result["answered"] else "ok"
    if not result["answered"]:
        return "FAIL: said I don't know"
    names = [Path(s["path"]).name for s in result["statements"]]
    if not any(name.startswith(tuple(expected)) for name in names):
        return "FAIL: cited the wrong file"
    text = " ".join(s["text"] + " " + s["quote"] for s in result["statements"]).lower()
    missing = [w for w in question.get("mentions", []) if w.lower() not in text]
    return f"FAIL: did not mention {missing}" if missing else "ok"


passed = removed = 0
with tempfile.TemporaryDirectory() as temp:
    librarian.build_index(args.source, "ollama", Path(temp))
    for question in questions:
        result = tutor.ask(question["question"], Path(temp), log=False)
        outcome = verdict(question, result)
        passed += outcome == "ok"
        removed += result["removed"]
        print(f"{outcome:34} {question['question']}")
print(f"\n{passed}/{len(questions)} passed; {removed} statement(s) removed by the quote check")
