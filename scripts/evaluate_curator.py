"""Score the latest curator agent run against the answer key:  python scripts/evaluate_curator.py [RUN]

The answer key, private/curator_answers.json, holds what people found and stays out of git.
It has a volunteer_regex, a visit_regex and keywords the other findings should mention.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from labagent import config
from labagent.curator_agent import Export
from labagent.curator_eval import score
from labagent.overview import EXPORT_FOLDER

sys.stdout.reconfigure(encoding="utf-8")
runs = sorted((config.ROOT / "private" / "curator_agent").glob("run-*.json"))
run_file = Path(sys.argv[1]) if len(sys.argv) > 1 else (runs[-1] if runs else None)
key_file = config.ROOT / "private" / "curator_answers.json"
if run_file is None or not key_file.exists():
    sys.exit("ERROR: need a run in private/curator_agent/ and private/curator_answers.json.")
result = json.loads(run_file.read_text(encoding="utf-8"))
key = json.loads(key_file.read_text(encoding="utf-8"))
print(f"Run: {run_file.name} ({'accepted' if result['accepted'] else 'not finished'}, {result['steps']} steps)")
for line in score(result.get("findings", {}), key, Export.load(config.ROOT / EXPORT_FOLDER)):
    print(line)
