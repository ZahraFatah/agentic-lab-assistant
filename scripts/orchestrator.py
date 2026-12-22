"""Ask the lab assistant; it picks the right agent:  python scripts/orchestrator.py "Which volunteers have no MRI?"

Everything runs on this computer. Lab data questions are answered from private/lab_metadata/
(made by scripts/overview.py), paper questions from index/ (made by scripts/index.py). Each
answer is also saved in private/orchestrator/answers.jsonl (ignored by git).
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from labagent import config, orchestrator
from labagent.overview import check_ignored

sys.stdout.reconfigure(encoding="utf-8")
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("question")
parser.add_argument("--model", help="another installed Ollama model for the orchestrator, e.g. qwen3:30b-a3b")
args = parser.parse_args()
check_ignored(config.ROOT)

result = orchestrator.ask(args.question, orchestrator.local_model(args.model), log=lambda text: print(text, flush=True))
print("\n" + orchestrator.report(result))
out = config.ROOT / "private" / "orchestrator"
out.mkdir(parents=True, exist_ok=True)
with (out / "answers.jsonl").open("a", encoding="utf-8") as f:
    f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), **result}, ensure_ascii=False) + "\n")
sys.exit(1 if result["status"] == "failed" else 0)
