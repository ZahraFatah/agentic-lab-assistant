"""Score the orchestrator over several runs, and compare models:
    python scripts/evaluate_orchestrator.py --runs 3 --model qwen3:8b qwen3:30b-a3b

Without --model it uses the one in config/models.yaml. Two things are scored:
  routing   was the right agent chosen? (eval/orchestrator.json; the agents are stand-ins)
  lab data  was the question turned into the right table query? (eval/lab_data.json, on the
            invented table eval/sample_volunteers.csv)
If they exist, eval/orchestrator.private.json and eval/lab_data.private.json are added; the
private lab data questions use the real overview table.

Each run has a low temperature (0.3) and its own seed. Every answer is saved as soon as it is
there, in private/orchestrator/eval-<time>/ (ignored by git), so Ctrl+C loses nothing.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from labagent import config
from labagent.lab_data import Table
from labagent.orchestrator import MAX_ANSWER_TOKENS, local_model
from labagent.orchestrator_eval import score_data, score_route
from labagent.overview import EXPORT_FOLDER, check_ignored

TEMPERATURE = 0.3
sys.stdout.reconfigure(encoding="utf-8")
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--runs", type=int, default=3)
parser.add_argument("--model", nargs="+", default=[config.model_for("orchestrator")[1]])
parser.add_argument("--public-only", action="store_true", help="skip the private questions")
parser.add_argument("--part", choices=["routing", "data"], help="score only one of the two, which is faster")
args = parser.parse_args()
if args.runs < 1:
    parser.error("--runs must be at least 1")
check_ignored(config.ROOT)


def read(name: str) -> list[dict]:
    path = config.ROOT / "eval" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


tasks = [(score_route, item, ()) for item in read("orchestrator.json")]
tasks += [(score_data, item, (Table.load(config.ROOT / "eval" / "sample_volunteers.csv",
                                              config.ROOT / "eval" / "sample_files.csv"),))
          for item in read("lab_data.json")]
if not args.public_only:
    tasks += [(score_route, item, ()) for item in read("orchestrator.private.json")]
    if private := read("lab_data.private.json"):
        real = Table.load(config.ROOT / EXPORT_FOLDER / "volunteers.csv")
        tasks += [(score_data, item, (real,)) for item in private]

if args.part:
    tasks = [task for task in tasks if task[0] is (score_route if args.part == "routing" else score_data)]

out = config.ROOT / "private" / "orchestrator" / f"eval-{datetime.now():%Y%m%d-%H%M%S}"
out.mkdir(parents=True)
rows = []


def summary() -> str:
    """Passes per kind and run for each model, then every question that failed at least once."""
    text = [f"temperature {TEMPERATURE}, answer limit {MAX_ANSWER_TOKENS} tokens, seeds 1001 to {1000 + args.runs}"]
    for model in dict.fromkeys(r["model"] for r in rows):
        mine = [r for r in rows if r["model"] == model]
        runs = sorted({r["run"] for r in mine})
        text += ["", f"{model}: {sum(r['seconds'] for r in mine) / len(mine):.1f} s per question",
                 f"  {'':14}" + "".join(f"{f'run {n}':>9}" for n in runs)]
        for kind in [*dict.fromkeys(r["kind"] for r in mine), "all"]:
            cells = []
            for n in runs:
                some = [r["ok"] for r in mine if r["run"] == n and kind in (r["kind"], "all")]
                cells.append(f"{f'{sum(some)}/{len(some)}':>9}")
            text.append(f"  {kind:14}" + "".join(cells))
        by_question = defaultdict(list)
        for r in mine:
            by_question[r["question"]].append(r)
        for question, tries in by_question.items():
            wrong = [r["error"] or r["got"] for r in tries if not r["ok"]]
            if wrong:
                text.append(f"  failed {len(wrong)} of {len(tries)}: {question}\n"
                            f"      expected {tries[0]['expected']}; got {' | '.join(dict.fromkeys(wrong))}")
    return "\n".join(text)


stopped = False
try:
    with (out / "answers.jsonl").open("w", encoding="utf-8") as f:
        for model in args.model:
            for run in range(1, args.runs + 1):
                print(f"\n===== {model}, run {run} of {args.runs} =====", flush=True)
                chat_with = local_model(model, TEMPERATURE, 1000 + run)
                for score, item, extra in tasks:
                    started = time.perf_counter()
                    row = score(item, *extra, chat_with)
                    row = {"model": model, "run": run, "seed": 1000 + run, **row,
                           "seconds": round(time.perf_counter() - started, 2)}
                    if row["error"] and "Ollama" in row["error"]:
                        sys.exit(f"ERROR: {row['error']}")  # not a wrong answer: nothing was tested
                    rows.append(row)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"{'ok  ' if row['ok'] else 'FAIL'} {row['question']}"
                          + ("" if row["ok"] else f"\n       expected {row['expected']}, got {row['got']}"), flush=True)
except KeyboardInterrupt:
    stopped = True
finally:
    if rows:
        (out / "summary.txt").write_text(summary() + "\n", encoding="utf-8")
        print(f"\n{'STOPPED EARLY. ' if stopped else ''}{summary()}")
        print(f"\nSaved to {out.relative_to(config.ROOT)}")
