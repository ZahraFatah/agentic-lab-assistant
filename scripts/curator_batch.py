"""Run the curator agent several times without asking anyone, score each run, and save a summary:
    python scripts/curator_batch.py [RUNS] [--model NAME]     (3 runs by default)

Each run uses a low temperature (0.3) and its own seed, so the runs are really different tries;
both are saved with the results. --model picks another installed Ollama model than the one in
config/models.yaml, e.g. --model qwen3:8b to compare under the same settings.

A local model can give different answers each time, so one run says little. Runs, logs and the
summary go to private/curator_agent/batch-<time>/ (ignored by git). The agent reads only the
metadata export, never images. Scoring needs private/curator_answers.json.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from labagent import config, llm
from labagent.curator_agent import MAX_ANSWER_TOKENS, SCHEMA, Export, run
from labagent.curator_eval import score_values
from labagent.ollama import ModelError
from labagent.overview import EXPORT_FOLDER, check_ignored

sys.stdout.reconfigure(encoding="utf-8")
check_ignored(config.ROOT)
TEMPERATURE = 0.3
args = sys.argv[1:]
override = None
if "--model" in args:
    at = args.index("--model")
    override = args[at + 1]
    del args[at:at + 2]
runs = int(args[0]) if args else 3
export = Export.load(config.ROOT / EXPORT_FOLDER)
if not export.rows:
    sys.exit("ERROR: no export yet. Run python scripts/overview.py first.")
key_file = config.ROOT / "private" / "curator_answers.json"
key = json.loads(key_file.read_text(encoding="utf-8")) if key_file.exists() else None
out = config.ROOT / "private" / "curator_agent" / f"batch-{datetime.now():%Y%m%d-%H%M%S}"
out.mkdir(parents=True, exist_ok=True)
model = "ollama/" + override if override else "/".join(config.model_for("curator"))
print(f"Curator model: {model}")

rows = []
for number in range(1, runs + 1):
    print(f"\n===== run {number} of {runs} =====", flush=True)
    log_file = (out / f"run-{number}.log").open("w", encoding="utf-8")

    def log(text):
        print(text, flush=True)
        log_file.write(text + "\n")
        log_file.flush()  # written as it goes, so a run that stops early still leaves its log

    try:
        seed = 1000 + number
        log(f"model {model}, temperature {TEMPERATURE}, seed {seed}, answer limit {MAX_ANSWER_TOKENS} tokens")
        result = run(export, lambda system, user: llm.chat(
            "curator", system, user, SCHEMA, model=override, temperature=TEMPERATURE, seed=seed,
            max_tokens=MAX_ANSWER_TOKENS), ask=None, log=log)
    except (ModelError, KeyboardInterrupt) as error:
        stopped = "stopped by Ctrl+C" if isinstance(error, KeyboardInterrupt) else f"model error: {error}"
        log(f"RUN STOPPED: {stopped}")
        result = {"accepted": False, "steps": 0, "findings": {}, "notes": [], "error": stopped}
        if isinstance(error, KeyboardInterrupt):
            log_file.close()
            (out / f"run-{number}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            sys.exit(f"Stopped. Partial log saved in {out.relative_to(config.ROOT)}")
    log_file.close()
    (out / f"run-{number}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    scores = score_values(result.get("findings", {}), key, export) if key else {}
    rows.append({"model": model, "temperature": TEMPERATURE, "seed": 1000 + number, "run": number, "accepted": result["accepted"], "steps": result["steps"], **scores})
    if result.get("error"):
        print(f"Run {number} ended early ({result['error']}); going on with the next run.")

columns = [c for c in rows[0] if c not in ("model", "temperature")]
def cell(value):
    return f"{value:.1%}" if isinstance(value, float) else str(value)
table = ["  ".join(f"{c:>15}" for c in columns)]
table += ["  ".join(f"{cell(r.get(c, '')):>15}" for c in columns) for r in rows]
(out / "summary.txt").write_text(f"model: {model}, temperature {TEMPERATURE}, answer limit {MAX_ANSWER_TOKENS}\n" + "\n".join(table) + "\n", encoding="utf-8")
(out / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
print(f"\nmodel: {model}\n" + "\n".join(table))
print(f"\nSaved to {out.relative_to(config.ROOT)}")
if not key:
    print("No answer key found, so the runs were not scored.")
