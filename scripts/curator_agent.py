"""Let the curator agent explore the metadata export on its own:  python scripts/curator_agent.py

Run scripts/overview.py first. The agent reads only private/lab_metadata/ (names, counts,
header fields), never images. A local Ollama model decides each step; it may ask you a
question in this window:
type the answer and press Enter. Run this command on its own, not pasted together with another. The run is saved to private/curator_agent/ (ignored by git).
"""
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from labagent import config, llm
from labagent.curator_agent import MAX_ANSWER_TOKENS, SCHEMA, Export, run
from labagent.ollama import ModelError
from labagent.overview import EXPORT_FOLDER, check_ignored

sys.stdout.reconfigure(encoding="utf-8")
check_ignored(config.ROOT)
export = Export.load(config.ROOT / EXPORT_FOLDER)
if not export.rows:
    sys.exit("ERROR: no export yet. Run python scripts/overview.py first.")
out = config.ROOT / "private" / "curator_agent"
out.mkdir(parents=True, exist_ok=True)
stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
log_lines = []


def log(text):
    print(text, flush=True)
    log_lines.append(text)


def ask(question):
    """Ask in this window. Text typed or pasted before the question is thrown away first, so a
    pasted second command cannot become the answer by accident."""
    try:
        import msvcrt  # Windows only
        while msvcrt.kbhit():
            msvcrt.getwch()
    except ImportError:
        pass
    print("\n" + "=" * 60)
    print("The curator has a question for you (type an answer and press Enter;")
    print("press Enter alone to skip):")
    answer = input(question.strip() + "\n> ").strip()
    log(f"    you answered: {answer or '(no answer)'}")
    print("Thanks. The curator is thinking again; this can take a minute.")
    print("=" * 60)
    return answer


try:
    result = run(export, lambda system, user: llm.chat("curator", system, user, SCHEMA,
                                                  max_tokens=MAX_ANSWER_TOKENS), ask=ask, log=log)
except ModelError as error:
    sys.exit(f"ERROR: {error} Is Ollama running?")
(out / f"run-{stamp}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
(out / f"run-{stamp}.log").write_text("\n".join(log_lines), encoding="utf-8")
print(f"\n{'Accepted' if result['accepted'] else 'Not finished'} after {result['steps']} steps. "
      f"Saved to private/curator_agent/run-{stamp}.json")
print("Score it with: python scripts/evaluate_curator.py")
