"""Build the index:  python scripts/index.py sample_data"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from labagent import config, librarian
from labagent.embedder import OllamaError

sys.stdout.reconfigure(encoding="utf-8")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path, help="folder to read (never modified)")
parser.add_argument("--backend", choices=["ollama", "keyword"], default="ollama",
                    help="ollama = search by meaning; keyword = word matching, no Ollama needed")
args = parser.parse_args()
try:
    catalog = librarian.build_index(args.source, args.backend)
except (OllamaError, FileNotFoundError) as error:
    sys.exit(f"ERROR: {error}\nThe index was not changed.")
for row in catalog:
    print(f"{row['kind']:6} {row['chunks']:3} chunks  {row['status']:12}  {row['path']}")
print(f"\n{len(catalog)} files, {sum(r['chunks'] for r in catalog)} chunks, "
      f"backend={args.backend} -> {config.INDEX_DIR}")
