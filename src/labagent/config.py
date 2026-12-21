"""All settings in one place."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX_DIR = ROOT / "index"
OLLAMA_URL = os.environ.get("LABAGENT_OLLAMA_URL", "http://127.0.0.1:11434")
EMBED_MODEL = os.environ.get("LABAGENT_EMBED_MODEL", "nomic-embed-text")
CHUNK_TOKENS = 500
OVERLAP_TOKENS = 50
TOP_K = 5
