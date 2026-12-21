"""All settings in one place."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
INDEX_DIR = ROOT / "index"
OLLAMA_URL = os.environ.get("LABAGENT_OLLAMA_URL", "http://127.0.0.1:11434")
CHUNK_TOKENS = 500
OVERLAP_TOKENS = 50
TOP_K = 5
MODELS = yaml.safe_load((ROOT / "config" / "models.yaml").read_text(encoding="utf-8"))
EMBED_MODEL = MODELS["embedding"].removeprefix("ollama/")


def model_for(agent: str) -> tuple[str, str]:
    """The provider and model of an agent, such as ("ollama", "qwen3:8b")."""
    provider, _, model = MODELS["agents"][agent].partition("/")
    return provider, model


def load_projects() -> list[dict]:
    """The projects in config/projects.yaml, or none if the file does not exist yet."""
    path = ROOT / "config" / "projects.yaml"
    if not path.exists():
        return []
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("projects") or []


def read_env_file() -> dict[str, str]:
    """Settings from .env. A real environment variable wins over the file."""
    values = {}
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            name, separator, value = line.partition("=")
            if separator and not name.strip().startswith("#"):
                values[name.strip()] = value.strip().strip("\"'")
    return values | os.environ


def lab_folders() -> tuple[Path, Path]:
    """The data folder (read only) and the catalog folder next to it."""
    settings = read_env_file()
    if not settings.get("LAB_DATA"):
        raise ValueError("LAB_DATA is not set. Copy .env.example to .env and set the path.")
    data = Path(settings["LAB_DATA"]).resolve()
    catalog = settings.get("LAB_CATALOG") or data.parent / f"{data.name}_catalog"
    return data, Path(catalog).resolve()
