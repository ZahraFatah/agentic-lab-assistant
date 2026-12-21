"""Step 3: turn text into vectors with the local Ollama server."""
import math

from . import config
from .ollama import post


def embed(texts: list[str], purpose: str) -> list[list[float]]:
    """purpose is 'document' or 'query': nomic-embed-text is trained with these prefixes."""
    vectors = []
    for i in range(0, len(texts), 16):
        vectors += post("embed", {"model": config.EMBED_MODEL,
                                  "input": [f"search_{purpose}: {t}" for t in texts[i:i + 16]]})["embeddings"]
    return [normalize(v) for v in vectors]


def normalize(vector: list[float]) -> list[float]:
    length = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / length for x in vector]
