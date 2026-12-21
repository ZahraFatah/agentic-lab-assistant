"""Step 3: turn text into vectors with the local Ollama server."""
import json
import math
import urllib.error
import urllib.request

from . import config


class OllamaError(RuntimeError):
    pass


def embed(texts: list[str], purpose: str) -> list[list[float]]:
    """purpose is 'document' or 'query': nomic-embed-text is trained with these prefixes."""
    vectors = []
    for i in range(0, len(texts), 16):
        body = {"model": config.EMBED_MODEL,
                "input": [f"search_{purpose}: {t}" for t in texts[i:i + 16]]}
        request = urllib.request.Request(
            f"{config.OLLAMA_URL}/api/embed", json.dumps(body).encode(),
            {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                vectors += json.load(response)["embeddings"]
        except urllib.error.HTTPError as error:
            raise OllamaError(f"Ollama answered {error.code}: {error.read().decode(errors='replace')}") from error
        except OSError as error:
            raise OllamaError(f"Cannot reach Ollama at {config.OLLAMA_URL}: {error}") from error
    return [normalize(v) for v in vectors]


def normalize(vector: list[float]) -> list[float]:
    length = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / length for x in vector]
