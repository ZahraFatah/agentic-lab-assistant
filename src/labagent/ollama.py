"""The one place that talks to the local Ollama server."""
import json
import urllib.error
import urllib.request

from . import config


class ModelError(RuntimeError):
    pass


def post(endpoint: str, body: dict) -> dict:
    request = urllib.request.Request(
        f"{config.OLLAMA_URL}/api/{endpoint}", json.dumps(body).encode(),
        {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise ModelError(f"Ollama answered {error.code}: {error.read().decode(errors='replace')}") from error
    except OSError as error:
        raise ModelError(f"Cannot reach Ollama at {config.OLLAMA_URL}: {error}") from error
