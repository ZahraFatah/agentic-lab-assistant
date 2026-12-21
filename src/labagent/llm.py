"""Send a question to the model that config/models.yaml gives an agent."""
import json

from . import config
from .ollama import ModelError, post


def chat(agent: str, system: str, user: str, schema: dict) -> dict:
    """Get an answer that follows a JSON schema."""
    provider, model = config.model_for(agent)
    if provider != "ollama":  # so a config change alone can never send lab text to the cloud
        raise ModelError(f"Provider '{provider}' is not connected. Only local Ollama models are.")
    reply = post("chat", {
        "model": model, "stream": False, "think": False, "format": schema,
        "options": {"temperature": 0, "num_ctx": 8192},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    try:
        return json.loads(reply["message"]["content"])
    except ValueError as error:
        raise ModelError("The model returned an incomplete answer. Try a shorter question.") from error
