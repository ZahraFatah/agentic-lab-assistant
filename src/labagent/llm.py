"""Send a question to the model that config/models.yaml gives an agent."""
import json

from . import config
from .ollama import ModelError, post


class CutOff(ModelError):
    """The answer hit the length limit (or was not complete JSON), so it was cut off."""


def chat(agent: str, system: str, user: str, schema: dict, *, model: str | None = None,
         temperature: float = 0, seed: int | None = None, max_tokens: int | None = None) -> dict:
    """Get an answer that follows a JSON schema. model overrides config/models.yaml (Ollama only);
    max_tokens stops an answer that runs on, e.g. a model repeating one line forever."""
    provider, configured = config.model_for(agent)
    if provider != "ollama":  # so a config change alone can never send lab text to the cloud
        raise ModelError(f"Provider '{provider}' is not connected. Only local Ollama models are.")
    options = {"temperature": temperature, "num_ctx": 8192}
    if seed is not None:
        options["seed"] = seed
    if max_tokens:
        options["num_predict"] = max_tokens
    reply = post("chat", {
        "model": model or configured, "stream": False, "think": False, "format": schema, "options": options,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    try:
        answer = json.loads(reply["message"]["content"])
    except ValueError as error:
        raise CutOff("The model returned an incomplete answer. Try a shorter question.") from error
    if reply.get("done_reason") == "length":
        raise CutOff("The answer reached the length limit.")
    return answer
