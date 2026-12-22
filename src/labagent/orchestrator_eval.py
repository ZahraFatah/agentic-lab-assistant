"""Score the orchestrator on questions with known answers. Nothing here reads lab data."""
from . import lab_data, orchestrator

TEST_ERROR = "stopped on purpose by the test"


def stand_ins(failing: str | None) -> dict:
    """Fake agents, so routing is scored without searching papers; one can be made to fail."""
    def fake(name):
        def answer(question):
            if name == failing:
                raise RuntimeError(TEST_ERROR)
            return {"answered": True, "lines": [f"answer of the {name}"]}
        return answer
    return {name: fake(name) for name in orchestrator.AGENTS}


def score_route(item: dict, chat_with) -> dict:
    failing = item.get("fail")
    result = orchestrator.ask(item["question"], chat_with, stand_ins(failing))
    got = orchestrator.route_of(result)
    ok = got in item["expected"]
    if ok and failing:  # the failure must be told, and the other agents' answers must survive
        text = orchestrator.report(result)
        others = [s["agent"] for s in result["steps"] if s["agent"] != failing]
        ok = (TEST_ERROR in text and all(f"answer of the {a}" in text for a in others)
              and result["status"] == ("partly" if others else "failed"))
    return {"kind": item["kind"], "question": item["question"], "expected": " or ".join(item["expected"]),
            "got": got, "ok": ok, "error": result["error"], "detail": result["plan"]}


def score_data(item: dict, table: lab_data.Table, chat_with) -> dict:
    expected, error, query = item["volunteers"], None, None
    try:
        result = lab_data.ask(item["question"], table, chat_with)
        got, query = result["volunteers"], result["query"]
        ok = (got == expected and result["unknown"] == item.get("unknown", [])
              and set(item.get("shows", [])) <= set(result["shown"]))
        got = f"{got}, shows {result['shown']}"
    except Exception as problem:
        ok, got, error = False, "error", f"{type(problem).__name__}: {problem}"
    wanted = f"{expected}" + (f", shows {item['shows']}" if item.get("shows") else "")
    return {"kind": "lab data", "question": item["question"], "expected": wanted, "got": got, "ok": ok,
            "error": error, "detail": query}
