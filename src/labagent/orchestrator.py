"""The orchestrator: decides which agent answers a question, runs it and passes the answer on.

The loop is plain Python:
  1. the model writes a plan: up to 3 steps (an agent and its question), or "clarify", or
     "out_of_scope"
  2. Python checks the plan; a rejected plan goes back once with the reason
  3. Python runs the steps one by one; an agent that fails is reported and the others still run
  4. Python joins the answers. No model rewrites them, so sources and errors arrive unchanged
"""
import re
from pathlib import Path

from . import authors, config, lab_data, librarian, tutor
from .llm import CutOff, chat
from .overview import EXPORT_FOLDER

MAX_STEPS = 3
MAX_TRIES = 2
MAX_ANSWER_TOKENS = 600  # a plan needs about 150; this stops a model that repeats itself

AGENTS = {
    "librarian": "Finds WHERE something is written: which papers, documents or code files, and the passages. "
                 "Also lists the papers of an author.",
    "tutor": "Explains WHAT something is, how it works or why, from the lab's papers, with a source for each "
             "statement.",
    "curator": "Knows WHAT DATA the lab has: counts and lists of volunteers, visits, ultrasound, MRI, IQ files, "
               "tracings, segmentations and scan spacing, which folder they are in, and which data are best for a test.",
}
PLAN = f"""You are the dispatcher of a cardiac ultrasound and MRI lab. You never answer the question
yourself: you decide who should. The agents are:
{chr(10).join(f"- {name}: {what}" for name, what in AGENTS.items())}

Choose one decision:
- "answer": give 1 to {MAX_STEPS} steps. Each step has an agent, the "part" of the question it answers
  (copied word for word) and a complete question for the agent that adds nothing the person did not ask. Most questions have one part and need
  one agent. Use two only when the person asks for two things, and then copy a different part for each.
  "and why", "sort them" or "where are they" belongs to the part it is about, not to a second agent.
  Asking which paper, document or code file says something is for the librarian alone. Use the curator only when
  the person asks about the lab's own volunteers and scans, not about papers, documents or concepts.
- "clarify": the question is too vague to tell what is wanted, for example it does not say what "it" is or
  what to find out about a topic. Write one short question back to the person in "clarify".
- "out_of_scope": it is not about the lab's papers, methods or data, or it asks for something no
  agent can do. The agents only read: they cannot look at images, or change or delete files.
A clear question about the heart, heart imaging or image analysis is in scope, even if the papers may not
answer it. Leave steps empty unless the decision is "answer", and "clarify" empty unless it is "clarify"."""
SCHEMA = {
    "type": "object", "required": ["thought", "decision", "steps", "clarify"],
    "properties": {
        "thought": {"type": "string"},
        "decision": {"type": "string", "enum": ["answer", "clarify", "out_of_scope"]},
        "steps": {"type": "array", "maxItems": MAX_STEPS, "items": {
            "type": "object", "required": ["part", "agent", "question"],
            "properties": {"part": {"type": "string"}, "agent": {"type": "string", "enum": list(AGENTS)}, "question": {"type": "string"}}}},
        "clarify": {"type": "string"}}}


def check_plan(plan: dict, question: str) -> str | None:
    """Why the plan cannot run, or None. It states what is wrong, never a guessed cause."""
    steps, decision = plan["steps"], plan["decision"]
    if decision != "answer":
        if steps:
            return f'decision "{decision}" must have no steps.'
        if decision == "clarify" and not plan["clarify"].strip():
            return '"clarify" is empty.'
        return None
    if not 1 <= len(steps) <= MAX_STEPS:
        return f'decision "answer" needs 1 to {MAX_STEPS} steps, not {len(steps)}.'
    agents = [step["agent"] for step in steps]
    if unknown := sorted(set(agents) - set(AGENTS)):
        return f"unknown agent: {unknown}."
    if len(set(agents)) < len(agents):
        return "an agent is used more than once."
    known = set(re.findall(r"\d+", question))
    parts = [tutor.plain(step["part"]) for step in steps]
    for i, part in enumerate(parts):
        if len(steps) > 1 and (not part or part not in tutor.plain(question)):
            return f'part "{steps[i]["part"]}" is not copied from the question.'
        if any(part in other or other in part for other in parts[:i]):
            return "two steps answer the same part of the question. Keep the one agent that fits it best."
    for step in steps:
        if not step["question"].strip():
            return f"the question for the {step['agent']} is empty."
        if invented := sorted(set(re.findall(r"\d+", step["question"])) - known):
            return f"the question for the {step['agent']} has numbers the person did not write: {invented}."
    return None


def stands_alone(part: str) -> bool:
    """Whether a copied part can be asked as it is. The model's rewording may add to the question,
    so it is used only when the part is very short or points back with a word such as "it"."""
    words = re.findall(r"[a-z]+", part.lower())
    return len(words) >= 3 and not {"it", "its", "they", "them", "their", "this", "that", "these", "those"} & set(words)


def is_follow_on(part: str) -> bool:
    """A part such as "and why" or "sort them" asks nothing of its own: it belongs to the other part."""
    return not set(re.findall(r"[a-z]+", part.lower())) - set("and also so please then why how sort them it".split())


def make_plan(question: str, chat_with) -> dict:
    """chat_with(system, user, schema) -> dict. Raises ValueError if no plan passes the check."""
    rejected = problem = ""
    for _ in range(MAX_TRIES):
        try:
            plan = chat_with(PLAN, f"Question: {question}{rejected}", SCHEMA)
            if len(plan["steps"]) > 1:
                plan["steps"] = [s for s in plan["steps"] if not is_follow_on(s["part"])] or plan["steps"][:1]
            if len(plan["steps"]) > 1 and len({step["agent"] for step in plan["steps"]}) == 1:
                plan["steps"] = plan["steps"][:1]  # one agent for everything gets the whole question
            problem = check_plan(plan, question)
        except CutOff as error:
            problem = str(error)
        if not problem:
            if len(plan["steps"]) == 1:  # keep the person's own words when nothing has to be split
                plan["steps"][0]["question"] = question
                return plan
            for step in plan["steps"]:
                if stands_alone(step["part"]):
                    step["question"] = step["part"]
            return plan
        rejected = f"\n\nYour last plan was rejected: {problem}"
    raise ValueError(f"No valid plan after {MAX_TRIES} tries. Last problem: {problem}")


def ask_librarian(question: str, chat_with) -> dict:
    if authors.ABOUT_AUTHORS.search(question):  # a passage search can miss papers and finds cited names too
        if names := authors.names_asked(question, chat_with):
            return authors.find_papers(names, authors.first_pages(config.INDEX_DIR))
    found = librarian.search(question)
    lines = ["Closest passages (the best matches, which may not answer the question):"] if found else []
    for i, r in enumerate(found, 1):
        lines += [f"{i}. {Path(r['path']).name}, {r['section']}", f"   {r['snippet']}", f"   why: {r['why']}"]
    return {"answered": bool(found), "lines": lines or ["Nothing found in the index."]}


def ask_tutor(question: str) -> dict:
    result = tutor.ask(question)
    lines = [] if result["answered"] else ["I don't know: no statement with a checked quote from the indexed files."]
    for i, s in enumerate(result["statements"], 1):
        lines += [f"{i}. {s['text']}", f"   source: {Path(s['path']).name}, {s['section']}",
                  f"   quote:  \"{s['quote']}\""]
    if result["removed"]:
        lines.append(f"({result['removed']} statement(s) removed: the quote was not found in the source.)")
    return {"answered": result["answered"], "lines": lines}


def ask_curator(question: str, chat_with) -> dict:
    table = lab_data.Table.load(config.ROOT / EXPORT_FOLDER / "volunteers.csv")
    result = lab_data.ask(question, table, chat_with)
    return {"answered": result["answered"], "lines": result["lines"] + [lab_data.CAVEAT]}


def local_model(model: str | None = None, temperature: float = 0, seed: int | None = None):
    """The model that plans and fills in table queries, with an answer limit."""
    return lambda system, user, schema: chat("orchestrator", system, user, schema, model=model, seed=seed,
                                             temperature=temperature, max_tokens=MAX_ANSWER_TOKENS)


def ask(question: str, chat_with=None, agents: dict | None = None, log=lambda text: None) -> dict:
    """status: answered, partly, not_answered, failed, clarify or out_of_scope."""
    chat_with = chat_with or local_model()
    agents = agents or {"librarian": lambda q: ask_librarian(q, chat_with), "tutor": ask_tutor,
                        "curator": lambda q: ask_curator(q, chat_with)}
    try:
        plan = make_plan(question, chat_with)
    except Exception as error:  # reported, never hidden: without a plan there is nothing to run
        return {"question": question, "status": "failed", "plan": None, "steps": [],
                "error": f"{type(error).__name__}: {error}"}
    result = {"question": question, "status": plan["decision"], "plan": plan, "steps": [], "error": None}
    if plan["decision"] != "answer":
        return result
    for step in plan["steps"]:
        log(f"asking the {step['agent']}: {step['question']}")
        try:
            reply = {**agents[step["agent"]](step["question"]), "error": None}
        except Exception as error:  # one broken agent must not hide what the others found
            reply = {"answered": False, "lines": [], "error": f"{type(error).__name__}: {error}"}
        result["steps"].append({**step, **reply})
    answered = sum(step["answered"] for step in result["steps"])
    failed = any(step["error"] for step in result["steps"])
    result["status"] = ("answered" if answered == len(result["steps"]) else "partly" if answered
                        else "failed" if failed else "not_answered")
    return result


def report(result: dict) -> str:
    """The text the person reads. Agents' lines are copied as they are."""
    if result["status"] == "clarify":
        return f"I need one detail first: {result['plan']['clarify']}"
    if result["status"] == "out_of_scope":
        return "I can't help with that. I can find and explain the lab's papers, and list which lab data exists."
    if not result["plan"]:
        return f"FAILED before any agent was asked. {result['error']}"
    out = []
    for step in result["steps"]:
        out.append(f"[{step['agent']}] {step['question']}")
        out += [f"  {line}" for line in step["lines"]]
        if step["error"]:
            out.append(f"  FAILED, so this part has no answer. {step['error']}")
        out.append("")
    if result["status"] == "partly":
        out.append("Only part of the question was answered; see above.")
    return "\n".join(out).rstrip()


def route_of(result: dict) -> str:
    """What was decided, in one word for scoring: "curator+tutor", "clarify", "out_of_scope" or "no plan"."""
    if not result["plan"]:
        return "no plan"
    if result["plan"]["decision"] != "answer":
        return result["plan"]["decision"]
    return "+".join(sorted(step["agent"] for step in result["plan"]["steps"]))
