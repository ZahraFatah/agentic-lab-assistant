"""The curator as an agent: a local model explores the metadata export and finds how files
belong together, instead of following rules a person wrote in advance.

The loop is plain Python:
  1. the model sees the goal, the glossary, what it has learned so far and the last results
  2. it answers with one action: a tool name and its arguments
  3. Python runs that tool on the export (read-only) and adds the result to the history
  4. this repeats until the model calls "finish" and the check in code accepts it, or the
     step limit is reached

The tools read only private/lab_metadata/ (names, counts, header fields): never images.
"""
import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePath

from .llm import CutOff

MAX_STEPS = 25
# longest answer allowed, in tokens: good steps in the logs used about 100-250 tokens (95% under
# ~250, a few up to ~700), so this leaves room for long thinking but stops endless repetition
MAX_ANSWER_TOKENS = 1500
MIN_PAIRED = 0.7  # the finish check: most people found must have both US and MRI
MIN_VISIT_SHARE = 0.5  # a visit rule must label at least half of the files with a header modality
MAX_VISIT_VALUES = 10  # more distinct values than this are not visit labels
MAX_REPEATS = 2  # after this many repeated actions, the agent is shown what it has not tried yet
MAX_QUESTIONS = 2  # the person's time is precious: explore the data first
SHOW = 30  # most lines a tool returns, so the history fits the model's context

GLOSSARY = """\
- US: ultrasound (echo) of the heart. MRI: magnetic resonance images of the heart.
- The lab scans volunteers with both US and MRI. Each file belongs to one volunteer.
- A volunteer may be scanned at more than one visit, e.g. before and after an intervention.
- IQ (.iq): raw ultrasound signal. DICOM: medical image files with a header.
- ED / ES: end diastole / end systole, the two heart phases that people trace.
- Tracing or segmentation: a person's labels drawn on an image (a .nrrd file).
- Subject codes in the export are pseudonyms made from patient IDs; different scanners
  may give the same person different IDs.
"""

GOAL = """\
Work out how the lab data is organised, using only the metadata export.
Find: (1) a regular expression whose first group extracts the volunteer from a file path,
so that US and MRI files of the same person get the same value; (2) a regular expression
whose first group extracts the visit label itself (not the volunteer) from a file path, if the
same volunteer was scanned more than once; give "none" if you tested and found no visits; (3) groups of volunteers that were scanned differently
(scanner settings such as slice spacing); (4) gaps: volunteers or visits missing a modality;
(5) folders that are copies of each other.
Test the volunteer rule with test_rule and the visit rule with test_visit before you finish. Ask the human only when the data cannot tell you.
"""

TOOLS = {
    "overview": "Counts of files by top folder and format. No arguments.",
    "sample_names": "Up to 30 file paths containing a text. Args: {\"contains\": str, \"n\": int}",
    "count_by": "Apply a regex (the first group that matches is the value) to every path; count the distinct values. Args: {\"regex\": str}",
    "test_rule": "Use a volunteer regex: how many volunteers have US, MRI or both. Args: {\"regex\": str}",
    "test_visit": "Use a visit regex (first group = the visit): share of files it labels, the values it "
                  "finds, and how many visits each volunteer gets. Args: {\"regex\": str}",
    "header_fields": "Header fields of files whose path contains a text, as counts of values. "
                     "Args: {\"contains\": str, \"fields\": [str]}",
    "list_documents": "Names of documents (text, PDF, Excel) that may explain the data. No arguments.",
    "ask_human": "Ask the person a short question. Args: {\"question\": str}",
    "note": "Remember a finding for later steps. Args: {\"text\": str}",
    "finish": "End with your findings. Args: {\"volunteer_regex\": str, \"visit_regex\": str, "
              "\"groups\": str, \"gaps\": str, \"copies\": str}",
}

SCHEMA = {"type": "object", "required": ["thought", "action", "args"],
          "properties": {"thought": {"type": "string"},
                         "action": {"type": "string", "enum": list(TOOLS)},
                         "args": {"type": "object"}}}


@dataclass
class Export:
    """The rows of files.csv, read once."""
    rows: list[dict]
    documents: list[dict] = field(default_factory=list)

    @classmethod
    def load(cls, folder: Path) -> "Export":
        def read(name):
            path = folder / name
            if not path.exists():
                return []
            with path.open(encoding="utf-8-sig") as handle:
                return list(csv.DictReader(handle))
        return cls(read("files.csv"), read("documents.csv"))


def path_of(row: dict) -> str:
    return row["path"].replace("\\", "/")


def compile_regex(text: str):
    try:
        pattern = re.compile(text, re.IGNORECASE)
    except re.error as error:
        raise ValueError(f"not a valid regex: {error}") from None
    if pattern.groups < 1:
        raise ValueError("the regex needs one group in brackets, e.g. (\\d+)")
    return pattern


def first_group(match) -> str | None:
    """The first group that matched, so (A)|(B) works for paths written two ways."""
    return next((g for g in match.groups() if g), None) if match else None


def lines(counter: Counter, total_label: str) -> str:
    out = [f"{total_label}: {len(counter)}"]
    out += [f"  {value!s:40} {n}" for value, n in counter.most_common(SHOW)]
    if len(counter) > SHOW:
        out.append(f"  ... {len(counter) - SHOW} more")
    return "\n".join(out)


# columns that hold the answers worked out earlier: the agent must find these itself
HIDDEN = {"volunteer (guess)", "visit (guess)", "volunteer evidence", "phase (ED/ES)"}


def modality(row: dict) -> str | None:
    """The modality a DICOM header states, never one guessed from folder names."""
    found = row.get("modality") or ""
    return found if row.get("format") == "DICOM" and found in ("US", "MRI") else None


class Tools:
    def __init__(self, export: Export, ask=input):
        self.export, self.ask, self.notes, self.passed = export, ask, [], []
        # what has been checked so far, shown to the model at every step
        self.state = {"volunteer rule": "not tested yet", "visit rule": "not tested yet",
                      "last finish": "not tried yet"}

    def overview(self) -> str:
        counts = Counter((path_of(r).split("/")[0], r.get("format") or "?") for r in self.export.rows)
        return lines(Counter({f"{top} | {fmt}": n for (top, fmt), n in counts.items()}), "top folder | format pairs")

    def sample_names(self, contains: str = "", n: int = 20) -> str:
        found = [path_of(r) for r in self.export.rows if contains.lower() in path_of(r).lower()]
        step = max(1, len(found) // max(1, min(int(n), SHOW)))
        return f"{len(found)} paths contain it; a spread of them:\n" + "\n".join(found[::step][:SHOW])

    def count_by(self, regex: str) -> str:
        pattern = compile_regex(regex)
        values = Counter()
        for row in self.export.rows:
            match = pattern.search(path_of(row))
            values[first_group(match) or "(no match)"] += 1
        return lines(values, "distinct values")

    def volunteers(self, regex: str) -> dict[str, set[str]]:
        pattern = compile_regex(regex)
        found = defaultdict(set)
        for row in self.export.rows:
            match = pattern.search(path_of(row))
            value = first_group(match)
            if value and modality(row):
                found[value.lstrip("0") or "0"].add(modality(row))
        return found

    def test_rule(self, regex: str) -> str:
        found = self.volunteers(regex)
        both = sum(m == {"US", "MRI"} for m in found.values())
        problem = self.check_volunteer(regex)
        if problem is None and regex not in self.passed:
            self.passed.append(regex)
        self.state["volunteer rule"] = (f"{regex} PASSES the check" if problem is None else
                                        f"{regex} FAILS: {problem.splitlines()[0].replace('Not accepted: ', '')}")
        us = sum(m == {"US"} for m in found.values())
        out = [f"volunteers found: {len(found)}; with both US and MRI: {both}; US only: {us}; "
               f"MRI only: {len(found) - both - us}. (Files with a header modality only.)"]
        out += self.captured(regex)
        return "\n".join(out)

    def captured(self, regex: str) -> list[str]:
        """Per modality: the values the regex captured, each with one example path where [brackets]
        mark what was captured, so a wrong match (e.g. in a parent folder) is visible."""
        pattern = compile_regex(regex)
        out = []
        for kind in ("US", "MRI"):
            values, example, folders = Counter(), {}, defaultdict(set)
            for row in self.export.rows:
                if modality(row) != kind:
                    continue
                path = path_of(row)
                match = pattern.search(path)
                value = first_group(match)
                if not value:
                    values["(no match)"] += 1
                    continue
                values[value] += 1
                folders[value].add(path.rsplit("/", 1)[0])
                if value not in example:
                    group = next(i for i in range(1, pattern.groups + 1) if match.group(i))
                    a, b = match.span(group)
                    example[value] = path[:a] + "[" + path[a:b] + "]" + path[b:]
            out.append(f"{kind} files: {len(values)} distinct values captured")
            for value, n in values.most_common(8):
                where = f" in {len(folders[value])} folders" if value in folders else ""
                out.append(f"  {value!s:14} {n} files{where}; e.g. {example.get(value, '-')[:160]}")
            big = [v for v in folders if len(folders[v]) > 50]
            if big:
                out.append(f"  Note: {', '.join(big[:3])} cover many different folders; check in the example "
                           "whether the brackets sit on the person or on a folder that holds many people.")
        return out

    def visits(self, regex: str) -> tuple[Counter, dict[str, set[str]], int]:
        """(visit values, visits per volunteer, files with a header modality) for a visit regex."""
        pattern = compile_regex(regex)
        volunteer = compile_regex(self.passed[-1]) if self.passed else None
        values, per_volunteer, total = Counter(), defaultdict(set), 0
        for row in self.export.rows:
            if not modality(row):
                continue
            total += 1
            path = path_of(row)
            value = first_group(pattern.search(path))
            if value:
                value = value.upper()
                values[value] += 1
                who = first_group(volunteer.search(path)) if volunteer else None
                if who:
                    per_volunteer[who.lstrip("0") or "0"].add(value)
        return values, per_volunteer, total

    def visit_problem(self, regex: str) -> str | None:
        if regex.strip().lower() == "none":
            return None
        values, _, total = self.visits(regex)
        labelled = sum(values.values())
        if not labelled:
            return "the visit regex labels no file with a header modality"
        if labelled / max(1, total) < MIN_VISIT_SHARE:
            return f"the visit regex labels only {labelled / total:.0%} of the files with a header modality"
        if len(values) < 2:
            return "the visit regex finds only one value, so it cannot tell visits apart"
        if len(values) > MAX_VISIT_VALUES:
            return (f"the visit regex finds {len(values)} different values; a visit label repeats across "
                    "many people, so there should be only a few")
        if sum(bool(re.search(r"\d{3}", v)) for v in values) > len(values) / 2:
            return "most values the visit regex finds contain long numbers, which look like IDs, not visit labels"
        numbers = set(self.volunteers(self.passed[-1])) if self.passed else set()
        if numbers and sum(v.lstrip("0") in numbers for v in values) > len(values) / 2:
            return "the values the visit regex finds look like volunteer numbers: its first group must be the visit"
        return None

    def test_visit(self, regex: str) -> str:
        values, per_volunteer, total = self.visits(regex)
        labelled = sum(values.values())
        counts = Counter(len(v) for v in per_volunteer.values())
        out = [f"files labelled: {labelled} of {total} with a header modality ({labelled / max(1, total):.0%})",
               lines(values, "distinct visit values"),
               "visits per volunteer: " + (", ".join(f"{n} visit(s): {c} volunteers" for n, c in sorted(counts.items()))
                                           or "unknown (no volunteer rule has passed yet)")]
        problem = self.visit_problem(regex)
        out.append(f"Problem: {problem}." if problem else "This visit rule would pass the finish check.")
        self.state["visit rule"] = f"{regex} PASSES the check" if problem is None else f"{regex} FAILS: {problem}"
        return "\n".join(out)

    def header_fields(self, contains: str = "", fields=()) -> str:
        rows = [r for r in self.export.rows if contains.lower() in path_of(r).lower()]
        fields = [f for f in fields if rows and f in rows[0] and f not in HIDDEN] or ["format", "modality", "slice thickness",
                                                                 "pixel spacing", "sizes"]
        out = [f"{len(rows)} files contain it"]
        for name in fields:
            counter = Counter(r.get(name) or "" for r in rows)
            out.append(f"{name}: " + ", ".join(f"{v or '-'} x{n}" for v, n in counter.most_common(8)))
        return "\n".join(out)

    def list_documents(self) -> str:
        names = [d.get("path", "") for d in self.export.documents][:SHOW]
        return "\n".join(names) or "no documents listed"

    def ask_human(self, question: str = "") -> str:
        self.questions = getattr(self, "questions", 0) + 1
        if self.questions > MAX_QUESTIONS:
            return "No more questions allowed: find the answer in the data."
        if self.ask is None:
            return "No person is available in this run: find the answer in the data."
        return "the person answered: " + (self.ask(f"The curator asks: {question}") or "(no answer)")

    def note(self, text: str = "") -> str:
        self.notes.append(text)
        return "noted"

    def check_finish(self, args: dict) -> str | None:
        """The success check is code, not the model's opinion. None means accepted."""
        problem = self.check_volunteer(args.get("volunteer_regex", ""))
        if problem:
            return problem
        if args["volunteer_regex"] not in self.passed:
            self.passed.append(args["volunteer_regex"])
        visit = str(args.get("visit_regex") or "").strip()
        if not visit:
            return 'Not accepted: give a visit_regex, or "none" if you tested and found no visits.'
        try:
            problem = self.visit_problem(visit)
        except ValueError as error:
            problem = str(error)
        if problem:
            return f"Not accepted: {problem}. Check it with test_visit."
        return None

    def check_volunteer(self, regex: str) -> str | None:
        try:
            found = self.volunteers(regex)
        except ValueError as error:
            return f"Not accepted: {error}"
        if not found:
            return "Not accepted: the volunteer regex matches no file with a modality."
        both = sum(m == {"US", "MRI"} for m in found.values()) / len(found)
        if both < MIN_PAIRED:
            return (f"Not accepted: only {both:.0%} of the volunteers this regex finds have both US and MRI "
                    f"(at least {MIN_PAIRED:.0%} needed). What it captured:\n" + "\n".join(self.captured(regex)))
        return None


def prompt(history: list[str], notes: list[str], steps_left: int, state: dict | None = None) -> str:
    tools = "\n".join(f"- {name}: {text}" for name, text in TOOLS.items())
    recent = "\n\n".join(history[-8:]) or "(nothing yet)"
    remembered = "\n".join(f"- {n}" for n in notes) or "(nothing yet)"
    checked = "\n".join(f"- {k}: {v}" for k, v in (state or {}).items()) or "(nothing yet)"
    return (f"GOAL\n{GOAL}\nGLOSSARY\n{GLOSSARY}\nTOOLS\n{tools}\n\n"
            f"CURRENT STATE (checked by code, not by you)\n{checked}\n\nWHAT YOU NOTED\n{remembered}\n\n"
            f"LAST STEPS\n{recent}\n\nSteps left: {steps_left}. Answer with one action as JSON."
            + (" Call finish now with your best findings." if steps_left <= 3 else ""))


SYSTEM = ("You are a careful data curator. You explore file metadata step by step with tools, "
          "form a hypothesis, test it, and change it when the numbers disagree. Be brief.")


def run(export: Export, think, ask=input, log=print, max_steps: int = MAX_STEPS) -> dict:
    """think(system, user) returns {"thought", "action", "args"}. Returns the accepted findings, or the last state."""
    tools = Tools(export, ask)
    # start from a first look at the data, so the model does not begin blind
    history = [f"step 0: overview\nresult: {tools.overview()}",
               f"step 0: sample_names {{}}\nresult: {tools.sample_names('', SHOW)}"]
    tried = {}  # the same action with the same arguments gives the same result: say so instead
    repeats = 0
    last_finish = {}  # if no finish is accepted, its last attempt is still scored
    for step in range(1, max_steps + 1):
        try:
            decision = think(SYSTEM, prompt(history, tools.notes, max_steps - step + 1, tools.state))
        except CutOff:
            result = ("Your last answer was cut off because it was too long (perhaps repeating itself). "
                      "Keep the thought to two or three sentences and answer with one action.")
            log(f"[{step}] (answer cut off)\n    " + result)
            history.append(f"step {step}: (no action)\nresult: {result}")
            continue
        action, args = decision.get("action"), decision.get("args") or {}
        log(f"[{step}] {decision.get('thought', '')}\n    -> {action} {json.dumps(args)}")
        if action == "finish" and ("finish", json.dumps(args, sort_keys=True)) in tried:
            repeats += 1
            result = ("Refused: finish with exactly these arguments was already rejected. "
                      "Change the rule the rejection names, and test it first.")
        elif action == "finish":
            problem = tools.check_finish(args)
            last_finish = args
            tools.state["last finish"] = "accepted" if problem is None else \
                "rejected: " + problem.splitlines()[0].replace("Not accepted: ", "")
            if problem is None:
                return {"accepted": True, "steps": step, "findings": args, "notes": tools.notes}
            result = problem
        elif action in TOOLS and (action, json.dumps(args, sort_keys=True)) in tried and action != "note":
            earlier, old = tried[(action, json.dumps(args, sort_keys=True))]
            repeats += 1
            result = (f"Refused: you already ran exactly this at step {earlier}, and the result was: "
                      f"{old[:300]} ... Running it again cannot give anything new.")
        elif action in TOOLS:
            try:
                result = getattr(tools, action)(**args)
            except Exception as error:  # a bad argument must not end the run
                result = f"Error: {error}. Check the arguments."
        else:
            result = f"Unknown action {action!r}."
        if action in TOOLS:
            tried.setdefault((action, json.dumps(args, sort_keys=True)), (step, result))
        if result.startswith("Refused") and repeats >= MAX_REPEATS:
            used = {a for a, _ in tried}
            unused = [f"{name}: {TOOLS[name]}" for name in TOOLS if name not in used | {"note", "finish"}]
            result += (f" You have repeated yourself {repeats} times. Change an argument, or use a tool you "
                       "have not used yet:\n" + ("\n".join(unused) or "(all tools used; change the arguments)"))
        log("    " + result.replace("\n", "\n    ")[:1500])
        history.append(f"step {step}: {action} {json.dumps(args)}\nresult: {result}")
    best = dict(last_finish) or ({"volunteer_regex": tools.passed[-1]} if tools.passed else {})
    return {"accepted": False, "steps": max_steps, "findings": best, "notes": tools.notes}
