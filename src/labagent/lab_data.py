"""Answers "what lab data exists" from the overview table, not from a model's free text.

The model only fills in a small query form: which counts, which visit, which group. Python
checks the form, runs it on volunteers.csv and prints how the question was read, so a wrong
reading can be seen. The table itself is made from names and headers by scripts/overview.py.
"""
import csv
import operator
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

from .volunteers import numbers_in, visits_in

VOLUNTEER, VISIT, GROUP = "volunteer", "visit (guess)", "group"
# counts that can be filtered on: the name the model sees, and the table columns added up for it
COUNTS = {
    "ultrasound images": ["US cine DICOM", "IQ files"],
    "MRI images": ["MRI DICOM files", "MRI cropped images"],
    **{name: [name] for name in (
        "US cine DICOM", "IQ files", "echo tracings", "echo observers", "touched-up tracings",
        "MRI DICOM files", "MRI series", "MRI cropped images", "MRI segmentations by people", "MRI observers",
        "MRI segmentations by a model", "files with a copy elsewhere", "labels saved in two versions")}}
TEXTS = ["Dixon parts", "MRI pixel spacing (mm)", "MRI slice spacing (mm)"]  # shown, not filtered
FOLDERS = "folders with the data"  # shown for ultrasound and MRI, worked out from files.csv
NOT_ADDED = {"echo observers", "MRI observers"}  # the same person may appear at two visits
OPERATORS = {"=": operator.eq, ">": operator.gt, "<": operator.lt, ">=": operator.ge, "<=": operator.le}
# if the question has the word, the query must use a field whose name has it too
KEY_WORDS = {"iq": "IQ", "tracing": "tracing", "traced": "tracing", "segmentation": "segmentation",
             "segmented": "segmentation", "dixon": "Dixon", "spacing": "spacing", "cropped": "cropped",
             "observer": "observers", "mri": "MRI", "folder": "folder"}
# "which data are best": what a visit should have, and how many. Python ranks by this, not the model
WANTED = {"echo tracings": 1, "echo observers": 2, "IQ files": 1, "MRI cropped images": 1,
          "MRI segmentations by people": 1, "MRI observers": 2}
BEST_WORDS = re.compile(r"\b(best|better|suitable|recommend\w*|good)\b", re.I)
TOP = 10
WHO_HAS = re.compile(r"\b(who|(?:which|how many) (?:volunteers|people|visits))\b.*\b(has|have|had)\b", re.I)
ANY = "any"
CAVEAT = "From the overview table (file names and headers); not checked by a person."

QUERY = """You turn a question about a lab's data into a query on a table. You do not answer it.
The table has one row per volunteer and visit, with counts of files.
- answerable: false if the table has no field for what is asked (e.g. age or a diagnosis).
- conditions: what must be true of a volunteer, e.g. "has X" is X > 0 and "has no X" is X = 0.
  Leave it empty when the question only asks for a value of named volunteers.
  "MRI images" and "ultrasound images" say whether a volunteer has that kind of scan at all.
- show: the fields the question asks about. "folders with the data" says where the scans are stored.
- volunteers: only volunteer numbers written in the question, otherwise empty.
- visit and group: "any" unless the question names one.
- "at least 5" is >= 5; "more than 5" is > 5. "made by people" or "made by a model" is part of a
  field's name, not a condition of its own.
- A question about what a field holds for a named volunteer is answerable, with no conditions.
- "IQ files" are the raw ultrasound signal, "cine DICOM" the ultrasound films.
- Tracings are drawn on ultrasound (echo); segmentations are drawn on MRI."""


@dataclass
class Table:
    rows: list[dict]
    places: dict = field(default_factory=dict)  # (volunteer, visit, modality) -> folder -> its files

    @classmethod
    def load(cls, path: Path, files: Path | None = None) -> "Table":
        """files: the list of all files, by default files.csv next to the table."""
        def read(csv_path):
            if not csv_path.exists():
                raise FileNotFoundError(f"No table {csv_path.name}. Run scripts/overview.py first.")
            with csv_path.open(encoding="utf-8-sig", newline="") as handle:
                return list(csv.DictReader(handle))
        return cls(read(path), find_places(read(files or path.with_name("files.csv"))))

    def values(self, column: str) -> list[str]:
        return sorted({row[column] for row in self.rows if row[column]})


def is_scan(row: dict) -> bool:
    """The files the overview counts as scans: ultrasound cine DICOM and IQ, and MRI images."""
    if row["modality"] == "US":
        return row["format"] == "Raw binary .iq" or (row["format"] == "DICOM" and row["kind"] == "image")
    return row["modality"] == "MRI" and row["kind"] == "image"


def scan_folder(path: str, volunteer: str) -> str:
    """The deepest folder named after the volunteer or a visit, else the folder of the file."""
    parts = PureWindowsPath(path).parts[:-1]
    named = [i for i, part in enumerate(parts, 1) if volunteer in numbers_in(part) or visits_in(part)]
    return "\\".join(parts[:named[-1]] if named else parts)


def find_places(files: list[dict]) -> dict:
    places = defaultdict(lambda: defaultdict(set))
    for row in files:
        if (volunteer := row["volunteer (guess)"]) and is_scan(row):
            key = (volunteer, row["visit (guess)"], row["modality"])
            places[key][scan_folder(row["path"], volunteer)].add((row["name"].lower(), row["size bytes"]))
    for folders in places.values():  # a folder inside another one of the list is part of it
        for inner in sorted(folders, key=len, reverse=True):
            outer = next((f for f in folders if inner.startswith(f + "\\")), None)
            if outer:
                folders[outer] |= folders.pop(inner)
    return places


def folder_lines(table: Table, volunteer: str, visit: str) -> list[str]:
    """One folder for ultrasound and one for MRI: the one with the most different files. Other
    folders are compared by file name and size; which one is the original is not in the data."""
    lines = []
    for modality, label in (("US", "ultrasound"), ("MRI", "MRI")):
        folders = table.places.get((volunteer, visit, modality), {})
        if not folders:
            lines.append(f"{label}: none for this visit")
            continue
        main, *others = sorted(folders, key=lambda f: (-len(folders[f]), len(f), f))
        lines.append(f"{label}: {main} ({len(folders[main])} files)")
        copies = [f for f in others if folders[f] <= folders[main]]
        if copies:
            same = sum(folders[f] == folders[main] for f in copies)
            lines.append(f"  copies: {len(copies)} other folder(s) hold only files that are also here"
                         + (f", {same} of them all of these files" if same else ""))
        for other in others:
            if extra := len(folders[other] - folders[main]):
                lines.append(f"  ALSO CHECK: {other} ({extra} file(s) that are not in the folder above)")
    return lines


def schema(table: Table) -> dict:
    """The form. Names are lists of allowed values, so the model cannot invent a field."""
    fields = [*COUNTS, *TEXTS, FOLDERS]
    return {"type": "object",
            "required": ["thought", "answerable", "volunteers", "visit", "group", "conditions", "show"],
            "properties": {
                "thought": {"type": "string"},
                "answerable": {"type": "boolean"},
                "volunteers": {"type": "array", "maxItems": 10, "items": {"type": "string"}},
                "visit": {"type": "string", "enum": [ANY, *table.values(VISIT)]},
                "group": {"type": "string", "enum": [ANY, *table.values(GROUP)]},
                "conditions": {"type": "array", "maxItems": 4, "items": {
                    "type": "object", "required": ["field", "operator", "value"],
                    "properties": {"field": {"type": "string", "enum": list(COUNTS)},
                                   "operator": {"type": "string", "enum": list(OPERATORS)},
                                   "value": {"type": "integer"}}}},
                "show": {"type": "array", "maxItems": 5, "items": {"type": "string", "enum": fields}}}}


def number(text: str) -> str:
    """The volunteer number as the table writes it: digits only, without leading zeros."""
    return re.sub(r"\D", "", text).lstrip("0")


def check_query(query: dict, question: str, table: Table) -> str | None:
    """Why this query cannot be right, or None. It states what is wrong, never a guessed cause."""
    words = set(re.findall(r"[a-z]+", re.sub(r"s\b", "", question.lower())))
    needed = {part for word, part in KEY_WORDS.items() if word in words}
    if not query["answerable"]:
        fields = [f for f in [*COUNTS, *TEXTS, FOLDERS] if any(part in f for part in needed - {"MRI"})]
        return f"the table does have these fields: {fields}." if fields else None
    if FOLDERS in query["show"]:
        needed.discard("MRI")  # the folders are shown for ultrasound and MRI
    fields_used = [c["field"] for c in query["conditions"]] + query["show"]
    if query["purpose"] == "list" and (missing := sorted(
            p for p in needed if not any(p in f for f in fields_used))):
        return f"the question is about {missing}, but no field in the query has that in its name."
    written = {number(n) for n in re.findall(r"\d+", question)}
    asked = {number(v) for v in query["volunteers"]}
    if extra := sorted(asked - written):
        return f"volunteers {extra} are not written in the question."
    # "300s" is a group, not a volunteer, so only numbers that stand alone count here
    alone = {number(n) for n in re.findall(r"(?<!\d)\d{3,4}(?![\ds])", question)}
    used = asked | {str(c["value"]) for c in query["conditions"]}
    if left_out := sorted((alone & set(table.values(VOLUNTEER))) - used):
        return f"the question names {left_out}, but the query does not use it."
    for part, column in (("visit", VISIT), ("group", GROUP)):
        value = query[part]
        named = [v for v in table.values(column) if re.search(rf"\b{re.escape(v)}\b", question)]
        if named and value not in named:
            return f"the question names the {part} {named}, but the query has {part} \"{value}\"."
        if value != ANY and value.lower() not in question.lower():
            return f'{part} "{value}" is not written in the question. Use "{ANY}".'
    if query["purpose"] == "list" and WHO_HAS.search(question) and not (query["conditions"] or asked):
        return "the question asks who has something, but the query has no conditions, so it matches everyone."
    if query["purpose"] == "list" and not (query["conditions"] or query["show"] or asked):
        return "the query has no conditions, no volunteers and nothing to show."
    return None


def count(rows: list[dict], name: str) -> int:
    """A count for one volunteer over the chosen visits."""
    per_visit = [sum(int(row[c] or 0) for c in COUNTS[name]) for row in rows]
    return max(per_visit) if name in NOT_ADDED else sum(per_visit)


def run_query(table: Table, query: dict) -> dict:
    """The matching volunteers, with the values behind each match."""
    asked = [number(v) for v in query["volunteers"]]
    unknown = [v for v in asked if v not in table.values(VOLUNTEER)]
    people, other_visits = {}, set()
    for row in table.rows:
        if (asked and row[VOLUNTEER] not in asked) or query["group"] not in (ANY, row[GROUP]):
            continue
        if query["visit"] not in (ANY, row[VISIT]):
            other_visits.add(row[VOLUNTEER])
            continue
        people.setdefault(row[VOLUNTEER], []).append(row)
    if query["purpose"] == "recommend":
        return {"unknown": unknown, "shown": query["show"], **recommend(table, people, query["show"])}
    conditions = query["conditions"]
    matched = [v for v, rows in people.items()
               if all(OPERATORS[c["operator"]](count(rows, c["field"]), c["value"]) for c in conditions)]
    matched.sort(key=int)

    shown = list(dict.fromkeys([c["field"] for c in conditions] + query["show"]))
    parts = [f"{c['field']} {c['operator']} {c['value']}" for c in conditions]
    parts += [f"{part} {query[part]}" for part in ("visit", "group") if query[part] != ANY]
    parts += [f"volunteer {', '.join(asked)}"] if asked else []
    lines = [f"Read as: {' and '.join(parts) or 'all volunteers'}",
             f"{len(matched)} of {len(people)} volunteers match" + (f": {', '.join(matched)}" if matched else ".")]
    if unknown:
        lines.append(f"Not in the table: {', '.join(unknown)}")
    if absent := sorted(other_visits - set(people), key=int):
        lines.append(f"Not counted, no row for visit {query['visit']}: {', '.join(absent)}")
    for name in shown:
        if matched and name in COUNTS and name not in NOT_ADDED:
            lines.append(f"Total {name}: {sum(count(people[v], name) for v in matched)}")
    if FOLDERS in shown:
        lines.append("Per visit, the folder with the most different files. Folders are compared by file name and "
                     "size only, and which copy is the original is not known.")
    for volunteer in matched if shown else []:
        for row in people[volunteer]:
            values = [f"{n} {count([row], n) if n in COUNTS else row[n] or '(none)'}" for n in shown if n != FOLDERS]
            lines.append(f"  {volunteer} {row[VISIT]}: {'; '.join(values)}".rstrip(": "))
            if FOLDERS in shown:
                lines += [f"    {line}" for line in folder_lines(table, volunteer, row[VISIT])]
    return {"volunteers": matched, "unknown": unknown, "shown": shown, "lines": lines}


def recommend(table: Table, people: dict, show: list[str]) -> dict:
    """Visits with both ultrasound and MRI, the most complete first, with the facts behind each."""
    def slices(row):  # the coarsest, if a visit has more than one
        return max((round(float(v), 1) for v in row["MRI slice spacing (mm)"].split(",") if v.strip()),
                   default=float("inf"))

    def met(row):
        return [name for name, least in WANTED.items() if count([row], name) >= least]

    paired = [row for rows in people.values() for row in rows
              if count([row], "ultrasound images") and count([row], "MRI images")]
    paired.sort(key=lambda r: (-len(met(r)), slices(r), -count([r], "echo tracings"), int(r[VOLUNTEER]), r[VISIT]))
    top = paired[:TOP]
    lines = ["Read as: the best visits for testing with both ultrasound and MRI",
             "Rule: both kinds of scan at the same visit; then the most of these: "
             + ", ".join(f"{name} >= {least}" for name, least in WANTED.items())
             + "; then the smallest MRI slice spacing; then the most echo tracings.",
             "Image quality was not looked at, so this ranks how complete and fine the data are.",
             f"{len(paired)} visits have both; the first {len(top)}:"]
    for place, row in enumerate(top, 1):
        missing = [name for name in WANTED if name not in met(row)]
        facts = [f"MRI slice spacing {row['MRI slice spacing (mm)'] or '(none)'} mm"]
        facts += [f"{name} {count([row], name)}" for name in WANTED]
        facts += [f"Dixon {row['Dixon parts'] or '(none)'}"]
        lines.append(f"  {place}. {row[VOLUNTEER]} {row[VISIT]}: {'; '.join(facts)}"
                     + (f"; BELOW THE WISH LIST: {', '.join(missing)}" if missing else ""))
        if FOLDERS in show:
            lines += [f"      {line}" for line in folder_lines(table, row[VOLUNTEER], row[VISIT])]
    dixon = [f"{r[VOLUNTEER]} {r[VISIT]}" for r in paired
             if len(met(r)) == len(WANTED) and {"fat", "water"} <= set(r["Dixon parts"].split(", "))]
    lines.append("If the test needs Dixon fat and water images, these meet the whole list, in the same order: "
                 + (", ".join(dixon) or "none"))
    return {"volunteers": list(dict.fromkeys(row[VOLUNTEER] for row in top)), "lines": lines}


def tidy(query: dict, question: str, table: Table) -> dict:
    """What the question itself settles is not left to the model."""
    groups = [v for v in query["volunteers"] if v in table.values(GROUP)]
    if groups and query["group"] in (ANY, groups[0]):  # "300s" written as if it were a volunteer
        query = {**query, "group": groups[0], "volunteers": [v for v in query["volunteers"] if v != groups[0]]}
    if BEST_WORDS.search(question):  # ranked by the rule in recommend(), so no fields are needed
        return {**query, "purpose": "recommend", "answerable": True}
    return {**query, "purpose": "list"}


def ask(question: str, table: Table, chat, tries: int = 2) -> dict:
    """chat(system, user, schema) -> dict. A rejected query is sent back once with the reason."""
    rejected = ""
    for _ in range(tries):
        query = tidy(chat(QUERY, f"Question: {question}{rejected}", schema(table)), question, table)
        problem = check_query(query, question, table)
        if not problem:
            break
        rejected = f"\n\nYour last query was rejected: {problem}"
    else:
        raise ValueError(f"No valid table query after {tries} tries. Last problem: {problem}")
    if not query["answerable"]:
        return {"answered": False, "query": query, "volunteers": None, "unknown": [], "shown": [],
                "lines": ["The model found no field in the overview table for this question."]}
    return {"answered": True, "query": query, **run_query(table, query)}
