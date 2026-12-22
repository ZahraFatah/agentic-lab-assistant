"""Compare the curator agent's findings with an answer key that people wrote."""
import re

from .curator_agent import Export, first_group, path_of


def extract(regex: str, path: str) -> str | None:
    try:
        match = re.search(regex, path, re.IGNORECASE)
    except re.error:
        return None
    group = first_group(match)
    if group is None:
        return None
    value = re.sub(r"[^A-Z0-9]", "", group.upper()).replace("TRAINING", "")  # Post-Training2 -> POST2
    return value.lstrip("0") or "0" if value.isdigit() else value


def agreement(agent_regex: str, key_regex: str, export: Export) -> tuple[int, int, int]:
    """(paths the key labels, of those the agent labels the same, paths the agent labels but the key does not)."""
    labelled = same = extra = 0
    for row in export.rows:
        path = path_of(row)
        want, got = extract(key_regex, path), extract(agent_regex or "", path)
        if want is not None:
            labelled += 1
            same += got == want
        elif got is not None:
            extra += 1
    return labelled, same, extra


def score_values(findings: dict, key: dict, export: Export) -> dict:
    """Numbers for a summary table: share of agreeing paths per rule, key words found per finding."""
    values = {}
    for name in ("volunteer_regex", "visit_regex"):
        labelled, same, _ = agreement(findings.get(name, ""), key[name], export)
        values[name] = same / labelled if labelled else 0.0
    for name, words in key.get("keywords", {}).items():
        text = str(findings.get(name, "")).lower()
        values[name] = f"{sum(w.lower() in text for w in words)}/{len(words)}"
    return values


def score(findings: dict, key: dict, export: Export) -> list[str]:
    lines = []
    for name in ("volunteer_regex", "visit_regex"):
        labelled, same, extra = agreement(findings.get(name, ""), key[name], export)
        share = same / labelled if labelled else 0
        lines.append(f"{name:16} {share:6.1%} of {labelled} labelled paths agree; "
                     f"{extra} paths labelled that the key leaves out")
    for name, words in key.get("keywords", {}).items():
        text = str(findings.get(name, "")).lower()
        hits = [w for w in words if w.lower() in text]
        lines.append(f"{name:16} mentions {len(hits)} of {len(words)} key words")
    return lines
