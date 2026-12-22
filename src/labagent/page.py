"""A one-file web page that shows what lab data exists, built only from the metadata export.

The page works offline: styles, script and data are inside the file. It shows names, counts
and folders, never images. It is written next to the export, which git ignores.
"""
import csv
import html
import json
from collections import Counter, defaultdict
from pathlib import Path, PurePath

TERMS = [
    ("US", "Ultrasound (echo) of the heart."),
    ("IQ", "Raw ultrasound signal saved by the scanner (.iq), before it becomes a picture."),
    ("Cine DICOM", "The ultrasound or MRI movie in the standard medical image format."),
    ("ED / ES", "End diastole (heart most filled) and end systole (heart most squeezed): the two frames that get traced."),
    ("Echo tracing", "A person's outline of the heart on one ED or ES echo frame."),
    ("Segmentation", "A person's (or a model's) labelling of heart parts and fat on the cropped MRI."),
    ("Cropped MRI", "The ED or ES MRI volume cut around the heart; segmentations are drawn on it."),
    ("Slice spacing", "Distance between MRI slices; a smaller number means more, thinner steps through the heart."),
    ("Visit", "PRE = before training, POST = after, POST2 = a second time after."),
    ("Guess", "Worked out from names and headers; not checked by a person yet."),
]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def number(row: dict, column: str) -> int:
    try:
        return int(float(row.get(column) or 0))
    except ValueError:
        return 0


def subgroup(row: dict) -> str:
    given = row.get("subgroup (guess, by MRI slice spacing)")
    if given:
        return given
    spacing = [float(v) for v in (row.get("MRI slice spacing (mm)") or "").split(", ") if v]
    return f"{row['group']}, {round(min(spacing)):g} mm slices" if spacing else f"{row['group']}, no cropped MRI"


def missing(row: dict) -> list[str]:
    gaps = []
    if not number(row, "US cine DICOM") and not number(row, "IQ files"):
        gaps.append("no ultrasound")
    elif not number(row, "IQ files"):
        gaps.append("no IQ files")
    if not number(row, "MRI DICOM files") and not number(row, "MRI cropped images"):
        gaps.append("no MRI for this visit")
    elif not number(row, "MRI segmentations by people"):
        gaps.append("MRI not segmented")
    if (number(row, "US cine DICOM") or number(row, "IQ files")) and not number(row, "echo tracings"):
        gaps.append("echo not traced")
    return gaps


def folders(files: list[dict]) -> dict[tuple, list[str]]:
    """The folders that hold each volunteer's files for a visit, cut after the volunteer's folder."""
    found = defaultdict(Counter)
    for row in files:
        volunteer = row.get("volunteer (guess)")
        if not volunteer:
            continue
        parts = PurePath(row["path"].replace("\\", "/")).parts[:-1]
        keep = next((i for i, part in enumerate(parts) if volunteer in part.lstrip("MFmf0O")), len(parts) - 1)
        found[(volunteer, row.get("visit (guess)") or "")]["\\".join(parts[:keep + 2])] += 1
    return {key: [f"{folder}  ({n} files)" for folder, n in counter.most_common(8)] for key, counter in found.items()}


def build_page(export: Path) -> Path:
    volunteers = read_csv(export / "volunteers.csv")
    places = folders(read_csv(export / "files.csv"))
    # a volunteer belongs to one subgroup across all visits: take it from a visit with cropped MRI
    by_volunteer = {}
    for row in volunteers:
        if "no cropped MRI" not in subgroup(row):
            by_volunteer.setdefault(row["volunteer"], subgroup(row))
    cards = []
    for row in volunteers:
        key = (row["volunteer"], row.get("visit (guess)", ""))
        cards.append({"volunteer": row["volunteer"], "visit": key[1] or "-", "group": row["group"],
                      "subgroup": by_volunteer.get(row["volunteer"], subgroup(row)), "status": row.get("status (guess)", ""),
                      "missing": missing(row), "folders": places.get(key, []),
                      "fields": {k: v for k, v in row.items() if k not in ("volunteer", "visit (guess)", "group")}})
    visits = len(cards)
    pairs = sum("US + MRI" in c["status"] for c in cards)
    summary = [
        f"{len({c['volunteer'] for c in cards})} volunteers, {visits} volunteer visits.",
        f"{pairs} visits have both ultrasound and MRI; {sum('US only' in c['status'] for c in cards)} have ultrasound only.",
        f"{sum(number(r, 'echo tracings') > 0 for r in volunteers)} visits have echo tracings; "
        f"{sum(number(r, 'MRI segmentations by people') > 0 for r in volunteers)} have MRI segmented by people.",
        "Groups: " + ", ".join(f"{g} ({n})" for g, n in sorted(Counter(c["subgroup"] for c in cards).items())),
    ]
    groups_text = (export / "groups.txt").read_text(encoding="utf-8") if (export / "groups.txt").exists() else ""
    data = json.dumps({"cards": cards, "summary": summary, "terms": TERMS, "groups": groups_text})
    page = TEMPLATE.replace("__DATA__", data.replace("</", "<\\/"))
    out = export / "lab_data_overview.html"
    out.write_text(page, encoding="utf-8")
    return out


TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Lab data overview</title>
<style>
:root { --bg:#f6f7f9; --card:#fff; --ink:#1d2330; --muted:#5b6475; --line:#dde1e8; --ok:#1f7a4d; --warn:#a15c00; --bad:#b42318; --accent:#2f5fb3; }
@media (prefers-color-scheme: dark) { :root { --bg:#14171c; --card:#1d2128; --ink:#e7eaf0; --muted:#9aa3b2; --line:#303642; --ok:#5cc28d; --warn:#e3a34a; --bad:#f07a6e; --accent:#7fa6ee; } }
* { box-sizing: border-box; }
body { margin:0; font:15px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; background:var(--bg); color:var(--ink); }
header, main { max-width:1200px; margin:0 auto; padding:20px 24px; }
h1 { margin:0 0 6px; font-size:24px; } h2 { font-size:18px; margin:28px 0 10px; }
.note { color:var(--muted); font-size:13px; }
.summary { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:10px; margin-top:14px; }
.summary div, .terms div { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:10px 12px; }
.terms { display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:8px; font-size:13px; }
.terms b { color:var(--accent); }
.filters { display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin:18px 0 4px; }
select, input { font:inherit; padding:6px 8px; border:1px solid var(--line); border-radius:8px; background:var(--card); color:var(--ink); }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(250px,1fr)); gap:10px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:12px; cursor:pointer; }
.card:hover, .card:focus { border-color:var(--accent); outline:none; }
.card h3 { margin:0; font-size:17px; } .card .visit { color:var(--muted); font-weight:500; }
.chips { display:flex; flex-wrap:wrap; gap:4px; margin:8px 0 4px; }
.chip { font-size:12px; padding:2px 7px; border-radius:999px; border:1px solid var(--line); }
.chip.yes { color:var(--ok); border-color:currentColor; } .chip.no { color:var(--muted); text-decoration:line-through; }
.gap { color:var(--warn); font-size:12.5px; }
dialog { max-width:760px; width:92vw; border:1px solid var(--line); border-radius:12px; background:var(--card); color:var(--ink); }
dialog table { width:100%; border-collapse:collapse; font-size:13px; } dialog td { border-bottom:1px solid var(--line); padding:4px 6px; vertical-align:top; }
dialog td:first-child { color:var(--muted); width:45%; } pre { white-space:pre-wrap; font-size:12px; }
code { font-size:12px; word-break:break-all; } button { font:inherit; padding:6px 12px; border-radius:8px; border:1px solid var(--line); background:var(--bg); color:var(--ink); cursor:pointer; }
</style></head>
<body>
<header>
<h1>Lab data overview</h1>
<div class="note">Built from the metadata export only: names, counts and headers, no images. Everything is a guess until a person checks it.</div>
<div class="summary" id="summary"></div>
</header>
<main>
<h2>Words used on this page</h2>
<div class="terms" id="terms"></div>
<h2>Volunteers and visits</h2>
<div class="filters">
<label>Group <select id="fGroup"><option value="">All</option></select></label>
<label>Status <select id="fStatus"><option value="">All</option></select></label>
<label>Missing <select id="fGap"><option value="">Anything</option></select></label>
<label>Volunteer <input id="fText" size="8" placeholder="e.g. 3"></label>
<span class="note" id="count"></span>
</div>
<div id="sections"></div>
<h2>How the groups differ (from the headers)</h2>
<pre id="groups"></pre>
</main>
<dialog id="details"><div id="detailBody"></div><p><button onclick="details.close()">Close</button></p></dialog>
<script>
const DATA = __DATA__;
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
DATA.summary.forEach(t => $("summary").insertAdjacentHTML("beforeend", `<div>${esc(t)}</div>`));
DATA.terms.forEach(([k, v]) => $("terms").insertAdjacentHTML("beforeend", `<div><b>${esc(k)}</b> ${esc(v)}</div>`));
$("groups").textContent = DATA.groups;
const uniq = xs => [...new Set(xs)].sort();
uniq(DATA.cards.map(c => c.subgroup)).forEach(g => $("fGroup").add(new Option(g, g)));
uniq(DATA.cards.map(c => c.status)).forEach(s => $("fStatus").add(new Option(s, s)));
uniq(DATA.cards.flatMap(c => c.missing)).forEach(s => $("fGap").add(new Option(s, s)));
const n = (c, k) => Number(c.fields[k] || 0);
function chips(c) {
  const items = [["US", n(c,"US cine DICOM")], ["IQ", n(c,"IQ files")], ["MRI", n(c,"MRI DICOM files") + n(c,"MRI cropped images")],
                 ["echo traced", n(c,"echo tracings")], ["MRI segmented", n(c,"MRI segmentations by people")]];
  return items.map(([k, v]) => `<span class="chip ${v ? "yes" : "no"}">${k}${v ? " " + v : ""}</span>`).join("");
}
function render() {
  const g = $("fGroup").value, s = $("fStatus").value, m = $("fGap").value, t = $("fText").value.trim();
  const shown = DATA.cards.filter(c => (!g || c.subgroup === g) && (!s || c.status === s) &&
                                       (!m || c.missing.includes(m)) && (!t || c.volunteer.includes(t)));
  $("count").textContent = `${shown.length} of ${DATA.cards.length} shown`;
  const out = [];
  for (const group of uniq(shown.map(c => c.subgroup))) {
    out.push(`<h2>${esc(group)}</h2><div class="grid">`);
    for (const c of shown.filter(c => c.subgroup === group)) {
      const spacing = c.fields["MRI slice spacing (mm)"] ? `MRI slices ${esc(c.fields["MRI slice spacing (mm)"])} mm` : "";
      out.push(`<div class="card" tabindex="0" data-i="${DATA.cards.indexOf(c)}">
        <h3>${esc(c.volunteer)} <span class="visit">${esc(c.visit)}</span></h3>
        <div class="chips">${chips(c)}</div>
        <div class="note">${esc(c.status)}${spacing ? " · " + spacing : ""}</div>
        ${c.missing.length ? `<div class="gap">Missing: ${esc(c.missing.join(", "))}</div>` : ""}</div>`);
    }
    out.push("</div>");
  }
  $("sections").innerHTML = out.join("");
}
$("sections").addEventListener("click", e => { const card = e.target.closest(".card"); if (card) show(DATA.cards[card.dataset.i]); });
$("sections").addEventListener("keydown", e => { const card = e.target.closest(".card"); if (card && e.key === "Enter") show(DATA.cards[card.dataset.i]); });
function show(c) {
  const rows = Object.entries(c.fields).map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v || "-")}</td></tr>`).join("");
  const where = c.folders.map(f => `<li><code>${esc(f)}</code></li>`).join("") || "<li>none found</li>";
  $("detailBody").innerHTML = `<h2>Volunteer ${esc(c.volunteer)}, visit ${esc(c.visit)}</h2>
    <p>${esc(c.subgroup)} · ${esc(c.status)}</p>
    ${c.missing.length ? `<p class="gap">Missing: ${esc(c.missing.join(", "))}</p>` : ""}
    <h3>Where the files are (inside the lab data folder)</h3><ul>${where}</ul>
    <h3>All counts</h3><table>${rows}</table>`;
  $("details").showModal();
}
["fGroup", "fStatus", "fGap"].forEach(id => $(id).addEventListener("change", render));
$("fText").addEventListener("input", render);
render();
</script>
</body></html>
"""
