# AI Native Lab

Local agents for lab work:

1. The **librarian** reads lab files, builds a searchable index, and answers with the path,
   section, snippet and reason for each match.
2. The **tutor** explains a topic using only what the librarian found, with a source and a
   quote for every statement. If the files hold no answer, it says so.
3. The **curator** (in progress) maps the lab's scans. Its first step finds out which file
   formats there are and which readers are missing.

4. The **orchestrator** takes any question and decides which of the three should answer it,
   or several of them, or none.

## Run it

```powershell
pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull qwen3:8b
python scripts/index.py sample_data
python scripts/search.py "how is ejection fraction computed"
python scripts/ask.py "how is ejection fraction calculated"
python tests/test_librarian.py
```

Or let the orchestrator choose the agent:

```powershell
python scripts/orchestrator.py "What is ejection fraction?"
```

Ollama must be running: it lets the search match by meaning. Without Ollama, add
`--backend keyword` to `index.py` to match words instead.

### Survey the lab data

Copy `.env.example` to `.env` and set `LAB_DATA` to a folder outside this project. Then:

```powershell
python scripts/survey.py
```

It only reads the data: at most 4 KB of each file, and then the headers of DICOM and NRRD
files, never the images. Run it again at any time, also while files are still
being copied: unchanged files are skipped. The printed summary has no file or folder names.

## How it works

1. `readers.py` opens each file read-only and splits it into sections.
2. `chunking.py` cuts sections into pieces of about 500 tokens with 50 overlapping.
3. `embedder.py` asks Ollama to turn each piece into a vector.
4. `librarian.py` writes `index/`, combines search by meaning with search by words, and
   returns the 5 best matches. Every search is logged in `index/searches.jsonl`.
5. `tutor.py` gives those 5 passages to `qwen3:8b`. Python then checks that each quote really
   is in the cited passage, and removes statements that fail. This proves the quote is real,
   not that the statement explains it correctly, so read the quote too.

6. `survey.py` recognises each file by its first bytes, not only by its extension.
7. `catalog.py` defines `lab.db`, the SQLite database all agents share: projects, subjects,
   sessions, files, links between files, code commits and runs. Papers and lab data use the
   same layout in two separate databases, so names of lab files stay outside this project.
8. `curator.py` reads DICOM and NRRD headers. Patient IDs and study IDs are stored only as
   codes made with a secret kept next to the catalog. It groups files into subjects and
   sessions, and guesses which image each label belongs to. Guesses stay unconfirmed until a
   person checks them.
   `scripts/diagnose.py` counts which keys (cleaned IDs, names, folder names, dates) could
   pair US and MRI subjects, and why labels find no image. It saves nothing.
   `volunteers.py` pairs US and MRI by the volunteer number in folder and file names: the
   3 or 4 digits after `MF`, without leading zeros, so `MF0398` and `MF 0398` are the same
   person. The modality comes from the header, not the name. Dates, series numbers and
   sizes are not taken for a volunteer. Pairings are unconfirmed guesses, redone each run.
   The visit (PRE, POST, POST2) comes from Pre-/Post-Training folders or the name, so US and
   MRI pair by volunteer and visit. Layered echo tracings and enhanced (multi-frame) MRI
   files are recognised, and headers are read again when these rules change.
   `scripts/overview.py` does everything in one command: it updates the survey, compares
   the volunteer groups from the DICOM headers, lists documents that may explain the data,
   and writes a metadata export to `private/lab_metadata/` (ignored by git; the script
   refuses to run if it is not). The export has names, sizes, dates and header fields, but
   no pixel, voxel or IQ values, person names, birth dates or raw patient IDs.
   `curator_agent.py` is the same job done by an agent instead of fixed rules: a local model
   explores the metadata export with read-only tools (sample names, count by a regex, test a
   pairing rule, header fields, ask the person), and Python only accepts its answer when most
   volunteers it finds have both US and MRI. `scripts/curator_agent.py` runs it;
   `scripts/evaluate_curator.py` scores it against a git-ignored answer key.
   `orchestrator.py` asks a local model for a plan: up to 3 steps, each with an agent and the
   part of the question it answers, or a question back, or "out of scope". Python checks the
   plan (the parts must be copied from the question, numbers may not be invented) and sends a
   bad one back once. It then runs the steps and joins the answers without rewriting them, so
   sources and errors arrive unchanged. If one agent fails, that is said and the others still
   answer. Every step sees only its own question, not the answers of earlier steps.
   `lab_data.py` answers questions about lab data: the model fills in a small query form, Python
   checks it and runs it on the overview table, and the answer starts with how it was read.
   It can name the folder of each visit's scans (with copies, compared by name and size) and
   rank which visits are best for a test, by a fixed rule that is printed with the answer.
   `authors.py` lists the papers of an author from the first page of each indexed PDF, so
   people who are only cited are not counted.
9. `config/models.yaml` sets the model of each agent. Only local Ollama models are connected.

## Evaluation

`python scripts/evaluate.py sample_data` asks the questions in `eval/questions.json` and
checks whether the right file is among the first 3 results. The sample is tiny, so the real
test was run on 14 lab papers with 20 questions, which stay private:

| Setup | hit@1 | hit@3 |
|---|---|---|
| Meaning only | 16/20 | 18/20 |
| Meaning and words (current) | 19/20 | 19/20 |
| Meaning and words, reference lists removed | 17/20 | 19/20 |

The set is small, so a difference of one question means little.

`python scripts/evaluate_tutor.py sample_data` checks the tutor, including questions the files
cannot answer. It passes 11 of 11 on the sample and 10 of 10 on the private papers.

`python scripts/evaluate_orchestrator.py --runs 3 --model qwen3:8b qwen3:30b-a3b` scores the
orchestrator and compares models. It asks 34 questions with a known route (clear, vague,
multi-step, out of scope, and with an agent that fails on purpose) and 14 questions on an
invented data table. The prompts were improved on these same questions, so new questions are
the fairer test.

## Privacy

Real files go in `data/`, and the index in `index/`. Git ignores both. Tables are indexed
by column names only. Hiding of identifiers is a basic safety net, not de-identification.

## Limits

Images are listed, not understood. Scanned PDFs have no text to read without OCR.

## What I learned

