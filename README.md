# AI Native Lab

Local agents for lab work. Part 1 is the **librarian**: it reads lab files, builds a
searchable index, and answers with the path, section, snippet and reason for each match.

## Run it

```powershell
pip install -r requirements.txt
ollama pull nomic-embed-text
python scripts/index.py sample_data
python scripts/search.py "how is ejection fraction computed"
python tests/test_librarian.py
```

Ollama must be running: it lets the search match by meaning. Without Ollama, add
`--backend keyword` to `index.py` to match words instead.

## How it works

1. `readers.py` opens each file read-only and splits it into sections.
2. `chunking.py` cuts sections into pieces of about 500 tokens with 50 overlapping.
3. `embedder.py` asks Ollama to turn each piece into a vector.
4. `librarian.py` writes `index/`, combines search by meaning with search by words, and
   returns the 5 best matches. Every search is logged in `index/searches.jsonl`.

## Evaluation

`python scripts/evaluate.py sample_data` asks the questions in `eval/questions.json` and
checks whether the right file is among the first 3 results. The sample is tiny, so the real
test was run on 14 lab papers with 24 questions, which stay private:

| Setup | hit@1 | hit@3 |
|---|---|---|
| Meaning only | 16/20 | 18/20 |
| Meaning and words (current) | 19/20 | 19/20 |
| Meaning and words, reference lists removed | 17/20 | 19/20 |

These are the 20 English questions. In Persian only 1 of 4 is found, so questions are
translated to English first. The set is small, so a difference of one question means little.

## Privacy

Real files go in `data/`, and the index in `index/`. Git ignores both. Tables are indexed
by column names only. Hiding of identifiers is a basic safety net, not de-identification.

## Limits

Images are listed, not understood. Scanned PDFs have no text to read without OCR.

## What I learned

