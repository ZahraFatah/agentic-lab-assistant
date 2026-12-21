import json
import sys
import tempfile
import threading
import unittest
from unittest import mock
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from labagent import config, librarian, tutor
from labagent.catalog import File, FileLink, open_catalog
from labagent.chunking import chunk_text
from labagent.llm import chat
from labagent.ollama import ModelError
from labagent.readers import drop_reference_list

SAMPLE = ROOT / "sample_data"


class FakeOllama(BaseHTTPRequestHandler):
    """Same request/response shape as Ollama's /api/embed; vectors are toy word counts."""
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        vectors = [[t.lower().count(w) + 0.01 for w in ("dice", "ejection", "views")] for t in body["input"]]
        data = json.dumps({"embeddings": vectors}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class LibrarianTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.index = Path(temp.name) / "index"
        self.addCleanup(setattr, config, "OLLAMA_URL", config.OLLAMA_URL)

    def test_chunks_overlap(self):
        text = " ".join(f"w{i}" for i in range(1000))
        chunks = [c.split() for c in chunk_text(text, 500, 50)]
        self.assertEqual([len(c) for c in chunks], [500, 500, 100])
        self.assertEqual(chunks[0][-50:], chunks[1][:50])

    def test_keyword_search_originals_and_privacy(self):
        before = {p: p.read_bytes() for p in SAMPLE.iterdir()}
        librarian.build_index(SAMPLE, "keyword", self.index)
        self.assertEqual(before, {p: p.read_bytes() for p in SAMPLE.iterdir()})
        top = librarian.search("dice overlap", index_dir=self.index)[0]
        self.assertEqual(top["section"], "dice_score")
        stored = (self.index / "vectors" / "chunks.jsonl").read_text(encoding="utf-8")
        for secret in ("Test Person", "0012345678", "FAKE-001"):
            self.assertNotIn(secret, stored)

    def test_duplicate_is_indexed_once(self):
        source = self.index.parent / "source"
        source.mkdir()
        for name in ("a.txt", "b.txt"):
            (source / name).write_text("same words", encoding="utf-8")
        catalog = librarian.build_index(source, "keyword", self.index)
        self.assertEqual([row["chunks"] for row in catalog], [1, 0])
        self.assertEqual(catalog[1]["status"], "duplicate of a.txt")

    def test_reference_list_is_dropped(self):
        pages = [("page 1", "Intro"), ("page 2", "Results\nReferences\n1. Other paper"), ("page 3", "2. More")]
        self.assertEqual(drop_reference_list(pages), [("page 1", "Intro"), ("page 2", "Results\n")])

    def test_search_is_logged(self):
        librarian.build_index(SAMPLE, "keyword", self.index)
        librarian.search("dice", index_dir=self.index)
        entry = json.loads((self.index / "searches.jsonl").read_text(encoding="utf-8"))
        self.assertEqual((entry["query"], entry["mode"]), ("dice", "keyword"))

    def test_catalog_links_copies_and_keeps_ids(self):
        source = self.index.parent / "source"
        source.mkdir()
        for name in ("a.txt", "b.txt"):
            (source / name).write_text("same words", encoding="utf-8")
        def state():
            with open_catalog(self.index) as db:
                return ({f.path: (f.id, f.missing) for f in db.query(File)},
                        [(link.child_id, link.parent_id, link.relation) for link in db.query(FileLink)])
        librarian.build_index(source, "keyword", self.index)
        files, links = state()
        self.assertEqual(links, [(files["b.txt"][0], files["a.txt"][0], "duplicate_of")])
        (source / "b.txt").unlink()
        librarian.build_index(source, "keyword", self.index)
        self.assertEqual(state(), ({"a.txt": files["a.txt"], "b.txt": (files["b.txt"][0], True)}, links))

    def test_cloud_model_is_refused(self):
        with mock.patch.dict(config.MODELS["agents"], tutor="cloud/some-model"):
            with self.assertRaises(ModelError):
                chat("tutor", "system", "lab text", {})

    def test_tutor_quote_check(self):
        passages = [{"text": "The random for-\nest was the most accurate."}]
        def grounded(source, quote):
            return tutor.is_grounded({"source": source, "quote": quote}, passages)
        self.assertTrue(grounded(1, "the random forest was the most accurate"))
        self.assertFalse(grounded(1, "the neural network was the most accurate"))
        self.assertFalse(grounded(2, "the random forest was the most accurate"))
        self.assertFalse(grounded(0, "the random forest was the most accurate"))
        self.assertFalse(grounded(1, "the most"))

    def test_ollama_path(self):
        server = HTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        config.OLLAMA_URL = f"http://127.0.0.1:{server.server_port}"
        librarian.build_index(SAMPLE, "ollama", self.index)
        top = librarian.search("ejection", index_dir=self.index)[0]
        self.assertEqual(top["section"], "Ejection fraction")

    def test_failure_keeps_old_index(self):
        librarian.build_index(SAMPLE, "keyword", self.index)
        old = (self.index / "vectors" / "chunks.jsonl").read_bytes()
        config.OLLAMA_URL = "http://127.0.0.1:1"
        with self.assertRaises(ModelError):
            librarian.build_index(SAMPLE, "ollama", self.index)
        self.assertEqual(old, (self.index / "vectors" / "chunks.jsonl").read_bytes())


if __name__ == "__main__":
    unittest.main()
