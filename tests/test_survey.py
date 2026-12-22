import gzip
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from labagent import config
from labagent.survey import check_folders, summary, survey

NIFTI = (348).to_bytes(4, "little") + bytes(340) + b"n+1\x00" + bytes(200)
NOISE = bytes(range(256)) * 8
FILES = {  # invented file -> (content, expected format)
    "US/zorblatt/scan.dcm": (bytes(128) + b"DICM" + NOISE, "DICOM"),
    "US/zorblatt/no_extension": (bytes(128) + b"DICM" + NOISE, "DICOM"),
    "US/rf.iq": (NOISE, "Raw binary .iq"),
    "US/clip.avi": (b"RIFF\x00\x00\x00\x00AVI " + NOISE, "Video"),
    "US/old.mat": (b"MATLAB 5.0 MAT-file, x" + NOISE, "MATLAB v4/v5"),
    "US/new.mat": (b"MATLAB 7.3 MAT-file, x" + NOISE, "MATLAB v7.3 (HDF5)"),
    "MRI/a.nii": (NIFTI, "NIfTI"),
    "MRI/a.nii.gz": (gzip.compress(NIFTI), "NIfTI"),
    "MRI/b.nrrd": (b"NRRD0004\ntype: short\n\n" + NOISE, "NRRD"),
    "MRI/b.nhdr": (b"NRRD0004\ntype: short\ndata file: b.raw\n", "NRRD header (separate data file)"),
    "MRI/b.raw": (NOISE, "Raw binary .raw"),
    "MRI/label.png": (b"\x89PNG\r\n\x1a\n" + NOISE, "PNG"),
    "MRI/wrong.png": (b"\xff\xd8\xff\xe0" + NOISE, "JPEG"),
    "MRI/copying.dcm": (bytes(5000), "Only zeros"),
    "notes.csv": (b"a,b\n1,2\n", "Table (CSV)"),
    "run.py": (b"print(1)\n", "Code"),
    "scan.quixly": (NOISE, "Unknown binary"),
}


class SurveyTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data, self.catalog = Path(temp.name) / "data", Path(temp.name) / "catalog"
        for name, (content, _) in FILES.items():
            path = self.data / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)

    def rows(self, columns):
        db = sqlite3.connect(self.catalog / "lab.db")
        result = db.execute(f"SELECT path, {columns} FROM files").fetchall()
        db.close()
        return {path.replace(os.sep, "/"): rest for path, *rest in result}

    def test_every_format_is_recognised(self):
        survey(self.data, self.catalog)
        found = {path: name for path, (name,) in self.rows("format").items()}
        self.assertEqual(found, {name: expected for name, (_, expected) in FILES.items()})

    def test_data_is_not_changed(self):
        def state():
            return {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                    for p in self.data.rglob("*")}
        before = state()
        survey(self.data, self.catalog)
        self.assertEqual(before, state())

    def test_second_run_only_checks_what_is_new(self):
        survey(self.data, self.catalog)
        (self.data / "MRI/copying.dcm").write_bytes(bytes(128) + b"DICM" + NOISE)  # copy finished
        (self.data / "run.py").unlink()
        run = survey(self.data, self.catalog)
        self.assertEqual((run["checked"], run["unchanged"]), (1, len(FILES) - 2))
        rows = self.rows("format, missing")
        self.assertEqual(rows["MRI/copying.dcm"], ["DICOM", 0])
        self.assertEqual(rows["run.py"][1], 1)

    def test_stopped_run_can_continue(self):
        with mock.patch("labagent.survey.inspect", side_effect=[("DICOM", "ok")] * 3 + [KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                survey(self.data, self.catalog)
        self.assertEqual(survey(self.data, self.catalog)["unchanged"], 3)

    def test_unreadable_file_is_retried(self):
        with mock.patch("builtins.open", side_effect=PermissionError("secret path")):
            survey(self.data, self.catalog)
        self.assertEqual({status for (status,) in self.rows("status").values()}, {"unreadable"})
        self.assertEqual(survey(self.data, self.catalog)["checked"], len(FILES))

    def test_online_only_file_is_not_opened(self):
        with mock.patch("labagent.survey.ONLINE_ONLY", 0xFFFFFFFF):
            if os.name == "nt":
                survey(self.data, self.catalog)
                self.assertEqual({s for (s,) in self.rows("status").values()}, {"online only"})

    def test_folder_is_assigned_to_its_project(self):
        projects = [{"name": "p1", "data_folders": ["US"], "repos": ["https://example.org/r"]}]
        survey(self.data, self.catalog, projects)
        survey(self.data, self.catalog, projects)  # twice, to check nothing is added double
        rows = self.rows("project_id")
        self.assertEqual((rows["US/rf.iq"], rows["MRI/a.nii"]), ([1], [None]))
        db = sqlite3.connect(self.catalog / "lab.db")
        counts = db.execute("SELECT (SELECT COUNT(*) FROM projects WHERE name = 'p1'), "
                            "(SELECT COUNT(*) FROM code_repos)").fetchone()
        db.close()
        self.assertEqual(counts, (1, 1))

    def test_summary_has_no_names(self):
        survey(self.data, self.catalog)
        text = summary(self.catalog)
        for secret in ("zorblatt", "quixly", "label.png", "copying", "notes", str(self.data)):
            self.assertNotIn(secret, text)
        self.assertIn("extension does not match content: 1", text)
        self.assertIn("pydicom", text)

    def test_unsafe_folders_are_refused(self):
        outside = self.data.parent / "catalog"
        for data, catalog in ((ROOT / "sample_data", outside), (self.data, self.data / "x"),
                              (self.data, ROOT / "index"), (self.data / "nope", outside)):
            with self.assertRaises(ValueError):
                check_folders(data, catalog, ROOT)
        check_folders(self.data, outside, ROOT)


if __name__ == "__main__":
    unittest.main()
