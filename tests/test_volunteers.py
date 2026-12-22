import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from labagent.survey import summary, survey
from labagent.volunteers import numbers_in
from test_curator import write_dicom


class NumberTest(unittest.TestCase):
    def test_prefix_variants_give_the_same_volunteer(self):
        for name in ("MF 0398", "MF0398", "mf_398", "MF-0398 day 2", "MF0398", "MRI 398", "MRI_398", "mri-0398"):
            self.assertEqual(set(numbers_in(f"top/{name}/file.dcm")), {"398"}, name)

    def test_398_and_598_are_different(self):
        self.assertEqual(set(numbers_in("MRI/MRI 398/a")), {"398"})
        self.assertEqual(set(numbers_in("MRI/MRI 598/a")), {"598"})

    def test_dates_series_and_sizes_are_not_volunteers(self):
        for path in ("MRI/MRI_20240315/a.dcm", "MRI/MF_20240315/a.dcm", "MRI/MRI 2024/a", "MRI/Series 398/a", "US/512 x 512/a",
                     "MRI/MRI 3T/a", "US/FORMF0398/a", "MRI/MRI 0000/a"):
            self.assertEqual(numbers_in(path), set(), path)

    def test_two_numbers_are_kept_apart(self):
        self.assertEqual(set(numbers_in("MRI/MRI 398/MF 0399 copy.txt")), {"398", "399"})


class VolunteerSurveyTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data, self.catalog = Path(temp.name) / "data", Path(temp.name) / "catalog"
        us, mri = self.data / "Ultrasound", self.data / "MRI"
        write_dicom(us / "MF 0398" / "loop1.dcm", "P1", "US", "1.1", "1.1.1")
        (us / "MF_0399").mkdir(parents=True)
        (us / "MF_0399" / "raw.iq").write_bytes(b"\x01\x02" * 50)
        write_dicom(mri / "MRI 398" / "t1.dcm", "P2", "MR", "2.1", "2.1.1")
        write_dicom(mri / "MRI-598" / "t1.dcm", "P3", "MR", "3.1", "3.1.1")
        write_dicom(mri / "MRI_20240315" / "t1.dcm", "P4", "MR", "4.1", "4.1.1")
        (mri / "MRI 398" / "MF 0399 notes.txt").write_text("hello", encoding="utf-8")

    def rows(self):
        db = sqlite3.connect(self.catalog / "lab.db")
        try:
            return db.execute("select f.path, v.volunteer, v.modality, v.confirmed "
                              "from volunteer_files v join files f on f.id = v.file_id").fetchall()
        finally:
            db.close()

    def test_pairs_us_and_mri_and_prints_counts_only(self):
        survey(self.data, self.catalog)
        found = {Path(path).name: (volunteer, modality) for path, volunteer, modality, _ in self.rows()}
        self.assertEqual(found["loop1.dcm"], ("398", "US"))
        self.assertEqual(found["raw.iq"], ("399", "US"))  # no header: .iq is ultrasound
        self.assertEqual(found["MF 0399 notes.txt"], (None, "MRI"))  # two numbers: left undecided

        text = summary(self.catalog)
        part = text[text.index("VOLUNTEERS FROM NAMES"):]
        numbers = {line.split()[0]: line.split()[1:4] for line in part.splitlines()
                   if line.split() and line.split()[0] in ("300s", "500s", "other", "total") and len(line.split()) == 4}
        self.assertEqual(numbers["300s"], ["1", "0", "1"])  # 399 US only, 398 both
        self.assertEqual(numbers["500s"], ["0", "1", "0"])
        self.assertEqual(numbers["total"], ["1", "1", "1"])
        self.assertIn("files with conflicting numbers: 1", part)
        self.assertIn("files with no number: 1", part)
        for secret in ("0398", "MF 0398", "MRI 398", "598", "20240315"):
            self.assertNotIn(secret, text)

    def test_confirmed_rows_survive_a_rerun(self):
        survey(self.data, self.catalog)
        db = sqlite3.connect(self.catalog / "lab.db")
        db.execute("update volunteer_files set volunteer = '399', confirmed = 1 "
                   "where file_id = (select id from files where path like '%notes.txt')")
        db.commit()
        db.close()
        survey(self.data, self.catalog)
        notes = [row for row in self.rows() if row[0].endswith("notes.txt")]
        self.assertEqual(notes[0][1:], ("399", "MRI", 1))


if __name__ == "__main__":
    unittest.main()
