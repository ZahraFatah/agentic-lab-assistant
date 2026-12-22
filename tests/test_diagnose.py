import sys
import tempfile
import unittest
from pathlib import Path

import nrrd
import numpy as np
from pydicom.uid import generate_uid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from labagent.catalog import open_catalog
from labagent.diagnose import diagnose, link_counts, normal_id
from labagent.survey import survey
from test_curator import write_dicom


class DiagnoseTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data, self.catalog = Path(temp.name) / "data", Path(temp.name) / "catalog"
        d = self.data
        # The same two volunteers got different IDs on the two scanners.
        for person, us_id, mri_id in (("Quixly", "VOL-007", "vol007"), ("Zorblatt", "VOL-008", "VOL_8")):
            write_dicom(d / f"US/scan_{us_id}/loop.dcm", us_id, "US", generate_uid(), generate_uid(),
                        PatientName=f"{person}^Ann", Manufacturer="ZONARE", NumberOfFrames=10)
            write_dicom(d / f"MRI/{mri_id}/s1.dcm", mri_id, "MR", generate_uid(), generate_uid(),
                        PatientName=f"{person}^Ann")
        (d / "US/scan_VOL-007/rf.iq").write_bytes(bytes(range(256)) * 8)
        (d / "Other/raw_only").mkdir(parents=True)
        (d / "Other/raw_only/rf.iq").write_bytes(bytes(range(256)) * 8)
        nrrd.write(str(d / "MRI/vol007/one_slice_label.nrrd"), np.zeros((3, 4), np.uint8))
        nrrd.write(str(d / "MRI/vol007/turned_label.nrrd"), np.zeros((4, 1, 3), np.uint8))
        nrrd.write(str(d / "MRI/vol007/odd_label.nrrd"), np.zeros((9, 9, 9), np.uint8))

    def test_report(self):
        survey(self.data, self.catalog)
        with open_catalog(self.catalog) as db:
            text = diagnose(db, str(self.data))
        def counts(line):
            return [int(n) for n in line.split()[-3:]]
        rows = {line.split("  ")[1].strip(): line for line in text.splitlines() if line.startswith("  ")}
        self.assertEqual(counts(rows["patient ID, cleaned (case, dashes, leading zeros)"]), [2, 2, 0])
        self.assertEqual(counts(rows["patient name"]), [2, 2, 0])
        self.assertEqual(counts(rows["ID-like words in folder names"]), [2, 2, 0])
        # every invented scan has the same date, so a date links everyone to everyone
        self.assertEqual(counts(rows["study date within 0 days"]), [2, 2, 4])
        for reason in ("2D label (one slice or frame)", "same numbers in another axis order",
                       "no image with this in-plane size"):
            self.assertEqual(rows[reason].split()[len(reason.split())], "1")
        for fact in ("ZONARE DICOM in the same folder: 1", "no ZONARE DICOM nearby: 1"):
            self.assertIn(fact, text)
        for secret in ("Quixly", "Zorblatt", "VOL", "vol007", "2024"):
            self.assertNotIn(secret, text)
        with open_catalog(self.catalog) as db:
            self.assertEqual(db.execute(__import__("sqlalchemy").text("SELECT COUNT(*) FROM file_links")).scalar(), 0)

    def test_helpers(self):
        self.assertEqual({normal_id(v) for v in ("VOL-007", "vol_7", "Vol 007")}, {"VOL7"})
        self.assertEqual(link_counts({"u1": {"a"}, "u2": {"b"}}, {"m1": {"a", "b"}}), (2, 1, 1))


if __name__ == "__main__":
    unittest.main()
