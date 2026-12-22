import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import nrrd
import numpy as np
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from labagent.survey import summary, survey

SECRETS = ("VOL-007", "VOL-008", "Zorblatt", "Quixly", "20240315", "2024", "knee protocol")


def write_dicom(path: Path, patient: str, modality: str, study: str, series: str, **extra):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.PatientID, ds.PatientName, ds.Modality = patient, "Zorblatt^Quixly", modality
    ds.StudyInstanceUID, ds.SeriesInstanceUID = study, series
    ds.StudyDate, ds.Rows, ds.Columns = "20240315", 4, 3
    ds.SeriesDescription = "knee protocol"
    for name, value in extra.items():
        setattr(ds, name, value)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(path, enforce_file_format=True)


class CuratorTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data, self.catalog = Path(temp.name) / "data", Path(temp.name) / "catalog"
        mr_study, us_study, series = generate_uid(), generate_uid(), generate_uid()
        for i in range(5):  # one MRI series of 5 slices: a 3 x 4 x 5 volume
            write_dicom(self.data / f"MRI/VOL-007/s{i}.dcm", "VOL-007", "MR", mr_study, series,
                        ImageType=["DERIVED", "PRIMARY", "DIXON", "WATER"], Manufacturer="Siemens Healthineers",
                        ManufacturerModelName="MAGNETOM Skyra")
        write_dicom(self.data / "US/VOL-007/loop.mov", "VOL-007", "US", us_study, generate_uid(),
                    NumberOfFrames=40, Manufacturer="GE Healthcare", ManufacturerModelName="Vivid E95")
        write_dicom(self.data / "US/second/still", "VOL-008", "US", generate_uid(), generate_uid(),
                    Manufacturer="Zorblatt Imaging")
        nrrd.write(str(self.data / "MRI/VOL-007/VOL-007_seg.nrrd"), np.zeros((3, 4, 5), np.uint8),
                   {"space origin": [0, 0, 0], "space directions": np.eye(3)})
        nrrd.write(str(self.data / "MRI/VOL-007/scan.nrrd"), np.zeros((3, 4, 5), np.float32),
                   {"space origin": [0, 0, 0], "space directions": np.eye(3)})
        nrrd.write(str(self.data / "MRI/orphan_label.nrrd"), np.zeros((9, 9, 9), np.uint8))
        (self.data / "US/VOL-007/rf.iq").write_bytes(bytes(range(256)) * 40)
        (self.data / "US/VOL-007/rf.xml").write_text("<scanner/>")

    def query(self, sql):
        db = sqlite3.connect(self.catalog / "lab.db")
        result = db.execute(sql).fetchall()
        db.close()
        return result

    def test_headers_sessions_and_labels(self):
        run = survey(self.data, self.catalog)
        self.assertEqual((run["headers read"], run["header errors"]), (10, 0))
        self.assertEqual(self.query("SELECT COUNT(*) FROM subjects"), [(2,)])
        self.assertEqual(self.query("SELECT modality, COUNT(*) FROM sessions GROUP BY 1"), [("MRI", 1), ("US", 2)])
        self.assertEqual(self.query("SELECT COUNT(*) FROM image_info WHERE dixon = 'water'"), [(5,)])
        links = self.query("SELECT c.path, p.path, l.evidence FROM file_links l "
                           "JOIN files c ON c.id = l.child_id JOIN files p ON p.id = l.parent_id")
        self.assertEqual(len(links), 1)
        self.assertTrue(links[0][0].endswith("VOL-007_seg.nrrd") and links[0][1].endswith("scan.nrrd"))
        self.assertIn("same origin", links[0][2])

    def test_ids_are_not_stored(self):
        survey(self.data, self.catalog)
        db = sqlite3.connect(self.catalog / "lab.db")
        dump = "\n".join(db.iterdump())
        db.close()
        for secret in ("VOL-008", "Zorblatt^Quixly"):  # VOL-007 is also a folder name, so paths hold it
            self.assertNotIn(secret, dump)

    def test_summary_is_safe_and_useful(self):
        survey(self.data, self.catalog)
        text = summary(self.catalog)
        for secret in SECRETS:
            self.assertNotIn(secret, text)
        for fact in ("subjects with both US and MRI: 1", "MRI Dixon images: water 5",
                     "cine loops): 1", "labels matched to an image: 1", "Vivid E95", "(other maker)",
                     ".xml x1"):
            self.assertIn(fact, text)

    def test_second_run_rereads_only_changes_and_keeps_confirmed_links(self):
        survey(self.data, self.catalog)
        db = sqlite3.connect(self.catalog / "lab.db")
        db.execute("UPDATE file_links SET confirmed = 1")
        db.commit()
        db.close()
        run = survey(self.data, self.catalog)
        self.assertEqual(run["headers read"], 0)
        self.assertEqual(self.query("SELECT COUNT(*), SUM(confirmed) FROM file_links"), [(1, 1)])
        self.assertEqual(self.query("SELECT COUNT(*) FROM subjects"), [(2,)])


if __name__ == "__main__":
    unittest.main()
