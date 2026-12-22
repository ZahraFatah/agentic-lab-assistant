import csv
import sys
import tempfile
import unittest
from pathlib import Path

import nrrd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from labagent.catalog import open_catalog
from labagent.overview import build_overview
from labagent.survey import survey
from test_curator import write_dicom


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


class OverviewTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.data, self.catalog, self.project = base / "data", base / "catalog", base / "project"
        self.project.mkdir()
        (self.project / ".gitignore").write_text("index/\nprivate/\n", encoding="utf-8")
        us, mri = self.data / "Ultrasound", self.data / "MRI"
        write_dicom(us / "MF0398" / "Pre-Training" / "loop.dcm", "VOL-007", "US", "1.1", "1.1.1", NumberOfFrames=20)
        (us / "MF0398" / "Pre-Training" / "raw.iq").write_bytes(bytes(range(256)) * 4)
        for n in range(3):
            write_dicom(mri / "MF0398PRE" / "dixon" / f"w{n}.dcm", "VOL-008", "MR", "2.1", "2.1.1",
                        ImageType=["ORIGINAL", "PRIMARY", "DIXON", "WATER"], SeriesDescription="t1_vibe_dixon_W",
                        SliceThickness=3, SpacingBetweenSlices=3, MagneticFieldStrength=1.5, FlipAngle=9)
        write_dicom(mri / "MF0398POST" / "cine.dcm", "VOL-008", "MR", "2.2", "2.2.1", SliceThickness=3)
        for n in range(2):
            write_dicom(mri / "MF0598" / f"s{n}.dcm", "VOL-009", "MR", "3.1", "3.1.1",
                        SliceThickness=1, SpacingBetweenSlices=1, MagneticFieldStrength=1.5)
        label = np.zeros((3, 4, 3), dtype=np.uint8)
        (mri / "MF0398PRE" / "seg").mkdir(parents=True)
        nrrd.write(str(mri / "MF0398PRE" / "seg" / "MF0398PRE_ED_muscle.seg.nrrd"), label,
                   {"Segment0_Name": "quadriceps", "Segment0_ID": "Segment_1"})
        tracing = np.zeros((4, 3, 4, 1), dtype=np.uint8)
        (us / "MF0398" / "Pre-Training" / "Traced Contour").mkdir(parents=True)
        for who in ("Zed", "Quill"):
            nrrd.write(str(us / "MF0398" / "Pre-Training" / "Traced Contour" / f"MF0398PRE_3_ED_15_{who}.nrrd"), tracing)
        nrrd.write(str(mri / "MF0398PRE" / "seg" / "MF0398PRE_ED-Segmentation-3D-UNET.seg.nrrd"), label,
                   {"Segment0_Name": "quadriceps"})
        (mri / "protocol.txt").write_text("Protocol: slice thickness 3 mm for the 300s, scanner notes.",
                                          encoding="utf-8")
        nrrd.write(str(mri / "MF0398PRE" / "398-PRE-EndDiastole-Cropped.nrrd"), np.zeros((3, 4, 2), dtype=np.uint16),
                   {"space": "left-posterior-superior",
                    "space directions": [[1.5, 0, 0], [0, 1.5, 0], [0, 0, 10]], "space origin": [0, 0, 0]})
        copy = us / "MF0398" / "Pre-Training" / "Traced Contour" / "again"
        copy.mkdir()
        (copy / "MF0398PRE_3_ED_15_Zed.nrrd").write_bytes(
            (us / "MF0398" / "Pre-Training" / "Traced Contour" / "MF0398PRE_3_ED_15_Zed.nrrd").read_bytes())
        # a second saved version of the same segmentation (same name, other size) in another export
        (mri / "export2" / "MF0398PRE").mkdir(parents=True)
        nrrd.write(str(mri / "export2" / "MF0398PRE" / "MF0398PRE_ED_muscle.seg.nrrd"), label + 1,
                   {"Segment0_Name": "quadriceps", "Segment0_ID": "Segment_1", "edited": "again"})
        survey(self.data, self.catalog)

    def export(self):
        with open_catalog(self.catalog) as db:
            return build_overview(db, str(self.data), self.project)

    def test_export_has_what_sorting_needs_and_no_personal_fields(self):
        summary, out = self.export()
        volunteers = {(r["volunteer"], r["visit (guess)"]): r for r in rows(out / "volunteers.csv")}
        self.assertEqual(set(volunteers), {("398", "PRE"), ("398", "POST"), ("598", "")})
        first = volunteers[("398", "PRE")]
        self.assertEqual((first["US cine DICOM"], first["IQ files"], first["MRI DICOM files"]), ("1", "1", "3"))
        self.assertEqual((first["echo tracings"], first["echo observers"]), ("2", "2"))
        self.assertEqual((first["MRI segmentations by people"], first["MRI segmentations by a model"]), ("1", "1"))
        self.assertEqual(first["status (guess)"], "US + MRI, echo traced, MRI segmented")
        self.assertEqual(first["labels saved in two versions"], "1")
        self.assertEqual(volunteers[("598", "")]["status (guess)"], "MRI only, untouched")
        self.assertEqual(volunteers[("598", "")]["group"], "500s")
        self.assertEqual(first["subgroup (guess, by MRI slice spacing)"], "300s, 10 mm slices")

        self.assertEqual(volunteers[("398", "POST")]["status (guess)"], "MRI only, untouched")
        label = next(r for r in rows(out / "files.csv") if r["name"].endswith(".seg.nrrd"))
        self.assertEqual((label["visit (guess)"], label["phase (ED/ES)"]), ("PRE", "ED"))
        series = rows(out / "dicom_series.csv")
        self.assertIn("t1_vibe_dixon_W", {r["SeriesDescription"] for r in series})
        self.assertIn("9.0", {r["FlipAngle"] for r in series})
        self.assertIn("quadriceps", {r["segment names"] for r in rows(out / "nrrd.csv")})
        documents = rows(out / "documents.csv")
        self.assertTrue(documents[0]["path"].endswith("protocol.txt"))
        self.assertIn("500s MRI: 1 volunteers", summary)

        everything = "".join(p.read_text(encoding="utf-8-sig") for p in out.glob("*.csv")) + \
            (out / "groups.txt").read_text(encoding="utf-8")
        for secret in ("VOL-007", "VOL-008", "Zorblatt", "Quixly", "slice thickness 3 mm for the 300s"):
            self.assertNotIn(secret, everything)
        self.assertTrue((out / "overview.xlsx").exists())
        page = (out / "lab_data_overview.html").read_text(encoding="utf-8")
        self.assertIn('"volunteer": "398"', page)
        self.assertNotIn("http", page.split("<script>")[0] + page.split("</script>")[-1])  # nothing loaded from the web
        for secret in ("VOL-007", "Zorblatt", "Quixly"):
            self.assertNotIn(secret, page)

    def test_an_older_catalog_gets_the_new_column(self):
        import sqlite3
        db = sqlite3.connect(self.catalog / "lab.db")
        db.execute("drop table volunteer_files")
        db.execute("create table volunteer_files (file_id integer primary key, volunteer varchar, "
                   "modality varchar, evidence varchar, confirmed boolean)")
        db.commit()
        db.close()
        summary, out = self.export()
        self.assertTrue((out / "volunteers.csv").exists())

    def test_enhanced_files_keep_spacing_in_a_sequence(self):
        from pydicom.dataset import Dataset
        from pydicom.sequence import Sequence
        from labagent.headers import shared_measure
        measures = Dataset()
        measures.PixelSpacing, measures.SliceThickness = [1.9, 1.9], 5
        group = Dataset()
        group.PixelMeasuresSequence = Sequence([measures])
        ds = Dataset()
        ds.SharedFunctionalGroupsSequence = Sequence([group])
        self.assertEqual(float(shared_measure(ds, "SliceThickness")), 5.0)
        self.assertIsNone(shared_measure(Dataset(), "SliceThickness"))

    def test_old_headers_are_read_again_with_new_rules(self):
        import sqlite3
        db = sqlite3.connect(self.catalog / "lab.db")
        db.execute("update image_info set reader_version = null, kind = 'image'")
        db.commit()
        db.close()
        survey(self.data, self.catalog)
        db = sqlite3.connect(self.catalog / "lab.db")
        kinds = db.execute("select count(*) from image_info where kind = 'label'").fetchone()[0]
        db.close()
        self.assertEqual(kinds, 6)  # three Slicer segmentations (one a second version) and three echo tracings (one a copy)

    def test_refuses_when_the_export_folder_is_not_ignored(self):
        (self.project / ".gitignore").write_text("index/\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.export()


if __name__ == "__main__":
    unittest.main()
