"""Data-free checks for R6-Extended guards. Run with unittest discover."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "r6_extended", Path(__file__).resolve().parents[1] / "tools/run_r6_extended.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class Guards(unittest.TestCase):
    def fixture(self):
        row = dict(HOTA=37.0, DetA=25.0, AssA=54.0, IDF1=40.0, MOTA=20.0,
                   FP=1, FN=2, IDSW=0)
        return {"status": "PASS", "modality_reference": "rgb", "split": "test",
                "results": [dict(tracker="a", sequence=s, **row)
                            for s in ("one", "COMBINED_SEQ")]}

    def test_git_blob_raw_and_eol(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x"
            p.write_bytes(b"a\r\nb\r\n")
            self.assertEqual(m.verify_blob(p, m.blob(b"a\r\nb\r\n")), "raw")
            self.assertEqual(m.verify_blob(p, m.blob(b"a\nb\n"), 4), "lf")
            with self.assertRaises(ValueError):
                m.verify_blob(p, m.blob(b"a\nc\n"))
            with self.assertRaises(ValueError):
                m.verify_sha(p, "0" * 64)

    def test_summary_complete_and_compare(self):
        a = m.index_summary(self.fixture(), ["a"], {"one": 1})
        b = {k: dict(v) for k, v in a.items()}
        self.assertFalse(m.compare(a, b, 1e-9))
        b["a", "one"]["HOTA"] += 1e-10
        self.assertFalse(m.compare(a, b, 1e-9))
        b["a", "one"]["FP"] += 1
        self.assertEqual(m.compare(a, b, 1e-9)[0]["metric"], "FP")

    def test_reject_missing_duplicate_nonfinite_and_nonadditive(self):
        for mutation in ("missing", "duplicate", "nan", "counts"):
            with self.subTest(mutation=mutation):
                v = self.fixture()
                if mutation == "missing":
                    v["results"].pop()
                elif mutation == "duplicate":
                    v["results"].append(v["results"][0])
                elif mutation == "nan":
                    v["results"][0]["HOTA"] = float("nan")
                else:
                    v["results"][1]["FN"] = 8
                with self.assertRaises(ValueError):
                    m.index_summary(v, ["a"], {"one": 1})

    def test_output_overlap(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            protected = root / "archive"
            protected.mkdir()
            with self.assertRaises(ValueError):
                m.safe_output(protected / "child", [protected])
            with self.assertRaises(ValueError):
                m.safe_output(root, [protected])
            self.assertEqual(m.safe_output(root / "new", [protected]), root / "new")


if __name__ == "__main__":
    unittest.main()
