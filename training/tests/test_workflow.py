"""Offline tests. Run python -m unittest discover -s tests."""

import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ai4ps


class Workflow(unittest.TestCase):
    def test_profiles(self):
        for name in ai4ps.MODELS:
            self.assertEqual(ai4ps.profile(name)["model"], name)

    def test_invalid_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            for change in (
                {"caps": [178, 178]},
                {"caps": [100]},
                {"run": "../output"},
                {"seed": 2},
                {"detectors": []},
                {"model": "other"},
            ):
                path.write_text(json.dumps(dict(ai4ps.profile("unet"), **change)))
                with self.assertRaises(ValueError):
                    ai4ps.profile(str(path))

    def test_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h = np.zeros((1, 2, 3, 291), bool)
            h[0, 1, 2, :10] = True
            for k in "WAV":
                (root / k).mkdir()
                np.savez(root / k / "west.npz", h=h, count=h.sum(-1))
            ai4ps.summarize(
                dict(ai4ps.profile("momo"), caps=[714], detectors=["vote"]), root
            )
            result = ai4ps.load(root / "summary.json")["results"]["W"]
            self.assertEqual((result["hits"], result["decisions"]), (10, 291))

    def test_missing_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = subprocess.run(
                [sys.executable, ROOT / "ai4ps.py", "prepare"],
                cwd=tmp,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("HeadCraters.csv", p.stderr)
            self.assertFalse((Path(tmp) / "work").exists())

    def test_smoke(self):
        subprocess.run([sys.executable, ROOT / "ai4ps.py", "smoke"], check=True)


class CacheTest(unittest.TestCase):
    def test_validated_cache_does_not_require_mosaic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = json.loads((ROOT / "src/sources.json").read_bytes())
            for body, rows in metadata["tiles"].items():
                folder = root / "optical84" / body / "raw"
                folder.mkdir(parents=True)
                for r in rows:
                    (folder / ("%s_%s.npz" % tuple(r["job"][1:3]))).touch()
            p = subprocess.run(
                [sys.executable, ROOT / "src/ingest.py", root],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("HeadCraters.csv", p.stderr)
            self.assertNotIn("mosaics", p.stderr)
