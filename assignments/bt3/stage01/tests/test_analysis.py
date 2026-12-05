"""Focused checks for labels, raw PCM measurement, and duplicate reporting."""

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from assignments.bt3.stage01.analysis import inspect, integrity, quality, read_pcm


CFG = {"dataset_root": "Dataset_vowels", "clipping_level": .99, "clipping_ratio": .001,
       "silence_rms": .001, "dc_offset": .05, "iqr_factor": 1.5}


class Stage01Tests(unittest.TestCase):
    def test_quality_on_known_signal(self):
        q = quality(np.array([[-1.0], [1.0], [-1.0], [1.0]]), .99)
        self.assertEqual(q["rms"], 1.0)
        self.assertEqual(q["zcr"], 1.0)
        self.assertEqual(q["mean"], 0.0)
        self.assertEqual(q["near_clip_ratio"], 1.0)

    def test_metadata_path_and_unreadable_file(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "Dataset_vowels" / "NguyenAmHuanLuyen-16k" / "01MDA"
            folder.mkdir(parents=True)
            good = folder / "a.wav"
            with wave.open(str(good), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                w.writeframes(np.array([0, 1000, -1000], dtype="<i2").tobytes())
            bad = folder / "e.wav"
            bad.write_bytes(b"broken")
            manifest = [{"sample_id": f"train/01MDA/{label}", "path": str(p.relative_to(root)).replace("\\", "/"),
                         "official_split": "train", "speaker_id": "01MDA", "label": label}
                        for label, p in (("a", good), ("e", bad))]
            rows, audio, issues = inspect(root, manifest, CFG)
            self.assertTrue(rows[0]["is_valid"])
            self.assertFalse(rows[1]["is_valid"])
            self.assertEqual(rows[0]["vowel_label"], "a")
            self.assertEqual(rows[0]["speaker_id"], "01MDA")
            self.assertEqual(rows[0]["sample_rate"], 16000)
            self.assertEqual(len(audio), 1)
            self.assertIn("unreadable_wav", {i["issue"] for i in issues})

    def test_duplicate_content_and_cross_split(self):
        rows = [{"file_name": "a.wav", "file_path": "train/x/a.wav", "sha256": "same", "pcm_sha256": "same", "split": "train", "speaker_id": "x", "vowel_label": "a"},
                {"file_name": "e.wav", "file_path": "test/x/e.wav", "sha256": "same", "pcm_sha256": "same", "split": "test", "speaker_id": "x", "vowel_label": "e"}]
        result = integrity(rows)
        self.assertEqual(result["speaker_overlap"], ["x"])
        self.assertEqual(len(result["cross_split_sha256_groups"]), 1)
        self.assertEqual(len(result["same_content_different_label"]), 1)
        self.assertEqual(len(result["duplicate_pcm_groups"]), 1)

    def test_empty_wav_is_counted_as_failure(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "Dataset_vowels" / "NguyenAmHuanLuyen-16k" / "01MDA"
            folder.mkdir(parents=True)
            path = folder / "a.wav"
            with wave.open(str(path), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            row = {"sample_id": "train/01MDA/a", "path": path.relative_to(root).as_posix(),
                   "official_split": "train", "speaker_id": "01MDA", "label": "a"}
            rows, audio, issues = inspect(root, [row], CFG)
            self.assertFalse(rows[0]["is_valid"])
            self.assertFalse(audio)
            self.assertIn("empty_wav", {i["issue"] for i in issues})


if __name__ == "__main__":
    unittest.main()
