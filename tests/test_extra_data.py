import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]


def _module(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _video(path, size=(640, 352), fps=25.0, frames=50):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        writer.write(np.full((size[1], size[0], 3), i * 4 % 255, dtype=np.uint8))
    writer.release()


class ExtraDataTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_letterbox_keeps_aspect_and_ucf_size(self):
        prepare = _module("prepare_extra_videos")
        frame = np.full((352, 640, 3), 200, dtype=np.uint8)
        out = prepare.letterbox(frame)
        assert out.shape == (240, 320, 3)
        assert out[0].max() == 0 and out[-1].max() == 0  # padded rows top and bottom
        assert out[120, 160].min() > 150  # picture in the middle


    def test_normalize_retimes_to_30_fps(self):
        tmp_path = self.tmp
        prepare = _module("prepare_extra_videos")
        source = tmp_path / "main1_Trim1.mp4"
        _video(source, fps=25.0, frames=50)  # 2 s
        frames, seconds, info = prepare.normalize(source, tmp_path / "out.mp4")
        capture = cv2.VideoCapture(str(tmp_path / "out.mp4"))
        assert (int(capture.get(3)), int(capture.get(4))) == (320, 240)
        assert round(capture.get(5)) == 30
        capture.release()
        assert abs(seconds - 2.0) < 0.05 and abs(frames - 60) <= 1
        assert info["source_width"] == 640


    def test_extra_clips_load_from_manifest(self):
        tmp_path = self.tmp
        train = _module("train_anomaly")
        features = tmp_path / "features"
        features.mkdir()
        rows = []
        for i, category in enumerate(["Shoplifting", "Normal", "Shoplifting"]):
            clip_id = f"zen_{category.lower()}_{i}"
            np.save(features / f"{clip_id}.npy", np.ones((4, 8), dtype=np.float16) * i)
            rows.append({"dataset": "extra", "clip_id": clip_id, "split": "train", "category": category,
                         "video_path": "", "video_bytes": "", "annotation_path": "", "source": "main1"})
        manifest = tmp_path / "extra.csv"
        with manifest.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        videos = train.load_split(tmp_path, [features], ["Shoplifting", "Normal"], manifest, "extra",
                                  exclude={"zen_shoplifting_2"})
        assert sorted((v["clip_id"], v["label"]) for v in videos) == [
            ("zen_normal_1", 0.0), ("zen_shoplifting_0", 1.0)]


if __name__ == "__main__":
    unittest.main()
