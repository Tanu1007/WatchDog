import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import cv2
    import torch
except ImportError:  # optional extras
    cv2 = torch = None

from watchdog_cctv import anomaly
from watchdog_cctv.types import Frame


class FakeEncoder:
    dim = 8

    def encode(self, frames_rgb):
        means = frames_rgb.reshape(len(frames_rgb), -1, 3).mean(1) / 255.0
        vectors = np.concatenate([means, means ** 2, means[:, :2] * 0.5], axis=1)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class _Boxes:
    def __init__(self, xyxy):
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32).reshape(-1, 4)


class _Result:
    def __init__(self, xyxy):
        self.boxes = _Boxes(xyxy)


class FakeDetector:
    """Two people whose boxes depend on the frame's mean colour."""

    def predict(self, images, **kwargs):
        out = []
        for image in images:
            shift = int(image.mean()) % 10
            out.append(_Result([[2 + shift, 4, 30 + shift, 40], [34, 2, 60, 30 + shift]]))
        return out


class FakeVideoModel(torch.nn.Module if torch else object):
    """Stands in for S3D: .features maps [B, 3, T, H, W] -> [B, 1024, t, h, w]."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Conv3d(3, 1024, kernel_size=(4, 8, 8), stride=(4, 8, 8))

    def features(self, x):
        return self.proj(x)


def write_video(path, frames=95, fps=10.0):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    rng = np.random.default_rng(0)
    for _ in range(frames):
        writer.write(np.full((48, 64, 3), rng.integers(0, 255, 3), dtype=np.uint8))
    writer.release()


def stream(video, featurizer):
    """Feed every frame like StreamingScene does, flushing after each one."""
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    values, index = {}, 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        featurizer.push(index / fps, image)
        values.update(featurizer.flush())
        index += 1
    capture.release()
    values.update(featurizer.flush(final=True))
    return values


@unittest.skipIf(torch is None, "torch/opencv not installed")
class FeaturizerTest(unittest.TestCase):
    def setUp(self):
        from watchdog_cctv import features

        self.features = features
        self.folder = tempfile.TemporaryDirectory()
        self.video = Path(self.folder.name) / "clip.avi"
        write_video(self.video)

    def tearDown(self):
        self.folder.cleanup()

    def check_live_equals_offline(self, make):
        offline, info = self.features.extract_video(self.video, make(), flush_every=3)
        live = stream(self.video, make())
        self.assertEqual(offline.shape[0], 10)  # 9.5 s -> seconds 0..9
        for second in range(offline.shape[0]):
            np.testing.assert_allclose(live[second], offline[second].astype(np.float32), atol=2e-3)

    def test_person_crops_live_equals_offline(self):
        make = lambda: self.features.PersonCropFeaturizer(FakeEncoder(), "cpu", detector_model=FakeDetector())
        self.check_live_equals_offline(make)
        offline, _ = self.features.extract_video(self.video, make())
        self.assertEqual(offline.shape[1], 9)
        np.testing.assert_allclose(offline[:, -1].astype(np.float32), 2 / 3, atol=1e-3)  # 2 people of max 3

    def test_motion_live_equals_offline(self):
        torch.manual_seed(0)
        model = FakeVideoModel()
        make = lambda: self.features.MotionFeaturizer("cpu", model=model)
        self.check_live_equals_offline(make)

    def test_motion_is_causal(self):
        """Second i only uses frames before i + 1: a prefix video gives the same features."""
        torch.manual_seed(0)
        model = FakeVideoModel()
        full, _ = self.features.extract_video(self.video, self.features.MotionFeaturizer("cpu", model=model))
        short = Path(self.folder.name) / "short.avi"
        write_video(short, frames=60)  # same rng -> same first 60 frames
        prefix, _ = self.features.extract_video(short, self.features.MotionFeaturizer("cpu", model=model))
        np.testing.assert_allclose(prefix[:6].astype(np.float32), full[:6].astype(np.float32), atol=2e-3)


@unittest.skipIf(torch is None, "torch/opencv not installed")
class MultiFeatureStreamingTest(unittest.TestCase):
    def test_streaming_with_person_extra_matches_offline(self):
        from watchdog_cctv import features

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            video = folder / "clip.avi"
            write_video(video)
            make = lambda: features.PersonCropFeaturizer(FakeEncoder(), "cpu", detector_model=FakeDetector())
            g, info = anomaly.extract_video_features(video, FakeEncoder(), sample_fps=4.0)
            p, _ = features.extract_video(video, make())
            for name, array in (("g", g), ("p", p)):
                (folder / name).mkdir()
                np.save(folder / name / "clip.npy", array)
            combined = anomaly.load_features([folder / "g", folder / "p"], "clip")
            self.assertEqual(combined.shape, (10, 17))

            torch.manual_seed(0)
            model = anomaly.build_model(dim=17, hidden=8, dilations=(1, 2, 4))
            run = folder / "run"
            run.mkdir()
            anomaly.save(run / "model.pt", model, {
                "policy": {"threshold": 0.01, "persistence_s": 1.0, "require_person": False},
                "sample_fps": 4.0,
                "feature_specs": [{"kind": "clip"}, {"kind": "person"}],
            })
            offline = anomaly.SceneScorer(run).scores(combined)
            scene = anomaly.StreamingScene(run, encoder=FakeEncoder(), extras=[make()])
            capture = cv2.VideoCapture(str(video))
            streamed, index = [], 0
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                before = scene.second
                scene.observe(Frame(index / info["fps"], ()), image)
                if scene.second > before:
                    streamed.append(scene.last_score)
                index += 1
            capture.release()
            scene.finish()
            streamed.append(scene.last_score)
            self.assertEqual(scene.window, 1 + 4 * 7)  # longer memory: dilations 1, 2, 4
            np.testing.assert_allclose(streamed, offline, atol=2e-3)


if __name__ == "__main__":
    unittest.main()
