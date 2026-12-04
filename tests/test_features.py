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


def unit_rows(rows, dim, seed):
    e = np.random.default_rng(seed).normal(size=(rows, dim)).astype(np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


class TextFeatureTest(unittest.TestCase):
    def setUp(self):
        from watchdog_cctv import features

        self.features = features

    def test_softmax_and_theft_mass(self):
        e = unit_rows(5, 8, 0)
        x = unit_rows(4, 8, 1)
        out = self.features.text_features(x, e, theft_prompts=2, logit_scale=100.0)
        self.assertEqual(out.shape, (4, 6))
        np.testing.assert_allclose(out[:, :5].sum(1), 1.0, atol=1e-5)
        np.testing.assert_allclose(out[:, 5], out[:, :2].sum(1), atol=1e-6)
        # the closest prompt gets the most probability
        cos = x.astype(np.float16).astype(np.float32) @ e.T
        np.testing.assert_array_equal(out[:, :5].argmax(1), cos.argmax(1))

    def test_scale_invariant_and_uses_only_the_embedding_columns(self):
        e = unit_rows(3, 8, 2)
        x = unit_rows(2, 8, 3)
        person = np.concatenate([x * 0.5, [[0.33], [0.66]]], axis=1)  # crop vector + people count
        a = self.features.text_features(x, e, 1)
        b = self.features.text_features(person, e, 1)
        np.testing.assert_allclose(a, b, atol=1e-3)

    def test_missing_vector_gives_zeros(self):
        e = unit_rows(3, 8, 4)
        x = np.zeros((2, 9), dtype=np.float32)
        x[:, -1] = 0.5  # people count only, no crop embedding
        np.testing.assert_array_equal(self.features.text_features(x, e, 1), np.zeros((2, 4)))
        self.assertEqual(self.features.TextPromptFeature(
            {"embeddings": e.tolist(), "theft_prompts": 1})(None).shape, (4,))

    def test_source_index(self):
        specs = [{"kind": "clip"}, {"kind": "person", "encoder": "ViT-B-16/openai"},
                 {"kind": "text", "source": {"kind": "clip", "encoder": "ViT-B-16/openai"}},
                 {"kind": "text", "source": {"kind": "person", "encoder": "ViT-B-16/openai"}},
                 {"kind": "text", "source": {"kind": "clip", "encoder": "ViT-L-14/openai"}}]
        self.assertEqual(self.features.source_index(specs, 2), 0)  # missing encoder = ViT-B/16
        self.assertEqual(self.features.source_index(specs, 3), 1)
        with self.assertRaises(ValueError):
            self.features.source_index(specs, 4)

    def test_spec_round_trip(self):
        e = unit_rows(4, 8, 5)
        spec = self.features.text_spec({"kind": "clip", "encoder": "ViT-L-14/openai"}, e, list("abcd"), 2, 100.0)
        self.assertEqual(spec["source"], {"kind": "clip", "encoder": "ViT-L-14/openai"})
        live = self.features.TextPromptFeature(spec)
        x = unit_rows(1, 8, 6)[0]
        np.testing.assert_allclose(live(x), self.features.text_features(x[None], e, 2)[0], atol=1e-4)


@unittest.skipIf(torch is None, "torch/opencv not installed")
class TextStreamingTest(unittest.TestCase):
    def test_streaming_with_text_features_matches_offline(self):
        from watchdog_cctv import features

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            video = folder / "clip.avi"
            write_video(video)
            make = lambda: features.PersonCropFeaturizer(FakeEncoder(), "cpu", detector_model=FakeDetector())
            g, info = anomaly.extract_video_features(video, FakeEncoder(), sample_fps=4.0)
            p, _ = features.extract_video(video, make())
            fake = "Fake/none"
            clip_spec, person_spec = {"kind": "clip", "encoder": fake}, {"kind": "person", "encoder": fake}
            text_g = features.text_spec(clip_spec, unit_rows(5, 8, 7), list("abcde"), 2, 100.0)
            text_p = features.text_spec(person_spec, unit_rows(4, 8, 8), list("wxyz"), 1, 100.0)
            # offline: built from the stored float16 files, like build_text_features.py
            tg = features.text_features(g, np.array(text_g["embeddings"]), 2, 100.0).astype(np.float16)
            tp = features.text_features(p, np.array(text_p["embeddings"]), 1, 100.0).astype(np.float16)
            for name, array in (("g", g), ("p", p), ("tg", tg), ("tp", tp)):
                (folder / name).mkdir()
                np.save(folder / name / "clip.npy", array)
            combined = anomaly.load_features([folder / n for n in ("g", "p", "tg", "tp")], "clip")
            self.assertEqual(combined.shape, (10, 8 + 9 + 6 + 5))

            torch.manual_seed(0)
            model = anomaly.build_model(dim=28, hidden=8)
            run = folder / "run"
            run.mkdir()
            anomaly.save(run / "model.pt", model, {
                "policy": {"threshold": 0.01, "persistence_s": 1.0, "require_person": False},
                "sample_fps": 4.0, "encoder": fake,
                "feature_specs": [clip_spec, person_spec, text_g, text_p],
            })
            offline = anomaly.SceneScorer(run).scores(combined)
            scene = anomaly.StreamingScene(run, encoder=FakeEncoder(), extras=[make()])
            self.assertEqual(sorted(scene.derived), [2, 3])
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
            np.testing.assert_allclose(streamed, offline, atol=2e-3)


class NmsTimeLimitTest(unittest.TestCase):
    def test_time_limit_is_raised_once(self):
        try:
            from ultralytics.utils import nms
        except ImportError:
            self.skipTest("ultralytics not installed")
        from watchdog_cctv import features

        saved = nms.non_max_suppression
        seen = []
        nms.non_max_suppression = lambda *a, **k: seen.append(k) or "ok"
        try:
            self.assertTrue(features.disable_nms_time_limit())
            self.assertTrue(features.disable_nms_time_limit())  # not wrapped twice
            self.assertEqual(nms.non_max_suppression("preds", max_time_img=0.05), "ok")
            self.assertEqual(len(seen), 1)
            self.assertGreaterEqual(seen[0]["max_time_img"], 3600.0)
        finally:
            nms.non_max_suppression = saved


if __name__ == "__main__":
    unittest.main()
