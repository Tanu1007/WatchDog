import unittest

from watchdog_cctv import anomaly
from watchdog_cctv.types import Frame, Observation

try:
    import torch
except ImportError:  # the rules engine runs without torch
    torch = None


def person(track_id):
    return Observation(track_id, "person", (0.1, 0.1, 0.2, 0.5))


class SceneAlarmTest(unittest.TestCase):
    policy = anomaly.AlarmPolicy(threshold=0.5, persistence_s=2.0, clear_s=3.0, smoothing_s=1.0)

    def test_sustained_high_score_alerts_once(self):
        scores = [0.1] * 5 + [0.9] * 10 + [0.1] * 5
        people = [{7: 4}] * len(scores)
        alerts = anomaly.run_scene_alarm(scores, self.policy, people)
        self.assertEqual(len(alerts), 1)
        alert = alerts[0]
        self.assertEqual(alert.trigger_reason, "scene_theft_anomaly")
        self.assertIsNone(alert.owner_track_id)
        self.assertEqual(alert.actor_track_id, 7)
        # snippet 5 is decided at 6.0 s; persistence 2 s -> decision at 8.0 s
        self.assertEqual(alert.cue_timestamp, 6.0)
        self.assertEqual(alert.decision_timestamp, 8.0)

    def test_brief_spike_does_not_alert(self):
        scores = [0.1] * 5 + [0.9] * 2 + [0.1] * 5
        self.assertEqual(anomaly.run_scene_alarm(scores, self.policy, [{1: 1}] * 12), [])

    def test_person_gate(self):
        scores = [0.9] * 10
        self.assertEqual(anomaly.run_scene_alarm(scores, self.policy, [{}] * 10), [])
        ungated = anomaly.AlarmPolicy(0.5, 2.0, 3.0, 1.0, require_person=False)
        self.assertEqual(len(anomaly.run_scene_alarm(scores, ungated, [{}] * 10)), 1)

    def test_rearms_after_clear_interval(self):
        episode = [0.9] * 5
        short_gap = episode + [0.1] * 2 + episode
        long_gap = episode + [0.1] * 4 + episode
        people = lambda n: [{1: 1}] * n
        self.assertEqual(len(anomaly.run_scene_alarm(short_gap, self.policy, people(len(short_gap)))), 1)
        self.assertEqual(len(anomaly.run_scene_alarm(long_gap, self.policy, people(len(long_gap)))), 2)

    def test_smoothing_delays_threshold_crossing(self):
        smooth = anomaly.AlarmPolicy(0.5, 1.0, 3.0, smoothing_s=5.0, require_person=False)
        alerts = anomaly.run_scene_alarm([0.0] * 5 + [1.0] * 10, smooth)
        self.assertEqual(len(alerts), 1)
        self.assertGreater(alerts[0].cue_timestamp, 6.0)

    def test_realert_while_episode_stays_high(self):
        policy = anomaly.AlarmPolicy(0.5, 2.0, 3.0, 1.0, require_person=False, realert_s=5.0)
        alerts = anomaly.run_scene_alarm([0.9] * 20, policy)
        self.assertEqual([a.decision_timestamp for a in alerts], [3.0, 8.0, 13.0, 18.0])
        # re-alerting does not bridge a short gap: the second run is not re-armed
        gap = [0.9] * 4 + [0.1] * 2 + [0.9] * 10
        self.assertEqual(len(anomaly.run_scene_alarm(gap, policy)), 1)

    def test_fast_alert_times_matches_scene_alarm(self):
        import random

        import numpy as np

        rng = random.Random(0)
        for trial in range(300):
            n = rng.randint(1, 120)
            scores = [rng.random() ** rng.choice([0.3, 1, 3]) for _ in range(n)]
            present = [rng.random() < 0.85 for _ in range(n)]
            policy = anomaly.AlarmPolicy(
                threshold=rng.choice([0.2, 0.5, 0.7, 0.9]),
                persistence_s=rng.choice([0.5, 1.0, 2.0, 3.0]),
                clear_s=rng.choice([0.5, 1.0, 2.0, 5.0]),
                smoothing_s=rng.choice([1.0, 3.0, 5.0]),
                require_person=rng.random() < 0.7,
                realert_s=rng.choice([0.0, 0.0, 3.0, 10.0]),
                spike_threshold=rng.choice([0.0, 0.0, 0.8, 0.95]),
            )
            people = [{1: 1} if p else {} for p in present]
            slow = [a.decision_timestamp for a in anomaly.run_scene_alarm(scores, policy, people)]
            fast = anomaly.fast_alert_times(
                anomaly.smooth(scores, policy.smoothing_s), np.array(present), policy, raw=np.array(scores)
            )
            self.assertEqual(slow, fast, f"trial {trial}: {policy}")

    def test_spike_alerts_on_a_short_sharp_event(self):
        slow = anomaly.AlarmPolicy(0.5, 2.0, 3.0, 3.0, require_person=False)
        fast = anomaly.AlarmPolicy(0.5, 2.0, 3.0, 3.0, require_person=False, spike_threshold=0.9)
        scores = [0.1] * 5 + [0.95] * 2 + [0.1] * 5  # a 2 s act
        self.assertEqual(anomaly.run_scene_alarm(scores, slow), [])
        alerts = anomaly.run_scene_alarm(scores, fast)
        self.assertEqual([a.decision_timestamp for a in alerts], [6.0])

    def test_policy_validation(self):
        with self.assertRaises(ValueError):
            anomaly.AlarmPolicy(threshold=1.5)
        policy = anomaly.AlarmPolicy.from_dict({"threshold": 0.3, "unknown": 1})
        self.assertEqual(policy.threshold, 0.3)


class HelpersTest(unittest.TestCase):
    def test_people_per_second(self):
        frames = [
            Frame(0.0, (person(1),)),
            Frame(0.5, (person(1), person(2))),
            Frame(1.2, (person(2), Observation(9, "item", (0.3, 0.3, 0.4, 0.4)))),
        ]
        buckets = anomaly.people_per_second(frames, 3)
        self.assertEqual(buckets, [{1: 2, 2: 1}, {2: 1}, {}])

    def test_roc_auc(self):
        self.assertEqual(anomaly.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(anomaly.roc_auc([0, 1], [0.5, 0.5]), 0.5)
        self.assertIsNone(anomaly.roc_auc([1, 1], [0.1, 0.2]))


@unittest.skipIf(torch is None, "torch not installed")
class ModelTest(unittest.TestCase):
    def test_scorer_is_causal(self):
        torch.manual_seed(0)
        model = anomaly.build_model(dim=16, hidden=8).eval()
        x = torch.randn(1, 40, 16)
        with torch.no_grad():
            full = model(x)
            prefix = model(x[:, :25])
        self.assertTrue(torch.allclose(full[:, :25], prefix, atol=1e-5))

    def test_per_source_norm_ignores_source_scale(self):
        """With groups, scaling one feature source (e.g. S3D, norm ~15) changes nothing."""
        torch.manual_seed(0)
        model = anomaly.build_model(dim=12, hidden=8, groups=[4, 8]).eval()
        x = torch.randn(1, 20, 12)
        scaled = x.clone()
        scaled[..., 4:] *= 15.0
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(x), model(scaled), atol=1e-4))
        with self.assertRaises(ValueError):
            anomaly.build_model(dim=12, groups=[4, 4])

    def test_topk_mean_respects_mask(self):
        values = torch.tensor([[1.0, 5.0, 3.0, 100.0]])
        mask = torch.tensor([[True, True, True, False]])
        self.assertAlmostEqual(anomaly.topk_mean(values, mask, fraction=0.5).item(), 4.0)

    def test_mil_training_separates_bags(self):
        torch.manual_seed(0)
        dim, length = 8, 30
        normal = torch.randn(8, length, dim) * 0.1
        theft = torch.randn(8, length, dim) * 0.1
        theft[:, 10:14, 0] += 3.0  # a short anomalous segment inside each theft video
        x = torch.cat([theft, normal])
        mask = torch.ones(16, length, dtype=torch.bool)
        labels = torch.tensor([1.0] * 8 + [0.0] * 8)
        model = anomaly.build_model(dim=dim, hidden=16, dropout=0.0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        for _ in range(150):
            loss = anomaly.mil_loss(model(x), mask, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            scores = torch.sigmoid(model(x))
        self.assertGreater(scores[:8, 10:14].mean().item(), 0.7)
        self.assertLess(scores[8:].mean().item(), 0.3)
        self.assertLess(scores[:8, :8].mean().item(), 0.5)

    def test_save_load_round_trip(self):
        import tempfile
        from pathlib import Path

        model = anomaly.build_model(dim=8, hidden=4)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            anomaly.save(path, model, {"policy": {"threshold": 0.42}})
            loaded, checkpoint = anomaly.load(path)
            self.assertEqual(checkpoint["policy"]["threshold"], 0.42)
            features = torch.randn(12, 8).numpy()
            model.eval()
            self.assertEqual(anomaly.score_features(loaded, features).shape, (12,))


@unittest.skipIf(torch is None, "torch not installed")
class EnsembleTest(unittest.TestCase):
    def test_ensemble_scores_are_member_mean(self):
        import json
        import tempfile
        from pathlib import Path

        import numpy as np

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            members = []
            for k in range(3):
                torch.manual_seed(k)
                run = folder / f"fold{k}"
                run.mkdir()
                anomaly.save(run / "model.pt", anomaly.build_model(dim=8, hidden=4), {"policy": {}})
                members.append(run)
            ensemble = folder / "ensemble"
            ensemble.mkdir()
            (ensemble / "ensemble.json").write_text(json.dumps({
                "members": [str(m) for m in members],
                "policy": {"threshold": 0.7, "realert_s": 20.0},
            }))
            features = np.random.default_rng(0).normal(size=(15, 8)).astype(np.float32)
            scorer = anomaly.SceneScorer(ensemble)
            expected = np.mean([anomaly.SceneScorer(m).scores(features) for m in members], axis=0)
            np.testing.assert_allclose(scorer.scores(features), expected, atol=1e-6)
            self.assertEqual(scorer.policy.threshold, 0.7)
            self.assertEqual(scorer.policy.realert_s, 20.0)


class FakeEncoder:
    """Deterministic 8-D 'embedding' from mean colour, so no CLIP download."""

    def encode(self, frames_rgb):
        import numpy as np

        means = frames_rgb.reshape(len(frames_rgb), -1, 3).mean(1) / 255.0
        vectors = np.concatenate([means, means ** 2, means[:, :2] * 0.5], axis=1)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@unittest.skipIf(torch is None, "torch not installed")
class StreamingTest(unittest.TestCase):
    def test_streaming_matches_offline(self):
        import tempfile
        from pathlib import Path

        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            video = folder / "clip.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
            rng = np.random.default_rng(0)
            for index in range(95):  # 9.5 s at 10 FPS
                writer.write(np.full((48, 64, 3), rng.integers(0, 255, 3), dtype=np.uint8))
            writer.release()

            torch.manual_seed(0)
            model = anomaly.build_model(dim=8, hidden=8)
            run = folder / "run"
            run.mkdir()
            anomaly.save(run / "model.pt", model, {
                "policy": {"threshold": 0.01, "persistence_s": 1.0, "require_person": False},
                "sample_fps": 4.0,
            })
            features, info = anomaly.extract_video_features(video, FakeEncoder(), sample_fps=4.0)
            offline = anomaly.SceneScorer(run).scores(features)

            scene = anomaly.StreamingScene(run, encoder=FakeEncoder())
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
            self.assertEqual(len(streamed), len(offline))
            np.testing.assert_allclose(streamed, offline, atol=1e-4)



class WriteJsonTest(unittest.TestCase):
    def test_write_json_handles_paths_in_lists(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "m.json"
            anomaly.write_json(target, {"features": [Path("a") / "b", Path("c")]})
            self.assertEqual(len(json.loads(target.read_text())["features"]), 2)


if __name__ == "__main__":
    unittest.main()
