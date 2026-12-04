import unittest

from watchdog_cctv import significance


def clip(clip_id, category, alerts, windows=(), hours=0.1):
    group = "normal" if category == "Normal" else "theft"
    return {"clip_id": clip_id, "category": category, "group": group, "hours": hours, "alert_times": list(alerts),
            "events": [{"start": a, "end": b, "detected": None} for a, b in windows]}


def report(*clips):
    return {"tolerance_seconds": 2.0, "per_clip": list(clips)}


class OutcomeTest(unittest.TestCase):
    def test_rescored_strict_and_early(self):
        r = report(clip("s1", "Stealing", [70.0, 200.0], [(100, 120)]))
        strict = significance.clip_outcomes(r, early=0.0)["s1"]
        early = significance.clip_outcomes(r, early=30.0)["s1"]
        self.assertEqual(strict["detected"], [False])
        self.assertEqual(strict["stray"], 2)
        self.assertEqual(early["detected"], [True])  # 70 s is within 30 s before 100 s
        self.assertEqual(early["stray"], 1)

    def test_by_category(self):
        r = report(clip("s1", "Stealing", [101], [(100, 120)]), clip("p1", "Shoplifting", [], [(5, 9), (30, 40)]),
                   clip("n1", "Normal", [3]))
        self.assertEqual(significance.by_category(significance.clip_outcomes(r)),
                         {"Stealing": "1/1", "Shoplifting": "0/2"})


class BootstrapTest(unittest.TestCase):
    def setUp(self):
        thefts = [clip(f"t{i}", "Burglary", [10.0] if i < 6 else [], [(9, 12)]) for i in range(10)]
        normals = [clip(f"n{i}", "Normal", [5.0] if i == 0 else []) for i in range(10)]
        self.a = report(*thefts, *normals)
        better = [clip(f"t{i}", "Burglary", [10.0] if i < 9 else [], [(9, 12)]) for i in range(10)]
        self.b = report(*better, *normals)

    def test_identical_reports_have_zero_difference(self):
        a = significance.clip_outcomes(self.a)
        result = significance.paired_bootstrap(a, a, n=200)
        for metric in result["metrics"].values():
            self.assertEqual(metric["diff"], 0.0)
            self.assertEqual(metric["diff_interval"], [0.0, 0.0])

    def test_point_values_and_direction(self):
        result = significance.compare(self.a, self.b, n=500)
        windows = result["bootstrap"]["metrics"]["windows"]
        self.assertEqual((windows["a"], windows["b"], windows["diff"]), (6.0, 9.0, 3.0))
        self.assertGreaterEqual(windows["diff_interval"][0], 0.0)  # b never catches fewer here
        self.assertEqual(windows["p_b_better"] > 0.9, True)
        fa = result["bootstrap"]["metrics"]["normal_fa_per_hour"]
        self.assertAlmostEqual(fa["a"], 1.0)  # 1 alert in 1.0 h
        self.assertEqual(result["mcnemar"], {"only_a": 0, "only_b": 3, "p": 0.25})

    def test_same_seed_same_result(self):
        a, b = significance.clip_outcomes(self.a), significance.clip_outcomes(self.b)
        self.assertEqual(significance.paired_bootstrap(a, b, n=100, seed=3),
                         significance.paired_bootstrap(a, b, n=100, seed=3))

    def test_mismatched_windows_rejected(self):
        other = report(clip("t0", "Burglary", [], [(9, 12), (20, 30)]))
        with self.assertRaises(ValueError):
            significance.mcnemar(significance.clip_outcomes(self.a), significance.clip_outcomes(other))

    def test_mcnemar_exact_p(self):
        a = significance.clip_outcomes(report(*[clip(f"t{i}", "Robbery", [10.0] if i < 1 else [], [(9, 12)])
                                                for i in range(10)]))
        b = significance.clip_outcomes(report(*[clip(f"t{i}", "Robbery", [10.0] if i >= 1 else [], [(9, 12)])
                                                for i in range(10)]))
        m = significance.mcnemar(a, b)
        self.assertEqual((m["only_a"], m["only_b"]), (1, 9))
        self.assertAlmostEqual(m["p"], 2 * 11 / 1024)  # 2 * P(X <= 1), X ~ Bin(10, 1/2)


if __name__ == "__main__":
    unittest.main()
