"""How sure is a difference between two UCF-Crime evaluation reports?

The UCF test split has only 52 theft windows in 44 videos, so a model that
catches 26 instead of 23 may or may not be better. This module answers that
from two evaluate_ucf.py reports of the same test videos:

* ``clip_outcomes`` re-scores every clip from its raw alert times, so a
  report written with --early-warning can still be counted strictly and vice
  versa (the stored ``detected`` flags depend on how the report was scored).
* ``paired_bootstrap`` resamples whole videos with replacement, within each
  category (Stealing, Shoplifting, Robbery, Burglary, Normal), and applies the
  same resample to both reports. It gives 95% intervals for each model and for
  the difference: windows detected (out of the original window count), Normal
  false alerts per hour, and stray alerts in theft videos (scaled to the
  original theft-video hours).
* ``mcnemar`` is an exact test on the windows only one of the two models
  catches.

Videos are the resampling unit because alerts within one video are not
independent. Standard library only.

Reading the result: treat a difference as established only when the
bootstrap interval excludes 0 *and* McNemar p < 0.05. With few discordant
windows (e.g. 5 vs 0) every resample moves the same way, so the bootstrap
interval alone is too narrow. Neither test covers training randomness: the
five fold models of one recipe differ from each other by up to 6 windows.
"""

from __future__ import annotations

import math
import random

from .evaluation import score_alerts

CATEGORY_ORDER = ("Stealing", "Shoplifting", "Robbery", "Burglary", "Normal")


def clip_outcomes(report, early=0.0, tolerance=None):
    """{clip_id: outcome} re-scored from alert times.

    outcome: category, group, hours, detected (one bool per window, in window
    order), stray (alerts matching no window), alerts (all alerts).
    """
    tolerance = report.get("tolerance_seconds", 2.0) if tolerance is None else tolerance
    out = {}
    for clip in report["per_clip"]:
        windows = [(e["start"], e["end"]) for e in clip["events"]]
        events, stray = score_alerts(clip["alert_times"], windows, tolerance, early)
        out[clip["clip_id"]] = {
            "category": clip["category"],
            "group": clip["group"],
            "hours": clip["hours"],
            "detected": [e["detected"] for e in events],
            "stray": len(stray),
            "alerts": len(clip["alert_times"]),
        }
    return out


def _aligned(a, b):
    shared = sorted(set(a) & set(b))
    missing = sorted(set(a) ^ set(b))
    for clip in shared:
        if len(a[clip]["detected"]) != len(b[clip]["detected"]):
            raise ValueError(f"{clip}: the reports disagree on the number of windows")
    return shared, missing


def totals(outcomes, clips):
    """Windows, detected, Normal false alerts / hours, theft-video stray / hours."""
    t = {"windows": 0, "detected": 0, "normal_alerts": 0, "normal_hours": 0.0, "stray": 0, "theft_hours": 0.0}
    for clip in clips:
        o = outcomes[clip]
        if o["group"] == "normal":
            t["normal_alerts"] += o["alerts"]
            t["normal_hours"] += o["hours"]
        else:
            t["windows"] += len(o["detected"])
            t["detected"] += sum(o["detected"])
            t["stray"] += o["stray"]
            t["theft_hours"] += o["hours"]
    return t


def _metrics(t, windows_ref, theft_hours_ref):
    return {
        "windows": t["detected"] / t["windows"] * windows_ref if t["windows"] else float("nan"),
        "normal_fa_per_hour": t["normal_alerts"] / t["normal_hours"] if t["normal_hours"] else float("nan"),
        "stray": t["stray"] / t["theft_hours"] * theft_hours_ref if t["theft_hours"] else float("nan"),
    }


def _interval(values, level=0.95):
    ordered = sorted(v for v in values if not math.isnan(v))
    if not ordered:
        return [float("nan"), float("nan")]
    lo = ordered[int(math.floor((1 - level) / 2 * (len(ordered) - 1)))]
    hi = ordered[int(math.ceil((1 + level) / 2 * (len(ordered) - 1)))]
    return [lo, hi]


def paired_bootstrap(a, b, n=10000, seed=0, level=0.95):
    """a, b: clip_outcomes of two reports. Returns point values, intervals and
    P(b better than a) per metric (more windows; fewer false and stray alerts)."""
    clips, missing = _aligned(a, b)
    strata = {}
    for clip in clips:
        strata.setdefault(a[clip]["category"], []).append(clip)
    ta, tb = totals(a, clips), totals(b, clips)
    ref_windows, ref_hours = ta["windows"], ta["theft_hours"]
    point_a, point_b = _metrics(ta, ref_windows, ref_hours), _metrics(tb, ref_windows, ref_hours)
    rng = random.Random(seed)
    samples = {"a": {k: [] for k in point_a}, "b": {k: [] for k in point_a}, "diff": {k: [] for k in point_a}}
    for _ in range(n):
        drawn = []
        for group in strata.values():
            drawn += rng.choices(group, k=len(group))
        ma = _metrics(totals(a, drawn), ref_windows, ref_hours)
        mb = _metrics(totals(b, drawn), ref_windows, ref_hours)
        for k in ma:
            samples["a"][k].append(ma[k])
            samples["b"][k].append(mb[k])
            samples["diff"][k].append(mb[k] - ma[k])
    better = {"windows": lambda d: d > 0, "normal_fa_per_hour": lambda d: d < 0, "stray": lambda d: d < 0}
    result = {"clips": len(clips), "clips_not_in_both": missing, "resamples": n, "level": level, "metrics": {}}
    for k in point_a:
        diffs = [d for d in samples["diff"][k] if not math.isnan(d)]
        result["metrics"][k] = {
            "a": point_a[k], "b": point_b[k], "diff": point_b[k] - point_a[k],
            "a_interval": _interval(samples["a"][k], level),
            "b_interval": _interval(samples["b"][k], level),
            "diff_interval": _interval(diffs, level),
            "p_b_better": sum(better[k](d) for d in diffs) / len(diffs) if diffs else float("nan"),
        }
    return result


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired windows: only_a, only_b, p."""
    clips, _ = _aligned(a, b)
    only_a = only_b = 0
    for clip in clips:
        for x, y in zip(a[clip]["detected"], b[clip]["detected"]):
            only_a += x and not y
            only_b += y and not x
    n = only_a + only_b
    if n == 0:
        return {"only_a": 0, "only_b": 0, "p": 1.0}
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return {"only_a": only_a, "only_b": only_b, "p": min(1.0, 2 * tail)}


def by_category(outcomes):
    """{category: 'detected/windows'} for theft categories."""
    out = {}
    for o in outcomes.values():
        if o["group"] == "theft":
            hit, total = out.get(o["category"], (0, 0))
            out[o["category"]] = (hit + sum(o["detected"]), total + len(o["detected"]))
    return {c: f"{h}/{t}" for c, (h, t) in sorted(out.items(), key=lambda kv: CATEGORY_ORDER.index(kv[0])
                                                    if kv[0] in CATEGORY_ORDER else 99)}


def compare(report_a, report_b, early=0.0, n=10000, seed=0):
    """Everything the comparison table needs, for one way of counting."""
    a, b = clip_outcomes(report_a, early), clip_outcomes(report_b, early)
    return {
        "early_warning_seconds": early,
        "bootstrap": paired_bootstrap(a, b, n, seed),
        "mcnemar": mcnemar(a, b),
        "by_category": {"a": by_category(a), "b": by_category(b)},
    }


def format_interval(values, digits=1):
    return f"[{values[0]:.{digits}f}, {values[1]:.{digits}f}]"
