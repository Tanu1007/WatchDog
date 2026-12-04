"""Tune the scene alarm's timing policy and compare single models vs the fold ensemble.

Two kinds of settings, two kinds of data:

* Thresholds come only from UCF-Crime *training* Normal video. For every
  candidate timing policy, the threshold is the lowest one (scanning down
  from the top) whose false-alert rate on out-of-fold training Normal video
  stays <= --target-fa-per-hour. Single models use each fold run's held-out
  scores; the ensemble uses inner models (train_anomaly.py --exclude-fold), so
  every training video is scored by an ensemble that never trained on it.
* Timing settings (persistence, clear interval, smoothing, re-alerting) can
  only be judged against labelled theft times, which exist only for the test
  split. They are chosen by nested cross-validation over test videos: choose
  on one half (stratified by category), score the other half, swap, and repeat
  for --repeats random splits. The reported numbers never use a policy chosen
  on the same videos. The deployment policy (chosen on all test videos) is
  written separately and its test numbers are optimistic by construction.

Writes <output>/tuning.json and <output>/ensemble/ensemble.json.

Usage:
    python scripts/tune_scene_alarm.py --data C:/watchdog-data
        --features C:/watchdog-data/features/ucf_clip_b16
        --predictions C:/watchdog-data/tracks/ucf_crime_yolo11m_640_botsort
        --runs-root C:/watchdog-data/runs/anomaly
"""

import argparse
import csv
import itertools
import json
import random
import statistics
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from watchdog_cctv import anomaly, evaluation
from watchdog_cctv.pipeline import read_tracks

THEFT = anomaly.THEFT_CATEGORIES
THRESHOLDS = sorted(
    {round(float(1 / (1 + np.exp(-z))), 6) for z in np.arange(-3.0, 12.01, 0.05)}, reverse=True
)
GRID = {
    "persistence_s": [1.0, 2.0],
    "clear_s": [1.0, 2.0, 5.0],
    "smoothing_s": [1.0, 3.0],
    "realert_s": [0.0, 10.0, 30.0],
    # spike path: spike threshold = 1 - (1 - threshold) * ratio (0 = off); --spike adds 0.5, 0.25
    "spike_ratio": [0.0],
}
BASELINE = {"persistence_s": 2.0, "clear_s": 5.0, "smoothing_s": 3.0, "realert_s": 0.0, "spike_ratio": 0.0}


def spike_for(threshold, ratio):
    return round(1 - (1 - threshold) * ratio, 6) if ratio > 0 else 0.0


def load_oof(paths):
    """{clip: (label, scores)} from held_out_scores.npz files (one or many runs)."""
    out = {}
    for path in paths:
        with np.load(path) as payload:
            for key in payload.files:
                clip, label = key.rsplit("|", 1)
                out.setdefault(clip, (int(label), []))[1].append(payload[key])
    return {clip: (label, np.mean(arrays, axis=0)) for clip, (label, arrays) in out.items()}


def calibrate(normal_scores, policy, target, ratio=0.0):
    """Lowest threshold, scanning down from the top, with FA/h <= target.
    With a spike ratio the spike threshold moves with the threshold (spike_for)."""
    hours = sum(len(s) for s in normal_scores) / 3600
    smoothed = [anomaly.smooth(s, policy.smoothing_s) for s in normal_scores]
    ungated = replace(policy, require_person=False)
    chosen, rate = None, None
    for threshold in THRESHOLDS:
        p = replace(ungated, threshold=threshold, spike_threshold=spike_for(threshold, ratio))
        alerts = sum(len(anomaly.fast_alert_times(sm, None, p, raw=raw))
                     for sm, raw in zip(smoothed, normal_scores))
        if alerts / hours > target:
            break
        chosen, rate = threshold, alerts / hours
    if chosen is None:
        chosen, rate = THRESHOLDS[0], float("nan")
    return chosen, rate


def clip_results(policy, test, scores, tolerance, early=0.0):
    """Per test clip: (windows detected, windows, false alerts, hours, is_normal)."""
    results = {}
    cache = {}
    for clip, info in test.items():
        key = (clip, policy.smoothing_s)
        if key not in cache:
            cache[key] = anomaly.smooth(scores[clip], policy.smoothing_s)
        times = anomaly.fast_alert_times(cache[key], info["present"], policy, raw=scores[clip])
        events, false_times = evaluation.score_alerts(times, info["windows"], tolerance, early)
        results[clip] = (
            sum(e["detected"] for e in events), len(events), len(false_times),
            info["hours"], info["category"] == "Normal",
        )
    return results


def summarize(results, clips):
    detected = sum(results[c][0] for c in clips)
    windows = sum(results[c][1] for c in clips)
    normal_fa = sum(results[c][2] for c in clips if results[c][4])
    normal_hours = sum(results[c][3] for c in clips if results[c][4])
    theft_fa = sum(results[c][2] for c in clips if not results[c][4])
    return {
        "windows_detected": detected,
        "windows": windows,
        "normal_false_alerts": normal_fa,
        "normal_hours": round(normal_hours, 3),
        "theft_video_false_alerts": theft_fa,
    }


def by_category(results, test):
    out = {}
    for category in [*THEFT, "Normal"]:
        clips = [c for c in test if test[c]["category"] == category]
        out[category] = summarize(results, clips)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", type=Path, nargs="+", required=True, help="same folders, same order as training")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True, help="holds fold0..4 and inner/k*_x*")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--target-fa-per-hour", type=float, default=0.5)
    parser.add_argument("--tolerance", type=float, default=2.0)
    parser.add_argument("--early-warning", type=float, default=0.0,
                        help="also count an alert up to this many seconds before a theft window as catching it")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="default: <runs-root>/tuning")
    parser.add_argument("--ensemble-dir", type=Path, help="default: <runs-root>/ensemble")
    parser.add_argument(
        "--fix", nargs="+", default=[], metavar="NAME=VALUE",
        help="pin grid settings, e.g. realert_s=30 (an operator choice); the rest are searched",
    )
    parser.add_argument("--spike", action="store_true", help="also search the spike path (ratios 0.5, 0.25)")
    parser.add_argument("--clips", type=Path, help="JSON list: only these test clips (e.g. the half not trained on)")
    args = parser.parse_args()
    only = set(json.loads(args.clips.read_text())) if args.clips else None
    if args.spike:
        GRID["spike_ratio"] = [0.0, 0.5, 0.25]
    for item in args.fix:
        name, value = item.split("=", 1)
        if name not in GRID:
            parser.error(f"--fix: unknown setting {name}; choose from {', '.join(GRID)}")
        GRID[name] = [float(value)]
    output = args.output or args.runs_root / "tuning"
    output.mkdir(parents=True, exist_ok=True)
    folds = [args.runs_root / f"fold{k}" for k in range(args.folds)]

    # --- out-of-fold training scores for threshold calibration ---------------
    oof_single = load_oof([f / "held_out_scores.npz" for f in folds])
    oof_ensemble = {}
    for k in range(args.folds):
        inner = [args.runs_root / "inner" / f"k{k}_x{j}" / "held_out_scores.npz" for j in range(args.folds) if j != k]
        oof_ensemble.update(load_oof(inner))
    if set(oof_ensemble) != set(oof_single):
        raise ValueError("inner-model held-out videos do not match the fold runs")
    normals = {
        "single": [s for label, s in oof_single.values() if label == 0],
        "ensemble": [s for label, s in oof_ensemble.values() if label == 0],
    }
    print(f"calibration: {len(normals['single'])} out-of-fold training Normal videos, "
          f"{sum(len(s) for s in normals['single']) / 3600:.1f} h", flush=True)

    # --- test videos: labels, person presence, scores ------------------------
    labels = json.loads((args.data / "annotations" / "ucf_crime_temporal.json").read_text(encoding="utf-8"))
    with (args.data / "splits.csv").open(encoding="utf-8") as source:
        rows = [r for r in csv.DictReader(source)
                if r["dataset"] == "ucf_crime" and r["split"] == "test" and r["category"] in (*THEFT, "Normal")
                and (only is None or r["clip_id"] in only)]
    scorers = [anomaly.SceneScorer(f) for f in folds]
    test, fold_scores = {}, [dict() for _ in folds]
    for row in rows:
        clip = row["clip_id"]
        features = anomaly.load_features(args.features, clip)
        per_model = [s.scores(features) for s in scorers]
        for k, s in enumerate(per_model):
            fold_scores[k][clip] = s
        frames = list(read_tracks(args.predictions / f"{clip}.tracks.jsonl"))
        people = anomaly.people_per_second(frames, len(features))
        label = labels[clip]
        test[clip] = {
            "category": row["category"],
            "windows": [(w["start_timestamp"], w["end_timestamp"]) for w in label["anomaly_windows"]],
            "hours": label["duration_seconds"] / 3600,
            "present": np.array([bool(p) for p in people]),
        }
    ensemble_scores = {clip: np.mean([fs[clip] for fs in fold_scores], axis=0) for clip in test}
    print(f"test: {len(test)} videos scored", flush=True)

    # --- candidate policies, each with its training-calibrated threshold -----
    keys = list(GRID)
    candidates = [dict(zip(keys, values)) for values in itertools.product(*GRID.values())]
    variants = {"single": [fold_scores[k] for k in range(args.folds)], "ensemble": [ensemble_scores]}
    table = {}  # (mode, index) -> {"policy", "train_fa", "results": [per-variant clip results]}
    for mode, score_sets in variants.items():
        for index, params in enumerate(candidates):
            settings = dict(params)
            ratio = settings.pop("spike_ratio", 0.0)
            policy = anomaly.AlarmPolicy(threshold=0.5, require_person=True, **settings)
            threshold, rate = calibrate(normals[mode], policy, args.target_fa_per_hour, ratio)
            policy = replace(policy, threshold=threshold, spike_threshold=spike_for(threshold, ratio))
            table[(mode, index)] = {
                "policy": policy,
                "train_fa_per_hour": round(rate, 3),
                "results": [clip_results(policy, test, s, args.tolerance, args.early_warning) for s in score_sets],
            }
        print(f"{mode}: {len(candidates)} policies calibrated and scored", flush=True)

    def score(mode, index, clips):
        """Mean over the mode's models of the summary on these clips."""
        summaries = [summarize(r, clips) for r in table[(mode, index)]["results"]]
        return {k: statistics.mean(s[k] for s in summaries) for k in summaries[0]}

    def choose(mode, clips):
        hours = sum(test[c]["hours"] for c in clips if test[c]["category"] == "Normal")
        best, best_key = None, None
        for index in range(len(candidates)):
            s = score(mode, index, clips)
            if s["normal_false_alerts"] > args.target_fa_per_hour * hours:
                continue
            key = (s["windows_detected"], -s["normal_false_alerts"], -s["theft_video_false_alerts"])
            if best_key is None or key > best_key:
                best, best_key = index, key
        return best

    # --- nested cross-validation over test videos ----------------------------
    rng = random.Random(args.seed)
    by_cat = {}
    for clip, info in test.items():
        by_cat.setdefault(info["category"], []).append(clip)
    baseline_index = candidates.index(BASELINE) if BASELINE in candidates else 0
    cv = {mode: [] for mode in variants}
    chosen_counts = {mode: {} for mode in variants}
    for repeat in range(args.repeats):
        halves = ([], [])
        for category in sorted(by_cat):
            clips = sorted(by_cat[category])
            rng.shuffle(clips)
            for i, clip in enumerate(clips):
                halves[i % 2].append(clip)
        for mode in variants:
            total = {}
            for a, b in ((0, 1), (1, 0)):
                index = choose(mode, halves[a])
                if index is None:
                    index = baseline_index
                chosen_counts[mode][index] = chosen_counts[mode].get(index, 0) + 1
                for k, v in score(mode, index, halves[b]).items():
                    total[k] = total.get(k, 0) + v
            cv[mode].append(total)

    def mean_sd(rows, key):
        values = [r[key] for r in rows]
        return round(statistics.mean(values), 2), round(statistics.pstdev(values), 2)

    all_clips = list(test)
    report = {
        "target_fa_per_hour": args.target_fa_per_hour,
        "grid": GRID,
        "fixed": args.fix,
        "early_warning_seconds": args.early_warning,
        "calibration_normal_hours": round(sum(len(s) for s in normals["single"]) / 3600, 3),
        "baseline": {},
        "nested_cv": {},
        "deployment": {},
        "all_policies": [],
    }
    for mode in variants:
        report["baseline"][mode] = {
            "policy": asdict(table[(mode, baseline_index)]["policy"]),
            "train_fa_per_hour": table[(mode, baseline_index)]["train_fa_per_hour"],
            "test": score(mode, baseline_index, all_clips),
            "by_model": [summarize(r, all_clips) for r in table[(mode, baseline_index)]["results"]],
        }
        report["nested_cv"][mode] = {
            "repeats": args.repeats,
            "windows_detected_mean_sd": mean_sd(cv[mode], "windows_detected"),
            "normal_false_alerts_mean_sd": mean_sd(cv[mode], "normal_false_alerts"),
            "theft_video_false_alerts_mean_sd": mean_sd(cv[mode], "theft_video_false_alerts"),
            "policies_chosen": {
                json.dumps(candidates[i]): n for i, n in sorted(chosen_counts[mode].items(), key=lambda x: -x[1])
            },
        }
        index = choose(mode, all_clips)
        if index is None:
            index = baseline_index
        entry = table[(mode, index)]
        report["deployment"][mode] = {
            "policy": asdict(entry["policy"]),
            "train_fa_per_hour": entry["train_fa_per_hour"],
            "test_optimistic": score(mode, index, all_clips),
            "test_by_category_optimistic": by_category(entry["results"][0], test) if mode == "ensemble" else None,
        }
        for i in range(len(candidates)):
            report["all_policies"].append({
                "mode": mode, **candidates[i],
                "threshold": table[(mode, i)]["policy"].threshold,
                "train_fa_per_hour": table[(mode, i)]["train_fa_per_hour"],
                **score(mode, i, all_clips),
            })

    ensemble_dir = args.ensemble_dir or args.runs_root / "ensemble"
    ensemble_dir.mkdir(parents=True, exist_ok=True)
    (ensemble_dir / "ensemble.json").write_text(json.dumps({
        "members": [str(f.resolve()) for f in folds],
        "policy": report["deployment"]["ensemble"]["policy"],
        "note": "mean of fold models; threshold calibrated on out-of-fold training Normal video "
                "(inner models); timing policy chosen on the UCF test split (see tuning.json)",
    }, indent=1) + "\n", encoding="utf-8")
    (output / "tuning.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("baseline", "nested_cv")}, indent=1, default=str))
    print(json.dumps({m: {k: v for k, v in d.items() if k != "test_by_category_optimistic"}
                      for m, d in report["deployment"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
