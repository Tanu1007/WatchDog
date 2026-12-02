"""Round 4: extra shoplifting footage (Zenodo 10149996). Resumable, checkpointed.

Stages (each one writes a checkpoint and is skipped when it is already done,
so the job can be stopped or the machine shut down at any point and simply
started again; a lock file stops two copies running at once):

  1 prepare   normalize the external clips to UCF format (320x240 letterbox,
              30 fps, mp4v), drop exact duplicates -> zenodo_shoplifting_splits.csv
  2 features  global CLIP + person-crop features for the external clips, into
              the same feature folders as UCF (clip ids start with zen_)
  3 overlap   drop external clips that match any UCF *test* second
              (CLIP cosine >= 0.95), so the test set cannot leak into training
  4 ext       current default model recipe + the external clips on the
              training side of every fold
  5 ext_bal   same, theft videos sampled category-uniformly
  6 summary   comparison with the current default (exp3 person_spike rows),
              including Shoplifting-only training recall

Protocol unchanged from rounds 1-3: UCF folds, held-out videos and the pooled
calibration on UCF training Normal video (<= 0.5 false alerts/h) are exactly
the same; external clips are never held out, calibrated on or tested on.
Choice between models uses training data only. UCF test numbers are reported,
never used to choose.

Progress: <data>/runs/exp4/status.json and plan.log.

Usage:
    python scripts/run_shoplift_plan.py --data C:/watchdog-data
"""

import argparse
import csv
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from watchdog_cctv import anomaly  # noqa: E402

spec = importlib.util.spec_from_file_location("plan1", REPO / "scripts" / "run_improvement_plan.py")
plan1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan1)
spec3 = importlib.util.spec_from_file_location("plan3", REPO / "scripts" / "run_round3.py")
plan3 = importlib.util.module_from_spec(spec3)
spec3.loader.exec_module(plan3)
Plan, FOLDS = plan1.Plan, plan1.FOLDS

NAME = "zenodo_shoplifting"


def checkpoint(plan, key):
    return (plan.root / "checkpoints" / f"{key}.done").exists()


def finish(plan, key):
    folder = plan.root / "checkpoints"
    folder.mkdir(exist_ok=True)
    (folder / f"{key}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    plan.mark(f"stage_{key}", "done")


def experiment(plan, name, runs, features, train_extra, prefix="exp4"):
    report = plan.data / "eval" / f"{prefix}_{name}_both.json"
    if report.exists():
        return report
    plan.mark(f"exp_{name}", "running")
    common = ["--data", plan.data, "--features", *features, "--dilations", "1", "2", *train_extra]
    for k in range(FOLDS):
        if not (runs / f"fold{k}" / "held_out_scores.npz").exists():
            plan.run(f"{name} fold{k}", ["scripts/train_anomaly.py", *common,
                                         "--output", runs / f"fold{k}", "--fold", k], f"{name}_train.log")
    if not (runs / "calibration.json").exists():
        plan.run(f"{name} calibrate", ["scripts/calibrate_anomaly.py", "--runs",
                                       *[runs / f"fold{k}" for k in range(FOLDS)]], f"{name}_train.log")
    for k in range(FOLDS):
        for j in range(FOLDS):
            if k != j and not (runs / "inner" / f"k{k}_x{j}" / "held_out_scores.npz").exists():
                plan.run(f"{name} inner k{k} x{j}", ["scripts/train_anomaly.py", *common,
                                                     "--output", runs / "inner" / f"k{k}_x{j}",
                                                     "--fold", k, "--exclude-fold", j, "--seed", 10 * k + j],
                         f"{name}_inner.log")
    if not (runs / "tuning_spike" / "tuning.json").exists():
        plan.run(f"{name} tune", ["scripts/tune_scene_alarm.py", "--data", plan.data, "--features", *features,
                                  "--predictions", plan.tracks, "--runs-root", runs, "--fix", "realert_s=30",
                                  "--spike", "--output", runs / "tuning_spike",
                                  "--ensemble-dir", runs / "ensemble_spike"], f"{name}_tune.log")
    plan.run(f"{name} evaluate", ["scripts/evaluate_ucf.py", "--data", plan.data, "--predictions", plan.tracks,
                                  "--config", REPO / "configs" / "rules_virat_moderate.json",
                                  "--anomaly", runs / "ensemble_spike", "--features", *features,
                                  "--alarms", "both", "--report", report], f"{name}_eval.log")
    plan.mark(f"exp_{name}", "done")
    return report


def category_recall(runs):
    """Training-only: held-out UCF training theft videos that alert at the pooled threshold, per category."""
    calibration = json.loads((runs / "calibration.json").read_text())
    threshold = calibration["chosen"]["threshold"]
    import torch

    policy = anomaly.AlarmPolicy(**torch.load(runs / "fold0" / "model.pt", map_location="cpu",
                                              weights_only=False)["policy"])
    policy = replace(policy, threshold=threshold, require_person=False)
    counts = {}
    for k in range(FOLDS):
        scores = np.load(runs / f"fold{k}" / "held_out_scores.npz")
        for key in scores.files:
            clip_id, label = key.rsplit("|", 1)
            if label != "1":
                continue
            category = re.match(r"[A-Za-z]+", clip_id).group(0)
            alerted = bool(anomaly.fast_alert_times(anomaly.smooth(scores[key], policy.smoothing_s), None, policy))
            hit, total = counts.get(category, (0, 0))
            counts[category] = (hit + alerted, total + 1)
    return {c: f"{h}/{t}" for c, (h, t) in sorted(counts.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    plan = Plan(args.data, args.data / "runs" / "exp4")
    plan.tracks = args.data / "tracks" / "ucf_crime_yolo11m_640_botsort"
    lock = plan.root / "plan.lock"
    if plan.status.get("state") == "paused":
        print("paused; set state to anything else in status.json to resume")
        return 0
    if lock.exists():
        pid = lock.read_text().strip()
        listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        if pid and pid in listed:
            print(f"another run is active (pid {pid}); exiting")
            return 0
    if plan.status.get("state") == "done":
        print("already done")
        return 0
    lock.write_text(str(os.getpid()))
    plan.mark("state", "running")
    plan.mark("pid", os.getpid())
    plan.log("round 4 (extra shoplifting footage) started or resumed")

    feats = args.data / "features"
    clip, person = feats / "ucf_clip_b16", feats / "ucf_person_b16"
    base = [clip, person]
    raw = args.data / "raw" / NAME
    manifest = args.data / f"{NAME}_splits.csv"
    overlap = args.data / f"{NAME}_overlap.json"
    exclude = args.data / f"{NAME}_overlap_exclude.json"
    rows = []
    try:
        if not checkpoint(plan, "prepare"):
            plan.mark("stage_prepare", "running")
            plan.run("prepare", ["scripts/prepare_extra_videos.py", "--data", args.data, "--name", NAME,
                                 "--input", f"Shoplifting={raw / 'x_shoplifting' / 'shoplifting'}",
                                 "--input", f"Normal={raw / 'x_normal' / 'normal'}"], "prepare.log")
            finish(plan, "prepare")
        for kind, folder in (("clip", clip), ("person", person)):
            if not checkpoint(plan, f"features_{kind}"):
                plan.mark(f"stage_features_{kind}", "running")
                extra = ["--detector", args.data / "weights" / "yolo11n.pt"] if kind == "person" else []
                plan.run(f"features {kind}", ["scripts/extract_ucf_features.py", "--data", args.data,
                                              "--manifest", manifest, "--dataset", NAME, "--splits", "train",
                                              "--categories", "Shoplifting", "Normal", "--kind", kind,
                                              "--output", folder, "--workers", 4, *extra], f"features_{kind}.log")
                finish(plan, f"features_{kind}")
        if not checkpoint(plan, "overlap"):
            plan.mark("stage_overlap", "running")
            plan.run("overlap check", ["scripts/check_extra_overlap.py", "--data", args.data, "--manifest", manifest,
                                       "--features", clip, "--output", overlap], "overlap.log")
            finish(plan, "overlap")

        extra_args = ["--extra-train", manifest, "--extra-exclude", exclude]
        options = {"ext": extra_args, "ext_bal": [*extra_args, "--balance-categories"]}

        current = args.data / "runs" / "exp" / "person"
        current_report = args.data / "eval" / "exp3_person_spike_both.json"
        baseline = plan3.row("current (person)", current, base, [], current_report)
        baseline["train_recall_by_category"] = category_recall(current)
        rows.append(baseline)
        for name, extra in options.items():
            report = experiment(plan, name, plan.root / name, base, extra)
            row = plan3.row(name, plan.root / name, base, extra, report)
            row["train_options"] = [Path(x).name if isinstance(x, Path) else x for x in extra]
            row["train_recall_by_category"] = category_recall(plan.root / name)
            rows.append(row)
            (plan.root / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")

        def shop(r):
            hit, total = r["train_recall_by_category"].get("Shoplifting", "0/1").split("/")
            return int(hit) / int(total)

        winner = max(rows, key=lambda r: (r["train_heldout_theft_recall"], shop(r)))
        plan.mark("recommended", {"experiment": winner["experiment"],
                                  "by": "training held-out theft recall, then Shoplifting training recall",
                                  "ensemble": winner["ensemble"]})
        (plan.root / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
        plan.mark("state", "done")
        plan.log(f"ROUND4_DONE; recommended {winner['experiment']}")
        return 0
    except Exception as error:
        plan.mark("state", f"failed: {error}")
        plan.log(f"ROUND4_FAILED: {error}")
        return 1
    finally:
        if lock.exists() and lock.read_text().strip() == str(os.getpid()):
            lock.unlink()


if __name__ == "__main__":
    sys.exit(main())
