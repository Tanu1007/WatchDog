"""Round 3 of the scene-alarm improvements: shoplifting and short thefts. Resumable.

Starting point: the default model (global CLIP + person crops, 13 s memory,
runs/exp/person). Experiments:

  person_spike  same model; the timing search also tries the spike path
                (one raw second far above threshold alerts at once)
  bal           theft videos sampled category-uniformly in training
                (29 Shoplifting vs 145 Robbery training videos)
  topk32        MIL focuses on the top 1/32 of each video (short acts)
  bal_topk32    both
  pm_norm       + S3D motion features with a LayerNorm per feature source
                (fixes the scale mismatch that sank motion in round 2),
                using the best of the training settings above

Same honest protocol as before for every variant (5 folds on the train
split with 800 Normal videos, pooled out-of-fold calibration at <= 0.5
false alerts/h, 20 inner models, timing search with re-alert fixed at 30 s and
the spike path searched, nested CV over test videos, end-to-end evaluation).
Choices between models use only training data (held-out training theft
videos that alert, calibration.json); test numbers are reported, never used
to choose.

Usage:
    python scripts/run_round3.py --data C:/watchdog-data
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("plan1", REPO / "scripts" / "run_improvement_plan.py")
plan1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan1)
Plan, FOLDS = plan1.Plan, plan1.FOLDS


def experiment(plan, name, runs, features, train_extra=(), suffix="spike"):
    report = plan.data / "eval" / f"exp3_{name}_both.json"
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
    if not (runs / f"tuning_{suffix}" / "tuning.json").exists():
        plan.run(f"{name} tune", ["scripts/tune_scene_alarm.py", "--data", plan.data, "--features", *features,
                                  "--predictions", plan.tracks, "--runs-root", runs, "--fix", "realert_s=30",
                                  "--spike", "--output", runs / f"tuning_{suffix}",
                                  "--ensemble-dir", runs / f"ensemble_{suffix}"], f"{name}_tune.log")
    plan.run(f"{name} evaluate", ["scripts/evaluate_ucf.py", "--data", plan.data, "--predictions", plan.tracks,
                                  "--config", REPO / "configs" / "rules_virat_moderate.json",
                                  "--anomaly", runs / f"ensemble_{suffix}", "--features", *features,
                                  "--alarms", "both", "--report", report], f"{name}_eval.log")
    plan.mark(f"exp_{name}", "done")
    return report


def row(name, runs, features, extra, report, suffix="spike"):
    tuning = json.loads((runs / f"tuning_{suffix}" / "tuning.json").read_text())
    evaluation = json.loads(report.read_text())
    cv = tuning["nested_cv"]["ensemble"]
    deployed_policy = tuning["deployment"]["ensemble"]["policy"]
    return {
        "experiment": name,
        "features": [Path(f).name for f in features],
        "train_options": list(extra),
        "train_heldout_theft_recall": round(Plan.train_recall(runs), 4),
        "cv_windows_mean_sd": cv["windows_detected_mean_sd"],
        "cv_normal_false_alerts_6h": cv["normal_false_alerts_mean_sd"][0],
        "cv_theft_video_stray": cv["theft_video_false_alerts_mean_sd"][0],
        "deployed_policy": deployed_policy,
        "deployed_windows": evaluation["theft"]["windows_detected"],
        "deployed_normal_false_alerts": evaluation["normal"]["false_alerts"],
        "deployed_normal_fa_per_hour": evaluation["normal"]["false_alerts_per_hour"],
        "deployed_theft_video_stray": evaluation["theft"]["false_alerts"],
        "deployed_by_category": {c: f"{v['windows_detected']}/{v['windows']}"
                                 for c, v in evaluation["by_category"].items() if "windows" in v},
        "second_auc": evaluation["second_auc"],
        "ensemble": str(runs / f"ensemble_{suffix}"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    plan = Plan(args.data, args.data / "runs" / "exp3")
    plan.tracks = args.data / "tracks" / "ucf_crime_yolo11m_640_botsort"
    lock = plan.root / "plan.lock"
    if lock.exists():
        pid = lock.read_text().strip()
        listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        if pid and pid in listed:
            print(f"another run is active (pid {pid}); exiting")
            return 0
    lock.write_text(str(os.getpid()))
    plan.mark("state", "running")
    plan.mark("pid", os.getpid())

    feats = args.data / "features"
    clip, person, motion = feats / "ucf_clip_b16", feats / "ucf_person_b16", feats / "ucf_motion_s3d"
    base = [clip, person]
    rows = []
    try:
        report = experiment(plan, "person_spike", args.data / "runs" / "exp" / "person", base)
        rows.append(row("person_spike", args.data / "runs" / "exp" / "person", base, [], report))

        options = {
            "bal": ["--balance-categories"],
            "topk32": ["--topk-fraction", "0.03125"],
            "bal_topk32": ["--balance-categories", "--topk-fraction", "0.03125"],
        }
        for name, extra in options.items():
            report = experiment(plan, name, plan.root / name, base, extra)
            rows.append(row(name, plan.root / name, base, extra, report))

        # training-only choice of the sampling / top-k setting for the motion variant
        recall = {r["experiment"]: r["train_heldout_theft_recall"] for r in rows}
        best = max(["person_spike", *options], key=lambda n: (recall[n], -len(options.get(n, []))))
        extra = options.get(best, [])
        plan.mark("round3_training_choice", {"choice": best, "train_recall": recall})
        report = experiment(plan, "pm_norm", plan.root / "pm_norm", [clip, person, motion],
                            ["--per-source-norm", *extra])
        rows.append(row("pm_norm", plan.root / "pm_norm", [clip, person, motion],
                        ["--per-source-norm", *extra], report))

        (plan.root / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
        winner = max(rows, key=lambda r: (r["train_heldout_theft_recall"], -len(r["features"]),
                                          -len(r["train_options"])))
        plan.mark("recommended", {"experiment": winner["experiment"], "by": "training held-out theft recall",
                                  "ensemble": winner["ensemble"]})
        plan.mark("state", "done")
        plan.log(f"ROUND3_DONE; recommended {winner['experiment']}")
        return 0
    except Exception as error:
        plan.mark("state", f"failed: {error}")
        plan.log(f"ROUND3_FAILED: {error}")
        (plan.root / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
        return 1
    finally:
        if lock.exists() and lock.read_text().strip() == str(os.getpid()):
            lock.unlink()


if __name__ == "__main__":
    sys.exit(main())
