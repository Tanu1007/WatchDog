"""Calibrate one scene-alarm threshold on pooled out-of-fold scores.

Each train_anomaly.py fold run scores its own held-out training videos
(held_out_scores.npz). Pooling all folds gives every training Normal video one
out-of-fold score sequence, many more hours than a single fold, so the
false-alert rate is estimated far more reliably. The threshold is the lowest
one whose pooled Normal false-alert rate is at most --target-fa-per-hour
(without the person gate, which can only remove alerts). It is written into
every fold's model.pt (the original is kept as model_fold_threshold.pt).
Only the UCF-Crime train split is used.

Usage:
    python scripts/calibrate_anomaly.py --runs C:/watchdog-data/runs/anomaly/fold0 ... fold4
"""

import argparse
import json
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from watchdog_cctv import anomaly

THRESHOLDS = [round(float(1 / (1 + np.exp(-z))), 6) for z in np.arange(-3.0, 12.01, 0.05)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--target-fa-per-hour", type=float, default=0.5)
    parser.add_argument("--report", type=Path, help="default: <first run>/../calibration.json")
    args = parser.parse_args()

    normal, theft = [], []
    seen = set()
    for run in args.runs:
        with np.load(run / "held_out_scores.npz") as payload:
            for key in payload.files:
                clip, label = key.rsplit("|", 1)
                if clip in seen:
                    raise ValueError(f"{clip} is held out by more than one run; use disjoint folds")
                seen.add(clip)
                (theft if label == "1" else normal).append(payload[key])
    checkpoint = torch.load(args.runs[0] / "model.pt", map_location="cpu", weights_only=False)
    policy = anomaly.AlarmPolicy.from_dict(checkpoint["policy"])
    hours = sum(len(s) for s in normal) / 3600

    curve = []
    for threshold in THRESHOLDS:
        p = replace(policy, threshold=threshold, require_person=False)
        false_alerts = sum(len(anomaly.run_scene_alarm(s, p)) for s in normal)
        alerted = sum(bool(anomaly.run_scene_alarm(s, p)) for s in theft)
        curve.append({
            "threshold": threshold,
            "normal_false_alerts": false_alerts,
            "false_alerts_per_hour": round(false_alerts / hours, 3),
            "theft_videos_alerted": alerted,
            "theft_videos": len(theft),
        })
    chosen = next(c for c in curve if c["false_alerts_per_hour"] <= args.target_fa_per_hour)
    policy = replace(policy, threshold=chosen["threshold"])

    for run in args.runs:
        original = run / "model_fold_threshold.pt"
        if not original.exists():
            shutil.copy2(run / "model.pt", original)
        checkpoint = torch.load(original, map_location="cpu", weights_only=False)
        checkpoint["fold_policy"] = checkpoint["policy"]
        checkpoint["policy"] = asdict(policy)
        checkpoint["calibration"] = {"pooled_normal_hours": round(hours, 3), **chosen}
        torch.save(checkpoint, run / "model.pt")

    report = {
        "runs": [str(run) for run in args.runs],
        "target_fa_per_hour": args.target_fa_per_hour,
        "pooled_normal_videos": len(normal),
        "pooled_normal_hours": round(hours, 3),
        "pooled_theft_videos": len(theft),
        "chosen": chosen,
        "policy": asdict(policy),
        "curve": curve,
    }
    target = args.report or args.runs[0].parent / "calibration.json"
    target.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("pooled_normal_videos", "pooled_normal_hours", "chosen", "policy")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
