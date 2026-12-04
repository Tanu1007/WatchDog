"""Score theft alerts on UCF-Crime test videos against the temporal labels.

Replays tracks from scripts/track_videos.py through the rules engine and, with
--anomaly, through the owner-free scene alarm (watchdog_cctv.anomaly) as well.
--alarms picks which paths raise alerts: owner (the bag-owner FSM), scene, or
both (union). For theft categories, an alert inside a labelled anomaly window (+- --tolerance seconds)
detects that window (with --early-warning S, also an alert up to S seconds
before the window starts); lead time is the window end minus the first such alert.
Every alert in a Normal video, and every alert outside the windows of a theft
video, is a false alert. Writes a JSON report and prints a summary.

Usage:
    python scripts/evaluate_ucf.py --data D:/watchdog-data
        --predictions D:/watchdog-data/tracks/ucf_crime_yolo11m_640_botsort
        --config configs/rules_virat_moderate.json --report ucf_report.json
        [--anomaly D:/watchdog-data/runs/anomaly/seed0
         --features D:/watchdog-data/features/ucf_clip_b16 --alarms both]

With --anomaly the report also has a per-second AUROC of the scene score over
all scored theft and Normal videos (seconds inside a labelled window are
positive), the usual UCF-Crime frame-level measure at one-second resolution.
"""

import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from watchdog_cctv import anomaly, evaluation
from watchdog_cctv.config import Rules
from watchdog_cctv.engine import BINDING_MODES, engine_options
from watchdog_cctv.pipeline import read_tracks

THEFT_CATEGORIES = ("Stealing", "Shoplifting", "Robbery", "Burglary")


def median(values):
    return round(statistics.median(values), 2) if values else None


def summarize(results, group):
    clips = [r for r in results if r["group"] == group]
    events = [e for r in clips for e in r["events"]]
    detected = [e for e in events if e["detected"]]
    false_alerts = sum(len(r["false_alert_times"]) for r in clips)
    hours = sum(r["hours_outside_windows"] for r in clips)
    summary = {
        "videos": len(clips),
        "videos_with_alerts": sum(1 for r in clips if r["alert_times"]),
        "hours": round(sum(r["hours"] for r in clips), 3),
        "false_alerts": false_alerts,
        "false_alerts_per_hour": round(false_alerts / hours, 3) if hours else None,
    }
    if events:
        summary.update(
            windows=len(events),
            windows_detected=len(detected),
            window_recall=round(len(detected) / len(events), 4),
            videos_detected=sum(1 for r in clips if any(e["detected"] for e in r["events"])),
            median_lead_seconds=median([e["lead_seconds"] for e in detected]),
            median_delay_seconds=median([e["delay_seconds"] for e in detected]),
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, help="track_videos output (optional for --alarms scene --no-person-gate)")
    parser.add_argument("--config", type=Path, help="rules JSON (default: built-in Rules)")
    parser.add_argument("--categories", nargs="+", default=[*THEFT_CATEGORIES, "Normal"])
    parser.add_argument("--tolerance", type=float, default=2.0, help="seconds around each window")
    parser.add_argument("--early-warning", type=float, default=0.0,
                        help="also count an alert up to this many seconds before a theft window as catching it")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--stlstm", type=Path, help="train_stlstm run folder for learned/hybrid binding")
    parser.add_argument("--binding", choices=BINDING_MODES, default="rules")
    parser.add_argument("--hop", type=int, default=15, help="ST-LSTM scoring cadence in frames")
    parser.add_argument("--binding-threshold", type=float, help="override the ST-LSTM run's binding threshold")
    parser.add_argument("--anomaly", type=Path, help="train_anomaly run folder (scene alarm)")
    parser.add_argument("--features", type=Path, nargs="+", help="extract_ucf_features output folder(s), same order as training")
    parser.add_argument("--alarms", choices=("owner", "scene", "both"), help="default: both with --anomaly, else owner")
    parser.add_argument("--threshold", type=float, help="override the scene alarm threshold")
    parser.add_argument("--no-person-gate", action="store_true", help="scene alarm without the person-present gate")
    parser.add_argument("--clips", type=Path, help="JSON list: only these test clips")
    args = parser.parse_args()
    only = set(json.loads(args.clips.read_text())) if args.clips else None
    rules = Rules.load(args.config)
    alarms = args.alarms or ("both" if args.anomaly else "owner")
    if alarms != "owner" and not (args.anomaly and args.features):
        parser.error("--alarms scene/both needs --anomaly and --features")
    if alarms != "owner" and not args.no_person_gate and args.predictions is None:
        parser.error("the scene alarm's person gate needs --predictions (or pass --no-person-gate)")
    if alarms != "scene" and args.predictions is None:
        parser.error("the owner alarm needs --predictions")
    engine_options_for = engine_options(args.binding, args.stlstm, args.hop, args.binding_threshold)
    scorer = anomaly.SceneScorer(args.anomaly) if args.anomaly else None
    policy = None
    if scorer is not None:
        policy = scorer.policy
        if args.threshold is not None:
            policy = replace(policy, threshold=args.threshold)
        if args.no_person_gate:
            policy = replace(policy, require_person=False)
    second_labels, second_scores = [], []
    labels = json.loads((args.data / "annotations" / "ucf_crime_temporal.json").read_text(encoding="utf-8"))

    with (args.data / "splits.csv").open(encoding="utf-8") as source:
        rows = [
            r for r in csv.DictReader(source)
            if r["dataset"] == "ucf_crime" and r["split"] == "test" and r["category"] in args.categories
            and (only is None or r["clip_id"] in only)
        ]
    results = []
    for row in rows:
        clip = row["clip_id"]
        needs_tracks = alarms != "scene" or policy.require_person
        path = args.predictions / f"{clip}.tracks.jsonl" if args.predictions else None
        if needs_tracks and (path is None or not path.exists()):
            print(f"{clip}: skipped, no predictions")
            continue
        label = labels[clip]
        windows = [(w["start_timestamp"], w["end_timestamp"]) for w in label["anomaly_windows"]]
        frames = list(read_tracks(path)) if path is not None and path.exists() else []
        alerts = []
        if alarms in ("owner", "both"):
            _, owner_alerts, _ = evaluation.run_engine(frames, rules, **engine_options_for(frames))
            alerts += owner_alerts
        if scorer is not None:
            features = anomaly.load_features(args.features, clip)
            scores = scorer.scores(features)
            for second, score in enumerate(scores):
                second_scores.append(float(score))
                second_labels.append(any(start <= second + 0.5 <= end for start, end in windows))
            if alarms in ("scene", "both"):
                people = anomaly.people_per_second(frames, len(scores))
                alerts += anomaly.run_scene_alarm(scores, policy, people)
        alert_times = sorted(alert.decision_timestamp for alert in alerts)
        reasons = Counter(alert.trigger_reason for alert in alerts)
        events, false_times = evaluation.score_alerts(alert_times, windows, args.tolerance, args.early_warning)
        duration = label["duration_seconds"]
        before = max(args.tolerance, args.early_warning)
        inside = sum(
            min(duration, end + args.tolerance) - max(0.0, start - before) for start, end in windows
        )
        results.append({
            "clip_id": clip,
            "category": row["category"],
            "group": "normal" if row["category"] == "Normal" else "theft",
            "hours": duration / 3600,
            "hours_outside_windows": max(0.0, duration - inside) / 3600,
            "alert_times": alert_times,
            "alerts_by_trigger": dict(reasons),
            "false_alert_times": false_times,
            "events": events,
        })
        hits = sum(e["detected"] for e in events)
        print(f"{clip}: {len(alert_times)} alerts, {hits}/{len(events)} windows detected", flush=True)

    report = {
        "predictions": str(args.predictions) if args.predictions else None,
        "rules": rules.__dict__,
        "binding": args.binding,
        "stlstm": str(args.stlstm) if args.stlstm else None,
        "binding_threshold": args.binding_threshold,
        "alarms": alarms,
        "anomaly": str(args.anomaly) if args.anomaly else None,
        "scene_policy": policy.__dict__ if policy else None,
        "second_auc": round(anomaly.roc_auc(second_labels, second_scores), 4) if second_scores else None,
        "tolerance_seconds": args.tolerance,
        "early_warning_seconds": args.early_warning,
        "theft": summarize(results, "theft"),
        "normal": summarize(results, "normal"),
        "by_category": {
            category: summarize([r for r in results if r["category"] == category], "normal" if category == "Normal" else "theft")
            for category in args.categories
        },
        "per_clip": results,
    }
    print(json.dumps({k: report[k] for k in ("second_auc", "theft", "normal", "by_category")}, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
