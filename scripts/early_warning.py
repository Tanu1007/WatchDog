"""Early-warning view of a UCF-Crime evaluation report (idea 3; scoring only).

The standard rule counts a theft window as detected only if an alert falls
inside [start - 2 s, end + 2 s]. Many "stray" alerts in theft videos fire
shortly before the labelled window. This view also counts an alert up to
--lead seconds before the window start as an early warning for it, and
reports how many stray alerts remain. It is reported next to the standard
numbers, never instead of them. Normal-video false alerts are unchanged.

Usage:
    python scripts/early_warning.py C:/watchdog-data/eval/exp3_person_spike_both.json [--lead 30]
"""

import argparse
import json
import sys
from pathlib import Path


def early_summary(report, lead=30.0, tolerance=None):
    tolerance = report.get("tolerance_seconds", 2.0) if tolerance is None else tolerance
    out = {"lead_seconds": lead, "windows": 0, "windows_standard": 0, "windows_early": 0,
           "stray_standard": 0, "stray_early": 0, "by_category": {}}
    for clip in report["per_clip"]:
        if clip["group"] != "theft":
            continue
        spans = [(e["start"] - lead, e["end"] + tolerance) for e in clip["events"]]
        cat = out["by_category"].setdefault(clip["category"], {"windows": 0, "standard": 0, "early": 0})
        for event, (a, b) in zip(clip["events"], spans):
            early = any(a <= t <= b for t in clip["alert_times"])
            out["windows"] += 1
            out["windows_standard"] += event["detected"]
            out["windows_early"] += early
            cat["windows"] += 1
            cat["standard"] += event["detected"]
            cat["early"] += early
        out["stray_standard"] += len(clip["false_alert_times"])
        out["stray_early"] += sum(not any(a <= t <= b for a, b in spans) for t in clip["alert_times"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--lead", type=float, default=30.0)
    args = parser.parse_args()
    for path in args.reports:
        print(path.name, json.dumps(early_summary(json.loads(path.read_text(encoding="utf-8")), args.lead)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
