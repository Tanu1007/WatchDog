"""Compare UCF-Crime evaluation reports with confidence intervals (paired bootstrap + McNemar).

The first report is the baseline; every other report is compared with it on
the same test videos. Each report is re-scored from its raw alert times, so
the strict count (alert within 2 s of the window) and the early-warning count
(--early-warning S: also up to S s before the window starts) are both
available whatever the report was written with.

Per comparison it prints windows detected, Normal false alerts per hour and
stray alerts in theft videos, each with a 95% interval from resampling whole
videos within each category, the interval of the difference, the share of
resamples in which the other model is better, and an exact McNemar p-value on
the windows only one model catches. A difference whose interval contains 0 is
not established by this test set.

Usage:
    python scripts/compare_reports.py docs/logs/ucf_v4_both_ensemble_n800.json
        docs/logs/ucf_v5_both_ensemble_n800_realert30.json --early-warning 0 30
        [--resamples 10000] [--json out.json]
"""

import argparse
import json
import sys
from pathlib import Path

from watchdog_cctv import significance


def table(name_a, name_b, result):
    b, m = result["bootstrap"], result["mcnemar"]
    fi = significance.format_interval
    lines = [f"| Metric | {name_a} | {name_b} | Difference (95% interval) | P({name_b} better) |",
             "|---|---|---|---|---|"]
    labels = {"windows": "Windows detected (of {w})", "normal_fa_per_hour": "Normal false alerts / h",
              "stray": "Stray alerts in theft videos"}
    windows = sum(int(v.split("/")[1]) for v in result["by_category"]["a"].values())
    for key, label in labels.items():
        x = b["metrics"][key]
        digits = 2 if key == "normal_fa_per_hour" else 1
        lines.append(f"| {label.format(w=windows)} | {x['a']:.{digits}f} {fi(x['a_interval'], digits)} | "
                     f"{x['b']:.{digits}f} {fi(x['b_interval'], digits)} | "
                     f"{x['diff']:+.{digits}f} {fi(x['diff_interval'], digits)} | {x['p_b_better']:.2f} |")
    cats = result["by_category"]
    lines.append(f"| By category | {' · '.join(f'{c} {v}' for c, v in cats['a'].items())} | "
                 f"{' · '.join(f'{c} {v}' for c, v in cats['b'].items())} | | |")
    lines.append("")
    lines.append(f"McNemar (windows only one model catches): {name_a} only {m['only_a']}, {name_b} only "
                 f"{m['only_b']}, exact p = {m['p']:.3f}.")
    if b["clips_not_in_both"]:
        lines.append(f"Clips not in both reports (ignored): {', '.join(b['clips_not_in_both'])}.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("baseline", type=Path)
    parser.add_argument("others", type=Path, nargs="+")
    parser.add_argument("--early-warning", type=float, nargs="+", default=[0.0],
                        help="one or more ways of counting: 0 = strict, 30 = 30 s early warning")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--names", nargs="+", help="short names, baseline first (default: file names)")
    parser.add_argument("--json", type=Path, help="also write all results here")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # ± and · on a Windows console
    paths = [args.baseline, *args.others]
    names = args.names or [p.stem for p in paths]
    if len(names) != len(paths):
        parser.error("--names needs one name per report")
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    out = []
    for other, name, path in zip(reports[1:], names[1:], paths[1:]):
        for early in args.early_warning:
            result = significance.compare(reports[0], other, early, args.resamples, args.seed)
            counting = "strict (±2 s)" if early == 0 else f"{early:g} s early warning"
            print(f"\n### {names[0]} vs {name}, {counting}\n")
            print(table(names[0], name, result))
            out.append({"baseline": str(args.baseline), "other": str(path), **result})
    if args.json:
        args.json.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
