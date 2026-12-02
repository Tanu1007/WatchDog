"""Check that external training clips do not contain UCF-Crime test footage.

Compares every second of each external clip (global CLIP features) with every
second of every UCF-Crime test video (cosine similarity of L2-normalized
vectors). Clips whose best match is >= --threshold are listed in the output
JSON as `exclude` and are left out of training (train_anomaly.py
--extra-exclude). The score distribution is saved too, so the cut-off can be
checked by eye.

Usage:
    python scripts/check_extra_overlap.py --data C:/watchdog-data
        --manifest C:/watchdog-data/zenodo_shoplifting_splits.csv
        --features C:/watchdog-data/features/ucf_clip_b16
        --output C:/watchdog-data/zenodo_shoplifting_overlap.json
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch


def unit(x):
    x = torch.from_numpy(np.asarray(x, dtype=np.float32))
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True, help="global CLIP feature folder")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    with (args.data / "splits.csv").open(encoding="utf-8") as source:
        test_ids = [r["clip_id"] for r in csv.DictReader(source)
                    if r["dataset"] == "ucf_crime" and r["split"] == "test"
                    and (args.features / f"{r['clip_id']}.npy").exists()]
    with args.manifest.open(encoding="utf-8") as source:
        extra_ids = [r["clip_id"] for r in csv.DictReader(source)
                     if (args.features / f"{r['clip_id']}.npy").exists()]
    test = torch.cat([unit(np.load(args.features / f"{c}.npy")) for c in test_ids]).to(args.device)
    owner = np.concatenate([[c] * len(np.load(args.features / f"{c}.npy", mmap_mode="r")) for c in test_ids])
    print(f"{len(extra_ids)} external clips vs {len(test_ids)} UCF test videos ({len(test)} s)", flush=True)

    best = {}
    for clip_id in extra_ids:
        x = unit(np.load(args.features / f"{clip_id}.npy")).to(args.device)
        sims = x @ test.T
        value, index = sims.max(dim=1)
        second = int(value.argmax())
        best[clip_id] = {"max_cosine": round(float(value[second]), 4),
                         "ucf_test_clip": str(owner[int(index[second])])}
    values = np.array([b["max_cosine"] for b in best.values()])
    exclude = sorted(c for c, b in best.items() if b["max_cosine"] >= args.threshold)
    report = {
        "threshold": args.threshold,
        "external_clips": len(extra_ids),
        "ucf_test_videos": len(test_ids),
        "max_cosine_percentiles": {p: round(float(np.percentile(values, p)), 4) for p in (50, 90, 99, 100)},
        "exclude": exclude,
        "top": sorted(({"clip_id": c, **b} for c, b in best.items()), key=lambda r: -r["max_cosine"])[:20],
    }
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    args.output.with_name(args.output.stem + "_exclude.json").write_text(json.dumps(exclude) + "\n")
    print(json.dumps({k: report[k] for k in ("max_cosine_percentiles",)}), f"excluded {len(exclude)}", flush=True)
    print("OVERLAP_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
