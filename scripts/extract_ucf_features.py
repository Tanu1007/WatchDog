"""Extract per-second CLIP features for UCF-Crime videos (resumable).

For every UCF-Crime clip in splits.csv that has a downloaded video and a
selected category, writes <output>/<clip_id>.npy (float16 [seconds, 512]) and
<clip_id>.json (FPS, frame count, duration). Existing outputs are skipped.
Several videos are decoded at once in threads; the GPU encoder is shared.

Usage:
    python scripts/extract_ucf_features.py --data C:/watchdog-data
        --output C:/watchdog-data/features/ucf_clip_b16
"""

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from watchdog_cctv.anomaly import THEFT_CATEGORIES, FrameEncoder, extract_video_features


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--categories", nargs="+", default=[*THEFT_CATEGORIES, "Normal"])
    parser.add_argument("--sample-fps", type=float, default=4.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    with (args.data / "splits.csv").open(encoding="utf-8") as source:
        rows = [
            r for r in csv.DictReader(source)
            if r["dataset"] == "ucf_crime" and r["video_path"]
            and r["split"] in args.splits and r["category"] in args.categories
        ]
    todo = [r for r in rows if not (args.output / f"{r['clip_id']}.npy").exists()]
    print(f"{len(rows)} clips selected, {len(rows) - len(todo)} already done", flush=True)
    encoder = FrameEncoder(args.device)
    (args.output / "encoder.json").write_text(
        json.dumps({"encoder": encoder.name, "sample_fps": args.sample_fps}) + "\n"
    )

    def work(row):
        features, info = extract_video_features(args.data / row["video_path"], encoder, args.sample_fps)
        target = args.output / f"{row['clip_id']}.npy"
        partial = target.with_name(target.stem + ".part.npy")
        np.save(partial, features)
        partial.replace(target)
        info.update(clip_id=row["clip_id"], split=row["split"], category=row["category"])
        (args.output / f"{row['clip_id']}.json").write_text(json.dumps(info) + "\n")
        return info

    started = time.time()
    seconds = 0.0
    failures = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(work, row): row for row in todo}
        for number, future in enumerate(as_completed(futures), 1):
            row = futures[future]
            try:
                seconds += future.result()["duration_seconds"]
            except Exception as error:
                failures += 1
                print(f"FAILED {row['clip_id']}: {error}", flush=True)
                continue
            if number % 20 == 0 or number == len(todo):
                elapsed = time.time() - started
                print(
                    f"{number}/{len(todo)} clips, {seconds / 3600:.1f} h of video in {elapsed / 60:.1f} min "
                    f"({seconds / max(elapsed, 1e-6):.0f}x real time)",
                    flush=True,
                )
    print("FEATURES_OK" if not failures else f"{failures} failures; re-run to retry", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
