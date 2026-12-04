"""Extract per-second CLIP features for UCF-Crime videos (resumable).

For every UCF-Crime clip in splits.csv that has a downloaded video and a
selected category, writes <output>/<clip_id>.npy (float16 [seconds, 512]) and
<clip_id>.json (FPS, frame count, duration). Existing outputs are skipped.
Several videos are decoded at once in threads; the GPU encoder is shared.

--kind picks the feature type: clip (whole-frame CLIP, the default), person
(CLIP on enlarged crops around detected people) or motion (S3D clip
embeddings of the last 2 s). See src/watchdog_cctv/features.py.

Usage:
    python scripts/extract_ucf_features.py --data C:/watchdog-data
        --output C:/watchdog-data/features/ucf_clip_b16
    python scripts/extract_ucf_features.py --data C:/watchdog-data --kind person
        --detector C:/watchdog-data/weights/yolo11n.pt
        --output C:/watchdog-data/features/ucf_person_b16
"""

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from watchdog_cctv import features as feature_module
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
    parser.add_argument("--kind", choices=("clip", *feature_module.KINDS), default="clip")
    parser.add_argument("--detector", default="yolo11n.pt", help="person detector for --kind person")
    parser.add_argument("--limit", type=int, help="only the first N clips (smoke tests)")
    parser.add_argument("--manifest", type=Path,
                        help="clip list with splits.csv columns (default <data>/splits.csv), "
                             "e.g. an external set from scripts/prepare_extra_videos.py")
    parser.add_argument("--dataset", default="ucf_crime", help="dataset column value to select")
    parser.add_argument("--clip-model", default="ViT-B-16", help="open_clip model for --kind clip/person, e.g. ViT-L-14")
    parser.add_argument("--pretrained", default="openai")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    with (args.manifest or args.data / "splits.csv").open(encoding="utf-8") as source:
        rows = [
            r for r in csv.DictReader(source)
            if r["dataset"] == args.dataset and r["video_path"]
            and r["split"] in args.splits and r["category"] in args.categories
        ]
    todo = [r for r in rows if not (args.output / f"{r['clip_id']}.npy").exists()]
    print(f"{len(rows)} clips selected, {len(rows) - len(todo)} already done", flush=True)
    if args.limit:
        todo = todo[: args.limit]
    encoder = FrameEncoder(args.device, args.clip_model, args.pretrained) if args.kind in ("clip", "person") else None
    local = __import__("threading").local()

    def featurizer():
        # one featurizer per worker thread (they hold per-video state); models are shared
        if not hasattr(local, "f"):
            kwargs = ({"detector_model": shared["detector"]} if args.kind in ("person", "track")
                      else {"model": shared["motion"]})
            local.f = feature_module.build(args.kind, encoder, args.device, **kwargs)
        return local.f

    shared = {}
    if args.kind == "person":
        from ultralytics import YOLO

        shared["detector"] = YOLO(args.detector)
        spec = feature_module.build(args.kind, encoder, args.device, detector_model=shared["detector"]).spec()
        spec["encoder"] = encoder.name
    elif args.kind == "track":
        from ultralytics import YOLO

        shared["detector"] = YOLO(args.detector)
        spec = feature_module.build(args.kind, None, args.device, detector_model=shared["detector"]).spec()
    elif args.kind == "motion":
        from torchvision.models.video import S3D_Weights, s3d

        shared["motion"] = s3d(weights=S3D_Weights.KINETICS400_V1)
        spec = feature_module.build(args.kind, None, args.device, model=shared["motion"]).spec()
        spec["encoder"] = "s3d/kinetics400"
    else:
        spec = {"kind": "clip", "encoder": encoder.name, "sample_fps": args.sample_fps}
    (args.output / "encoder.json").write_text(json.dumps(spec) + "\n")

    def work(row):
        if args.kind == "clip":
            features, info = extract_video_features(args.data / row["video_path"], encoder, args.sample_fps)
        else:
            features, info = feature_module.extract_video(args.data / row["video_path"], featurizer())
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
