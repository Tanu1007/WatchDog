"""Normalize an external shoplifting video set to UCF-Crime's format (resumable).

UCF-Crime clips are 320x240 at 30 fps, low quality CCTV. External clips
(e.g. the Zenodo 10149996 set: 640x352 phone / IP-camera trims) are brought to
the same frame geometry so the frozen encoders see comparable pixels:

  * resized to fit 320x240 keeping the aspect ratio, padded with black
    (letterbox), re-encoded with mp4v at 30 fps (frames picked by timestamp)
  * exact duplicates (same MD5 of the source file) are dropped
  * unreadable or shorter-than---min-seconds clips are dropped

Writes <data>/raw/<name>_norm/<category>/<clip_id>.mp4 and a manifest
<data>/<name>_splits.csv with the same columns as splits.csv
(dataset=<name>, split=train, category=Shoplifting|Normal) plus `source`
(the original recording the trim came from, e.g. main100). Existing outputs
are skipped, partial files are written as .part and renamed when complete.

Usage:
    python scripts/prepare_extra_videos.py --data C:/watchdog-data --name zenodo_shoplifting
        --input Shoplifting=C:/watchdog-data/raw/zenodo_shoplifting/x_shoplifting/shoplifting
        --input Normal=C:/watchdog-data/raw/zenodo_shoplifting/x_normal/normal
"""

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT, FPS = 320, 240, 30.0


def letterbox(frame, width=WIDTH, height=HEIGHT):
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), dtype=frame.dtype)
    top, left = (height - nh) // 2, (width - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


def normalize(source, target, fps=FPS):
    """Re-time to `fps` by timestamp and letterbox; returns (frames written, seconds, source info)."""
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError("cannot open")
    src_fps = capture.get(cv2.CAP_PROP_FPS) or fps
    info = {"source_fps": src_fps, "source_width": int(capture.get(3)), "source_height": int(capture.get(4))}
    partial = target.with_name(target.stem + ".part.mp4")
    writer = cv2.VideoWriter(str(partial), cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH, HEIGHT))
    written, index = 0, 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            t = index / src_fps
            # emit every output frame whose timestamp falls before the next source frame
            while written / fps < t + 1 / src_fps - 1e-9:
                writer.write(letterbox(frame))
                written += 1
            index += 1
    finally:
        capture.release()
        writer.release()
    if written == 0:
        partial.unlink(missing_ok=True)
        raise ValueError("no frames")
    partial.replace(target)
    return written, written / fps, info


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--name", required=True, help="dataset name, used for folders and clip ids")
    parser.add_argument("--input", action="append", required=True, metavar="CATEGORY=FOLDER")
    parser.add_argument("--prefix", default="zen")
    parser.add_argument("--min-seconds", type=float, default=1.0)
    args = parser.parse_args()
    out_root = args.data / "raw" / f"{args.name}_norm"
    manifest = args.data / f"{args.name}_splits.csv"
    report_path = out_root / "prepare_report.json"
    out_root.mkdir(parents=True, exist_ok=True)

    seen, rows, dropped = {}, [], []
    for spec in args.input:
        category, folder = spec.split("=", 1)
        target_dir = out_root / category
        target_dir.mkdir(exist_ok=True)
        sources = sorted(Path(folder).glob("*.mp4"))
        print(f"{category}: {len(sources)} source clips", flush=True)
        for number, source in enumerate(sources, 1):
            digest = hashlib.md5(source.read_bytes()).hexdigest()
            if digest in seen:
                dropped.append({"file": str(source), "reason": f"duplicate of {seen[digest]}"})
                continue
            seen[digest] = str(source)
            clip_id = f"{args.prefix}_{category.lower()}_{source.stem}"
            target = target_dir / f"{clip_id}.mp4"
            meta = target.with_suffix(".json")
            if target.exists() and meta.exists():
                info = json.loads(meta.read_text())
            else:
                try:
                    frames, seconds, info = normalize(source, target)
                except Exception as error:
                    dropped.append({"file": str(source), "reason": str(error)})
                    continue
                info.update(frames=frames, seconds=round(seconds, 3), md5=digest, source_file=source.name)
                meta.write_text(json.dumps(info) + "\n")
            if info["seconds"] < args.min_seconds:
                dropped.append({"file": str(source), "reason": f"shorter than {args.min_seconds} s"})
                continue
            match = re.match(r"(.+?)_Trim", source.stem)
            rows.append({
                "dataset": args.name, "clip_id": clip_id, "split": "train", "category": category,
                "video_path": target.relative_to(args.data).as_posix(), "video_bytes": target.stat().st_size,
                "annotation_path": "", "source": match.group(1) if match else source.stem,
            })
            if number % 100 == 0:
                print(f"  {number}/{len(sources)}", flush=True)

    with manifest.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = {}
    for r in rows:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    report = {"kept": counts, "dropped": dropped, "manifest": str(manifest),
              "format": {"width": WIDTH, "height": HEIGHT, "fps": FPS, "codec": "mp4v", "resize": "letterbox"}}
    report_path.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"kept": counts, "dropped": len(dropped)}), flush=True)
    print("PREPARE_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
