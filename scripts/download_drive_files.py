"""Download a list of public Google Drive files (resumable).

Input: a JSON listing {group: [{"id": ..., "name": ...}, ...]} (e.g. built from a
public folder's embedded view). Each file is saved as <output>/<group>/<name>;
files that already exist and open as video are skipped, downloads go to a
.part file that is renamed when complete, and failures are retried.

Usage:
    python scripts/download_drive_files.py --listing C:/watchdog-data/raw/camnuvem/embedded_listing.json
        --groups training_anomaly test_anomaly --output C:/watchdog-data/raw/camnuvem/videos
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import gdown


def readable(path):
    capture = cv2.VideoCapture(str(path))
    ok = capture.isOpened() and capture.get(cv2.CAP_PROP_FRAME_COUNT) > 0
    capture.release()
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--listing", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--retries", type=int, default=4)
    args = parser.parse_args()
    listing = json.loads(args.listing.read_text())
    todo = [(g, f) for g in args.groups for f in listing[g]]
    failed, done = [], 0
    for number, (group, item) in enumerate(todo, 1):
        folder = args.output / group
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / item["name"]
        if target.exists() and (not target.suffix == ".mp4" or readable(target)):
            done += 1
            continue
        partial = target.with_name(target.name + ".part")
        for attempt in range(args.retries):
            try:
                gdown.download(id=item["id"], output=str(partial), quiet=True)
                if partial.exists() and partial.stat().st_size > 0:
                    partial.replace(target)
                    if target.suffix != ".mp4" or readable(target):
                        break
                    target.unlink()
            except Exception as error:  # quota, network, HTML instead of file
                print(f"  retry {attempt + 1} {group}/{item['name']}: {str(error)[:120]}", flush=True)
            time.sleep(10 * (attempt + 1))
        else:
            failed.append(f"{group}/{item['name']}")
            continue
        done += 1
        if number % 25 == 0:
            print(f"{number}/{len(todo)} files", flush=True)
    print(f"{done}/{len(todo)} files present; {len(failed)} failed", flush=True)
    if failed:
        print("FAILED:", " ".join(failed[:20]), flush=True)
        return 1
    print("DOWNLOAD_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
