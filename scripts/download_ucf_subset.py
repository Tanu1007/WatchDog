"""Download a subset of UCF-Crime straight out of the remote 103 GB zip.

The UCF server supports HTTP range requests, so each selected video is read
from inside the remote archive without downloading the whole zip. Files are
CRC-checked by zipfile, written to a .part name and renamed when complete, so
the script can simply be re-run after an interruption.

Default selection (theft-focused):
  * every video in the theft categories (Stealing, Shoplifting, Robbery, Burglary)
  * every test Normal video (Testing_Normal_Videos_Anomaly)
  * a seeded random sample of training Normal videos (--train-normal N)
  * the split lists, plus the temporal test annotations (separate small zip)

Usage:
    python scripts/download_ucf_subset.py --output C:/watchdog-data/raw/ucf_crime
"""

import argparse
import random
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ZIP_URL = "https://www.crcv.ucf.edu/data1/chenchen/UCF_Crimes.zip"
TEMPORAL_URL = (
    "https://www.crcv.ucf.edu/projects/real-world/"
    "Temporal_Anomaly_Annotation_For_Testing_Videos.zip"
)
THEFT_CATEGORIES = ("Stealing", "Shoplifting", "Robbery", "Burglary")
TEST_NORMAL = "Testing_Normal_Videos_Anomaly"
TRAIN_NORMAL = "Training_Normal_Videos_Anomaly"


class RangeFile:
    """Minimal seekable read-only file over HTTP range requests, with read-ahead."""

    def __init__(self, url, readahead=4 << 20):
        self.url = url
        self.pos = 0
        self.readahead = readahead
        self.buffer_start = 0
        self.buffer = b""
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def _fetch(self, start, end):
        for attempt in range(8):
            try:
                request = urllib.request.Request(
                    self.url, headers={"Range": f"bytes={start}-{end}"}
                )
                with urllib.request.urlopen(request, timeout=120) as response:
                    data = response.read()
                if len(data) == end - start + 1:
                    return data
            except OSError as error:  # URLError, timeouts, resets
                last = error
            time.sleep(min(2**attempt, 60))
        raise OSError(f"range {start}-{end} failed: {locals().get('last')}")

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        offset = self.pos - self.buffer_start
        if 0 <= offset and offset + n <= len(self.buffer):
            data = self.buffer[offset : offset + n]
        else:
            length = max(n, self.readahead)
            end = min(self.pos + length, self.size) - 1
            self.buffer = self._fetch(self.pos, end)
            self.buffer_start = self.pos
            data = self.buffer[:n]
        self.pos += len(data)
        return data


def select(names, train_normal, seed):
    chosen = []
    normals = []
    for name in names:
        parts = name.split("/")
        if name.endswith("/"):
            continue
        if len(parts) >= 3 and parts[1] in (
            "Anomaly_Detection_splits",
            "Action_Regnition_splits",
        ):
            chosen.append(name)
        elif len(parts) >= 4 and parts[1] == "Videos":
            category = parts[2]
            if category in THEFT_CATEGORIES or category == TEST_NORMAL:
                chosen.append(name)
            elif category == TRAIN_NORMAL:
                normals.append(name)
    normals.sort()
    random.Random(seed).shuffle(normals)
    return chosen + sorted(normals[:train_normal])


def fetch_member(url, name, output):
    archive = zipfile.ZipFile(RangeFile(url))
    info = archive.getinfo(name)
    target = output / name
    if target.exists() and target.stat().st_size == info.file_size:
        return name, info.file_size, True
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with archive.open(info) as source, open(partial, "wb") as destination:
        while chunk := source.read(8 << 20):
            destination.write(chunk)
    partial.replace(target)
    return name, info.file_size, False


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default=ZIP_URL)
    parser.add_argument("--train-normal", type=int, default=240)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only-categories", nargs="+",
                        help="download just the videos of these category folders (e.g. Assault Fighting)")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    temporal_zip = args.output / "Temporal_Anomaly_Annotation_For_Testing_Videos.zip"
    if not temporal_zip.exists():
        urllib.request.urlretrieve(TEMPORAL_URL, temporal_zip)
    zipfile.ZipFile(temporal_zip).extractall(args.output)

    archive = zipfile.ZipFile(RangeFile(args.url))
    sizes = {info.filename: info.file_size for info in archive.infolist()}
    if args.only_categories:
        names = sorted(n for n in sizes if not n.endswith("/") and len(n.split("/")) >= 4
                       and n.split("/")[1] == "Videos" and n.split("/")[2] in args.only_categories)
    else:
        names = select(list(sizes), args.train_normal, args.seed)
    total = sum(sizes[name] for name in names)
    print(f"{len(names)} files selected, {total / 1e9:.1f} GB", flush=True)
    if args.only_categories:
        (args.output / "other_category_files.txt").write_text("\n".join(names) + "\n")
    else:
        (args.output / "subset_files.txt").write_text("\n".join(names) + "\n")
    if args.dry_run:
        return 0

    done = 0
    failures = []
    started = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch_member, args.url, n, args.output): n for n in names}
        for number, future in enumerate(as_completed(futures), 1):
            name = futures[future]
            try:
                _, size, skipped = future.result()
                done += size
            except Exception as error:  # report and continue; re-run resumes
                failures.append(name)
                print(f"FAILED {name}: {error}", flush=True)
                continue
            if number % 10 == 0 or number == len(names):
                rate = done / max(time.time() - started, 1e-6) / 1e6
                print(
                    f"{number}/{len(names)} files, {done / 1e9:.1f}/{total / 1e9:.1f} GB, "
                    f"{rate:.0f} MB/s, {time.strftime('%H:%M:%S')}",
                    flush=True,
                )
    if failures:
        print(f"{len(failures)} failures; re-run to resume", flush=True)
        return 1
    print("DOWNLOAD_OK: all selected files written, CRCs verified", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
