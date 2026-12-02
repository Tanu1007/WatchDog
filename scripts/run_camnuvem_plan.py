"""Round 5: real CCTV robbery footage from CamNuvem. Resumable, checkpointed.

CamNuvem (Sensors 2022, doi 10.3390/s222410016): 486 real robbery videos
from public sources, already 320x240 at 30 fps like UCF-Crime, about 77 s on
average. Only the robbery videos are used: CamNuvem's normal videos are copied
from UCF-Crime and could contain UCF test videos.

Stages (each writes a checkpoint and is skipped when done; a lock stops two
copies; status "paused" makes it exit at once):

  1 download  the 486 robbery videos from the public Google Drive folder
  2 prepare   same normalization as round 4 (320x240 letterbox, 30 fps)
  3 features  global CLIP + person crops, clip ids start with cn_
  4 overlap   drop clips matching any UCF test second (CLIP cosine >= 0.95);
              CamNuvem may include UCF-Crime's own robbery videos
  5 cn          current recipe + CamNuvem robbery on the training side
  6 cn_bal      same, theft categories sampled uniformly
  7 cn_zen_bal  CamNuvem + the round 4 Zenodo clips, balanced
  8 summary   compared with the current default and round 4

Protocol as before: UCF folds, held-out videos, calibration on UCF training
Normal video (<= 0.5 FA/h) and the UCF test are unchanged; external clips are
training-only. Choice by training data only; test numbers are reported.

Progress: <data>/runs/exp5/status.json and plan.log.

Usage:
    python scripts/run_camnuvem_plan.py --data C:/watchdog-data
"""

import argparse
import importlib.util
import json
import os
import subprocess
import time
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("plan4", REPO / "scripts" / "run_shoplift_plan.py")
plan4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan4)
Plan, plan3 = plan4.Plan, plan4.plan3
checkpoint, finish, experiment, category_recall = plan4.checkpoint, plan4.finish, plan4.experiment, plan4.category_recall

NAME = "camnuvem"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    plan = Plan(args.data, args.data / "runs" / "exp5")
    plan.tracks = args.data / "tracks" / "ucf_crime_yolo11m_640_botsort"
    lock = plan.root / "plan.lock"
    if plan.status.get("state") in ("paused", "done"):
        print(f"state is {plan.status['state']}; nothing to do")
        return 0
    if lock.exists():
        pid = lock.read_text().strip()
        listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        if pid and pid in listed:
            print(f"another run is active (pid {pid}); exiting")
            return 0
    lock.write_text(str(os.getpid()))
    plan.mark("state", "running")
    plan.mark("pid", os.getpid())
    plan.log("round 5 (CamNuvem robbery footage) started or resumed")

    feats = args.data / "features"
    clip, person = feats / "ucf_clip_b16", feats / "ucf_person_b16"
    base = [clip, person]
    raw = args.data / "raw" / NAME
    manifest = args.data / f"{NAME}_splits.csv"
    exclude = args.data / f"{NAME}_overlap_exclude.json"
    zen_manifest = args.data / "zenodo_shoplifting_splits.csv"
    zen_exclude = args.data / "zenodo_shoplifting_overlap_exclude.json"
    rows = []
    try:
        if not checkpoint(plan, "download"):
            plan.mark("stage_download", "running")
            # Google Drive refuses popular public files for a while ("cannot retrieve the public
            # link"); each pass resumes, so wait and retry instead of failing the whole job.
            for attempt in range(1, 25):
                try:
                    plan.run(f"download pass {attempt}",
                             ["scripts/download_drive_files.py", "--listing", raw / "embedded_listing.json",
                              "--groups", "training_anomaly", "test_anomaly", "--output", raw / "videos"],
                             "download.log")
                    break
                except RuntimeError:
                    have = len(list((raw / "videos").rglob("*.mp4")))
                    plan.mark("stage_download", f"waiting for Drive quota ({have}/486 videos)")
                    plan.log(f"download pass {attempt}: {have}/486 videos; retrying in 20 min")
                    time.sleep(20 * 60)
            else:
                raise RuntimeError("download incomplete after 24 passes")
            finish(plan, "download")
        if not checkpoint(plan, "prepare"):
            plan.mark("stage_prepare", "running")
            # both CamNuvem splits are training material here (its test labels are not used)
            staging = raw / "all_robbery"
            staging.mkdir(exist_ok=True)
            for split in ("training_anomaly", "test_anomaly"):
                for video in (raw / "videos" / split).glob("*.mp4"):
                    link = staging / f"{split.split('_')[0]}{video.stem}.mp4"
                    if not link.exists():
                        os.link(video, link)
            plan.run("prepare", ["scripts/prepare_extra_videos.py", "--data", args.data, "--name", NAME,
                                 "--prefix", "cn", "--input", f"Robbery={staging}"], "prepare.log")
            finish(plan, "prepare")
        for kind, folder in (("clip", clip), ("person", person)):
            if not checkpoint(plan, f"features_{kind}"):
                plan.mark(f"stage_features_{kind}", "running")
                extra = ["--detector", args.data / "weights" / "yolo11n.pt"] if kind == "person" else []
                plan.run(f"features {kind}", ["scripts/extract_ucf_features.py", "--data", args.data,
                                              "--manifest", manifest, "--dataset", NAME, "--splits", "train",
                                              "--categories", "Robbery", "--kind", kind,
                                              "--output", folder, "--workers", 4, *extra], f"features_{kind}.log")
                finish(plan, f"features_{kind}")
        if not checkpoint(plan, "overlap"):
            plan.mark("stage_overlap", "running")
            plan.run("overlap check", ["scripts/check_extra_overlap.py", "--data", args.data, "--manifest", manifest,
                                       "--features", clip, "--output", args.data / f"{NAME}_overlap.json"],
                     "overlap.log")
            finish(plan, "overlap")

        cn = ["--extra-train", manifest, "--extra-exclude", exclude]
        both_exclude = plan.root / "cn_zen_exclude.json"
        both_exclude.write_text(json.dumps(sorted(set(json.loads(exclude.read_text()))
                                                  | set(json.loads(zen_exclude.read_text())))) + "\n")
        options = {
            "cn": cn,
            "cn_bal": [*cn, "--balance-categories"],
            "cn_zen_bal": ["--extra-train", manifest, zen_manifest, "--extra-exclude", both_exclude,
                           "--balance-categories"],
        }
        current = args.data / "runs" / "exp" / "person"
        baseline = plan3.row("current (person)", current, base, [], args.data / "eval" / "exp3_person_spike_both.json")
        baseline["train_recall_by_category"] = category_recall(current)
        rows.append(baseline)
        for name, extra in options.items():
            report = experiment(plan, name, plan.root / name, base, extra, prefix="exp5")
            row = plan3.row(name, plan.root / name, base, extra, report)
            row["train_options"] = [Path(x).name if isinstance(x, Path) else x for x in extra]
            row["train_recall_by_category"] = category_recall(plan.root / name)
            rows.append(row)
            (plan.root / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")

        def shop(r):
            hit, total = r["train_recall_by_category"].get("Shoplifting", "0/1").split("/")
            return int(hit) / int(total)

        winner = max(rows, key=lambda r: (r["train_heldout_theft_recall"], shop(r)))
        plan.mark("recommended", {"experiment": winner["experiment"],
                                  "by": "training held-out theft recall, then Shoplifting training recall",
                                  "ensemble": winner["ensemble"]})
        plan.mark("state", "done")
        plan.log(f"ROUND5_DONE; recommended {winner['experiment']}")
        return 0
    except Exception as error:
        plan.mark("state", f"failed: {error}")
        plan.log(f"ROUND5_FAILED: {error}")
        return 1
    finally:
        if lock.exists() and lock.read_text().strip() == str(os.getpid()):
            lock.unlink()


if __name__ == "__main__":
    sys.exit(main())
