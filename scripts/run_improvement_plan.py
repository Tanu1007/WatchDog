"""Run the scene-alarm improvement plan end to end, resumably.

Round 1: longer causal memory (retrain only) and person-crop features.
Round 2: motion (S3D) features, alone and with person crops.

Every experiment uses the same honest protocol as the deployed model:
5 stratified folds on the UCF-Crime train split (all 800 Normal videos), one
threshold calibrated on pooled out-of-fold training Normal video (<= 0.5
false alerts/h), 20 inner models for an out-of-fold ensemble threshold, the
timing search with re-alert fixed at 30 s (nested CV over test videos), and an
end-to-end evaluation of the resulting ensemble with both alarms.

Choices between variants (memory length; which features) use only training
data: the share of held-out training theft videos that alert at the pooled
calibrated threshold (calibration.json). Test numbers are reported for every
variant but never used to choose.

Each stage writes its outputs and is skipped when they already exist, so the
script can simply be started again after a crash, reboot or interruption. A
lock file stops two copies running at once. Progress: <root>/status.json and
<root>/plan.log.

Usage:
    python scripts/run_improvement_plan.py --data C:/watchdog-data
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
FOLDS = 5


class Plan:
    def __init__(self, data, root):
        self.data = data
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.status_path = root / "status.json"
        self.lock = threading.Lock()
        self.status = json.loads(self.status_path.read_text()) if self.status_path.exists() else {}

    def log(self, message):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        print(line, flush=True)
        with self.lock, (self.root / "plan.log").open("a", encoding="utf-8") as out:
            out.write(line + "\n")

    def mark(self, key, value):
        with self.lock:
            self.status[key] = value
            self.status["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self.status_path.write_text(json.dumps(self.status, indent=1) + "\n")

    def run(self, name, args, log_name):
        logs = self.root / "logs"
        logs.mkdir(exist_ok=True)
        self.log(f"start {name}")
        with (logs / log_name).open("a", encoding="utf-8") as out:
            code = subprocess.call([PY, "-u", *map(str, args)], cwd=REPO, stdout=out, stderr=subprocess.STDOUT)
        if code != 0:
            self.log(f"FAILED {name} (exit {code}); see logs/{log_name}")
            raise RuntimeError(name)
        self.log(f"done {name}")

    # --- stages --------------------------------------------------------------
    def extract(self, kind, out_dir):
        marker = out_dir / "_complete"
        if marker.exists():
            return
        self.mark(f"features_{kind}", "running")
        args = ["scripts/extract_ucf_features.py", "--data", self.data, "--kind", kind,
                "--output", out_dir, "--workers", 4]
        if kind == "person":
            args += ["--detector", self.data / "weights" / "yolo11n.pt"]
        self.run(f"features {kind}", args, f"features_{kind}.log")
        marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        self.mark(f"features_{kind}", "done")

    def experiment(self, name, features, dilations):
        """Folds -> calibration -> inner models -> timing search -> evaluation."""
        runs = self.root / name
        report = self.data / "eval" / f"exp_{name}_both.json"
        if report.exists():
            return runs
        self.mark(f"exp_{name}", "running")
        common = ["--data", self.data, "--features", *features, "--dilations", *dilations]
        for k in range(FOLDS):
            if not (runs / f"fold{k}" / "held_out_scores.npz").exists():
                self.run(f"{name} fold{k}", ["scripts/train_anomaly.py", *common,
                                             "--output", runs / f"fold{k}", "--fold", k], f"{name}_train.log")
        if not (runs / "calibration.json").exists():
            self.run(f"{name} calibrate", ["scripts/calibrate_anomaly.py", "--runs",
                                           *[runs / f"fold{k}" for k in range(FOLDS)]], f"{name}_train.log")
        for k in range(FOLDS):
            for j in range(FOLDS):
                if k != j and not (runs / "inner" / f"k{k}_x{j}" / "held_out_scores.npz").exists():
                    self.run(f"{name} inner k{k} x{j}", ["scripts/train_anomaly.py", *common,
                                                         "--output", runs / "inner" / f"k{k}_x{j}",
                                                         "--fold", k, "--exclude-fold", j, "--seed", 10 * k + j],
                             f"{name}_inner.log")
        if not (runs / "tuning_realert30" / "tuning.json").exists():
            self.run(f"{name} tune", ["scripts/tune_scene_alarm.py", "--data", self.data, "--features", *features,
                                      "--predictions", self.tracks, "--runs-root", runs, "--fix", "realert_s=30",
                                      "--output", runs / "tuning_realert30",
                                      "--ensemble-dir", runs / "ensemble_realert30"], f"{name}_tune.log")
        self.run(f"{name} evaluate", ["scripts/evaluate_ucf.py", "--data", self.data, "--predictions", self.tracks,
                                      "--config", REPO / "configs" / "rules_virat_moderate.json",
                                      "--anomaly", runs / "ensemble_realert30", "--features", *features,
                                      "--alarms", "both", "--report", report], f"{name}_eval.log")
        self.mark(f"exp_{name}", "done")
        return runs

    @staticmethod
    def train_recall(runs):
        """Training-only selection metric: held-out training theft videos that alert."""
        chosen = json.loads((runs / "calibration.json").read_text())["chosen"]
        return chosen["theft_videos_alerted"] / chosen["theft_videos"]


def summarize(plan, experiments):
    rows = []
    for name, (runs, features, dilations, report) in experiments.items():
        if not report.exists():
            continue
        tuning = json.loads((runs / "tuning_realert30" / "tuning.json").read_text())
        evaluation = json.loads(report.read_text())
        cv = tuning["nested_cv"]["ensemble"]
        rows.append({
            "experiment": name,
            "features": [Path(f).name for f in features],
            "dilations": dilations,
            "train_heldout_theft_recall": round(Plan.train_recall(runs), 4),
            "cv_windows_mean_sd": cv["windows_detected_mean_sd"],
            "cv_normal_false_alerts_6h": cv["normal_false_alerts_mean_sd"][0],
            "cv_theft_video_stray": cv["theft_video_false_alerts_mean_sd"][0],
            "deployed_windows": evaluation["theft"]["windows_detected"],
            "deployed_normal_false_alerts": evaluation["normal"]["false_alerts"],
            "deployed_normal_fa_per_hour": evaluation["normal"]["false_alerts_per_hour"],
            "deployed_theft_video_stray": evaluation["theft"]["false_alerts"],
            "deployed_by_category": {c: f"{v['windows_detected']}/{v['windows']}"
                                     for c, v in evaluation["by_category"].items() if "windows" in v},
            "second_auc": evaluation["second_auc"],
            "ensemble": str(runs / "ensemble_realert30"),
        })
    (plan.root / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--root", type=Path, help="default: <data>/runs/exp")
    args = parser.parse_args()
    plan = Plan(args.data, args.root or args.data / "runs" / "exp")
    plan.tracks = args.data / "tracks" / "ucf_crime_yolo11m_640_botsort"

    lock = plan.root / "plan.lock"
    if lock.exists():
        pid = int(lock.read_text().strip() or 0)
        alive = subprocess.call(["tasklist", "/FI", f"PID eq {pid}", "/NH"], stdout=subprocess.PIPE) == 0 and \
            str(pid) in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        if alive:
            print(f"another run is active (pid {pid}); exiting")
            return 0
    lock.write_text(str(os.getpid()))
    plan.mark("state", "running")
    plan.mark("pid", os.getpid())

    feats = args.data / "features"
    clip, person, motion = feats / "ucf_clip_b16", feats / "ucf_person_b16", feats / "ucf_motion_s3d"
    experiments = {}

    def register(name, features, dilations):
        experiments[name] = (plan.root / name, features, dilations,
                             args.data / "eval" / f"exp_{name}_both.json")

    extractor = None
    try:
        # Lane B (GPU-heavy extraction) runs alongside lane A (light training).
        errors = []

        def lane_b():
            try:
                plan.extract("person", person)
                plan.extract("motion", motion)
            except Exception as error:  # reported after lane A
                errors.append(error)

        extractor = threading.Thread(target=lane_b)
        extractor.start()

        # Round 1a: longer memory on the global CLIP features.
        candidates = {"mem13": ["1", "2"], "mem61": ["1", "2", "4", "8"], "mem125": ["1", "2", "4", "8", "16"]}
        for name, dilations in candidates.items():
            register(name, [clip], dilations)
            plan.experiment(name, [clip], dilations)
        best_memory = max(candidates, key=lambda n: (round(Plan.train_recall(plan.root / n), 4), -len(candidates[n])))
        dilations = candidates[best_memory]
        plan.mark("round1_memory_choice", {"choice": best_memory, "dilations": dilations,
                                           "train_recall": {n: Plan.train_recall(plan.root / n) for n in candidates}})
        plan.log(f"round 1a: chose {best_memory} by training held-out recall")

        # Round 1b: person crops (waits for their features).
        while not (person / "_complete").exists():
            if errors or not extractor.is_alive() and not (person / "_complete").exists():
                raise RuntimeError(f"person feature extraction failed: {errors}")
            time.sleep(30)
        register("person", [clip, person], dilations)
        plan.experiment("person", [clip, person], dilations)

        # Round 2: motion, alone and with person crops.
        extractor.join()
        if errors:
            raise RuntimeError(f"feature extraction failed: {errors}")
        register("motion", [clip, motion], dilations)
        plan.experiment("motion", [clip, motion], dilations)
        register("person_motion", [clip, person, motion], dilations)
        plan.experiment("person_motion", [clip, person, motion], dilations)

        rows = summarize(plan, experiments)
        best = max(rows, key=lambda r: (r["train_heldout_theft_recall"], -len(r["features"])))
        plan.mark("recommended", {"experiment": best["experiment"], "by": "training held-out theft recall",
                                  "ensemble": best["ensemble"]})
        plan.mark("state", "done")
        plan.log(f"PLAN_DONE; recommended {best['experiment']}")
        return 0
    except Exception as error:
        plan.mark("state", f"failed: {error}")
        plan.log(f"PLAN_FAILED: {error}")
        summarize(plan, experiments)
        return 1
    finally:
        # Never release the lock while extraction is still running in this process.
        if extractor is not None and extractor.is_alive():
            plan.log("waiting for feature extraction to finish before exiting")
            extractor.join()
        if lock.exists() and lock.read_text().strip() == str(os.getpid()):
            lock.unlink()


if __name__ == "__main__":
    sys.exit(main())
