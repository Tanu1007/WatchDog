"""Round 6: the remaining improvement ideas, one by one, best model carried forward. Resumable.

  idea 3   early-warning score (alerts up to 30 s before a window count),
           reported next to the standard score for every model; no new model
  idea 6   bigger CLIP (ViT-L/14): first for the whole frame, then also for
           the person crops
  idea 7   tracking signals (people / items / speed / proximity / exits) as an
           extra per-second feature, with and without per-source LayerNorm
  idea 9   UCF-Crime's other crime categories (training split) as non-theft
           examples: all nine, and only the five human-action ones
  idea 10  per-second labels of half of the UCF *test* videos added to
           training; each half is evaluated by the model that trained on the
           other half, and the two halves are merged into one 52-window test

Every experiment uses the same protocol as before (5 folds on the UCF train
split, pooled out-of-fold calibration <= 0.5 false alerts/h on training Normal
video, 20 inner models, timing search with re-alert 30 s and the spike path,
end-to-end test). The model carried forward is chosen on training data only:
held-out training theft recall, then Shoplifting training recall; a tie keeps
the current model. After each idea a results table with the UCF test numbers
of every model is written to <root>/results_idea<N>.md (and results_all.md).

Usage:
    python scripts/run_round6.py --data C:/watchdog-data
"""

import argparse
import csv
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plan4 = _load("plan4", "run_shoplift_plan.py")
early = _load("early", "early_warning.py")
Plan, plan3, FOLDS = plan4.Plan, plan4.plan3, plan4.FOLDS
checkpoint, finish, category_recall = plan4.checkpoint, plan4.finish, plan4.category_recall

THEFT = ("Stealing", "Shoplifting", "Robbery", "Burglary")
OTHER = ("Abuse", "Arrest", "Arson", "Assault", "Explosion", "Fighting", "RoadAccidents", "Shooting", "Vandalism")
HUMAN = ("Abuse", "Arrest", "Assault", "Fighting", "Vandalism")
FEATURES = {  # folder -> (kind, CLIP model)
    "ucf_clip_b16": ("clip", "ViT-B-16"), "ucf_person_b16": ("person", "ViT-B-16"),
    "ucf_clip_l14": ("clip", "ViT-L-14"), "ucf_person_l14": ("person", "ViT-L-14"),
    "ucf_track": ("track", None),
}


def extract(plan, folder, manifest=None, dataset="ucf_crime", categories=(*THEFT, "Normal"), splits=("train", "test")):
    key = f"feat_{folder}_{dataset}"
    if checkpoint(plan, key):
        return
    kind, model = FEATURES[folder]
    plan.mark(f"stage_{key}", "running")
    args = ["scripts/extract_ucf_features.py", "--data", plan.data, "--kind", kind,
            "--output", plan.data / "features" / folder, "--workers", 4,
            "--dataset", dataset, "--splits", *splits, "--categories", *categories]
    if manifest:
        args += ["--manifest", manifest]
    if model:
        args += ["--clip-model", model]
    if kind in ("person", "track"):
        args += ["--detector", plan.data / "weights" / "yolo11n.pt"]
    plan.run(f"features {folder} ({dataset})", args, f"features_{folder}.log")
    finish(plan, key)


PARALLEL = 3  # small models: several train side by side on the one GPU (same seeds, same results)


def run_parallel(plan, jobs):
    """jobs: [(label, args, log)]; runs up to PARALLEL at once; raises if any failed."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(PARALLEL) as pool:
        futures = [pool.submit(plan.run, *job) for job in jobs]
    errors = [f.exception() for f in futures if f.exception() is not None]
    if errors:
        raise RuntimeError(f"{len(errors)} training job(s) failed: {errors[0]}")


def experiment(plan, name, features, options, clips=None):
    """Folds -> calibration -> inner models -> timing search -> test; skipped parts already done."""
    runs = plan.root / name
    report = plan.data / "eval" / f"exp6_{name}_both.json"
    if report.exists():
        return runs, report
    plan.mark(f"exp_{name}", "running")
    common = ["--data", plan.data, "--features", *features, "--dilations", "1", "2", *options]
    run_parallel(plan, [(f"{name} fold{k}", ["scripts/train_anomaly.py", *common, "--output", runs / f"fold{k}",
                                             "--fold", k], f"{name}_fold{k}.log")
                        for k in range(FOLDS) if not (runs / f"fold{k}" / "held_out_scores.npz").exists()])
    if not (runs / "calibration.json").exists():
        plan.run(f"{name} calibrate", ["scripts/calibrate_anomaly.py", "--runs",
                                       *[runs / f"fold{k}" for k in range(FOLDS)]], f"{name}_train.log")
    run_parallel(plan, [(f"{name} inner k{k} x{j}", ["scripts/train_anomaly.py", *common,
                                                     "--output", runs / "inner" / f"k{k}_x{j}", "--fold", k,
                                                     "--exclude-fold", j, "--seed", 10 * k + j],
                         f"{name}_inner_k{k}x{j}.log")
                        for k in range(FOLDS) for j in range(FOLDS)
                        if k != j and not (runs / "inner" / f"k{k}_x{j}" / "held_out_scores.npz").exists()])
    only = ["--clips", clips] if clips else []
    if not (runs / "tuning_spike" / "tuning.json").exists():
        plan.run(f"{name} tune", ["scripts/tune_scene_alarm.py", "--data", plan.data, "--features", *features,
                                  "--predictions", plan.tracks, "--runs-root", runs, "--fix", "realert_s=30",
                                  "--spike", "--output", runs / "tuning_spike",
                                  "--ensemble-dir", runs / "ensemble_spike", *only], f"{name}_tune.log")
    plan.run(f"{name} evaluate", ["scripts/evaluate_ucf.py", "--data", plan.data, "--predictions", plan.tracks,
                                  "--config", REPO / "configs" / "rules_virat_moderate.json",
                                  "--anomaly", runs / "ensemble_spike", "--features", *features,
                                  "--alarms", "both", "--report", report, *only], f"{name}_eval.log")
    plan.mark(f"exp_{name}", "done")
    return runs, report


def shop(text):
    hit, total = text.split("/")
    return int(hit) / max(int(total), 1)


def make_row(name, runs, features, options, report):
    row = plan3.row(name, runs, features, options, report)
    row["train_options"] = [Path(x).name if isinstance(x, Path) else str(x) for x in options]
    row["train_recall_by_category"] = category_recall(runs)
    row["early_warning_30s"] = early.early_summary(json.loads(report.read_text(encoding="utf-8")))
    return row


def candidate(name, runs, features, options, row):
    return {"name": name, "runs": str(runs), "features": [str(f) for f in features],
            "options": [str(o) for o in options], "row": row}


def key(c):
    r = c["row"]
    return (r["train_heldout_theft_recall"], shop(r["train_recall_by_category"].get("Shoplifting", "0/1")))


def results_table(plan, idea, title, best_before, tried, best_after, note=""):
    lines = [f"## Idea {idea}: {title}", "",
             "| Model | Features | Options | Train thefts alerted | Train Shoplifting | Nested CV windows (of 52) "
             "| Test windows (of 52) | Test with 30 s early warning | Shoplifting test (standard / early) "
             "| Normal FA/h | Stray alerts (standard / early) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in [best_before, *tried]:
        r, e = c["row"], c["row"]["early_warning_30s"]
        shop_early = e["by_category"].get("Shoplifting", {})
        mark = " (carried in)" if c is best_before else ""
        mark += " **(kept)**" if c["name"] == best_after["name"] else ""
        lines.append(
            f"| {c['name']}{mark} | {', '.join(Path(f).name for f in c['features'])} | "
            f"{' '.join(r['train_options']) or '-'} | {r['train_heldout_theft_recall']:.3f} | "
            f"{r['train_recall_by_category'].get('Shoplifting', '-')} | {r['cv_windows_mean_sd'][0]} ± "
            f"{r['cv_windows_mean_sd'][1]} | {r['deployed_windows']} | {e['windows_early']} | "
            f"{r['deployed_by_category'].get('Shoplifting', '-')} / {shop_early.get('early', '-')} | "
            f"{r['deployed_normal_fa_per_hour']} | {r['deployed_theft_video_stray']} / {e['stray_early']} |")
    lines += ["", f"Carried forward (training-only choice): **{best_after['name']}**.", note, ""]
    text = "\n".join(lines) + "\n"
    (plan.root / f"results_idea{idea}.md").write_text(text, encoding="utf-8")
    with (plan.root / "results_all.md").open("a", encoding="utf-8") as out:
        out.write(text + "\n")
    plan.log(f"IDEA{idea}_RESULTS best={best_after['name']} (see results_idea{idea}.md)")


def choose(plan, idea, title, best, tried, note=""):
    winner = best
    for c in tried:
        if key(c) > key(winner):
            winner = c
    results_table(plan, idea, title, best, tried, winner, note)
    plan.mark("best", winner)
    plan.mark(f"idea{idea}", {"tried": [c["name"] for c in tried], "kept": winner["name"]})
    finish(plan, f"idea{idea}")
    return winner


def other_manifests(data):
    """ucf_other_splits.csv (all nine other categories) and ucf_other_human_splits.csv, train split only."""
    root = data / "raw" / "ucf_crime" / "UCF_Crimes"
    listing = (root / "Anomaly_Detection_splits" / "Anomaly_Train.txt").read_text().split()
    rows = []
    for entry in listing:
        folder, filename = entry.split("/")
        video = root / "Videos" / entry
        if folder in OTHER and video.exists():
            rows.append({"dataset": "ucf_other", "clip_id": filename.removesuffix(".mp4"), "split": "train",
                         "category": folder, "video_path": video.relative_to(data).as_posix(),
                         "video_bytes": video.stat().st_size, "annotation_path": "", "source": "UCF-Crime train"})
    paths = {}
    for name, cats in (("ucf_other", OTHER), ("ucf_other_human", HUMAN)):
        paths[name] = data / f"{name}_splits.csv"
        with paths[name].open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(r for r in rows if r["category"] in cats)
    return paths, len(rows)


def test_halves(data, path):
    """Stratified, seeded halves of the UCF test theft + Normal videos (idea 10)."""
    if path.exists():
        return json.loads(path.read_text())
    import random

    with (data / "splits.csv").open(encoding="utf-8") as source:
        rows = [r for r in csv.DictReader(source)
                if r["dataset"] == "ucf_crime" and r["split"] == "test" and r["category"] in (*THEFT, "Normal")]
    rng, halves = random.Random(6), [[], []]
    for category in sorted({r["category"] for r in rows}):
        clips = sorted(r["clip_id"] for r in rows if r["category"] == category)
        rng.shuffle(clips)
        for i, clip in enumerate(clips):
            halves[i % 2].append(clip)
    path.write_text(json.dumps(halves) + "\n")
    return halves


def merged_frame_row(plan, best, halves_paths):
    """Idea 10: model h trains on half h's per-second labels and is tested on the other half."""
    evaluate_ucf = _load("evaluate_ucf", "evaluate_ucf.py")
    features = [Path(f) for f in best["features"]]
    parts = []
    for h in (0, 1):
        options = [*best["options"], "--frame-clips", halves_paths[h]]
        runs, report = experiment(plan, f"frame_h{h}", features, options, clips=halves_paths[1 - h])
        parts.append((runs, json.loads(report.read_text(encoding="utf-8")),
                      json.loads((runs / "tuning_spike" / "tuning.json").read_text())))
    per_clip = parts[0][1]["per_clip"] + parts[1][1]["per_clip"]
    merged = {"tolerance_seconds": 2.0, "per_clip": per_clip,
              "theft": evaluate_ucf.summarize(per_clip, "theft"), "normal": evaluate_ucf.summarize(per_clip, "normal"),
              "by_category": {c: evaluate_ucf.summarize([r for r in per_clip if r["category"] == c],
                                                        "normal" if c == "Normal" else "theft")
                              for c in (*THEFT, "Normal")},
              "second_auc_halves": [p[1]["second_auc"] for p in parts]}
    (plan.data / "eval" / "exp6_frame_merged_both.json").write_text(json.dumps(merged, indent=1) + "\n")
    cv = [p[2]["nested_cv"]["ensemble"] for p in parts]
    recall = statistics.mean(Plan.train_recall(p[0]) for p in parts)
    shop_train = [category_recall(p[0]).get("Shoplifting", "0/1") for p in parts]
    hits = sum(int(s.split("/")[0]) for s in shop_train)
    row = {
        "experiment": "frame (halves merged)", "features": [f.name for f in features],
        "train_options": [*[Path(o).name for o in best["options"]], "--frame-clips <other half>"],
        "train_heldout_theft_recall": round(recall, 4),
        "train_recall_by_category": {"Shoplifting": f"{round(hits / 2)}/{shop_train[0].split('/')[1]}"},
        "cv_windows_mean_sd": [round(sum(c["windows_detected_mean_sd"][0] for c in cv), 2),
                               round(sum(c["windows_detected_mean_sd"][1] for c in cv), 2)],
        "cv_normal_false_alerts_6h": round(sum(c["normal_false_alerts_mean_sd"][0] for c in cv), 2),
        "deployed_windows": merged["theft"]["windows_detected"],
        "deployed_normal_fa_per_hour": merged["normal"]["false_alerts_per_hour"],
        "deployed_theft_video_stray": merged["theft"]["false_alerts"],
        "deployed_by_category": {c: f"{v['windows_detected']}/{v['windows']}"
                                 for c, v in merged["by_category"].items() if "windows" in v},
        "second_auc": round(statistics.mean(merged["second_auc_halves"]), 4),
        "early_warning_30s": early.early_summary(merged),
        "ensembles": [str(p[0] / "ensemble_spike") for p in parts],
    }
    return candidate("frame", plan.root / "frame_h0", features, [*best["options"], "--frame-clips"], row)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    data = args.data
    plan = Plan(data, data / "runs" / "exp6")
    plan.tracks = data / "tracks" / "ucf_crime_yolo11m_640_botsort"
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
    plan.log("round 6 (remaining ideas 3, 6, 7, 9, 10) started or resumed")
    feats = data / "features"
    download = None
    try:
        # the other-category videos (idea 9) download in the background while the GPU works
        if not checkpoint(plan, "download_other"):
            (plan.root / "logs").mkdir(exist_ok=True)
            download = subprocess.Popen(
                [sys.executable, "-u", "scripts/download_ucf_subset.py", "--output", data / "raw" / "ucf_crime",
                 "--only-categories", *OTHER], cwd=REPO,
                stdout=(plan.root / "logs" / "download_other.log").open("a"), stderr=subprocess.STDOUT)
            plan.log("download of the other UCF categories running in the background")

        best = plan.status.get("best")
        if best is None:
            current = data / "runs" / "exp" / "person"
            features = [feats / "ucf_clip_b16", feats / "ucf_person_b16"]
            row = make_row("current (person)", current, features, [], data / "eval" / "exp3_person_spike_both.json")
            best = candidate("current (person)", current, features, [], row)
            plan.mark("best", best)

        # idea 3: early warning (scoring only)
        if not checkpoint(plan, "idea3"):
            e = best["row"]["early_warning_30s"]
            note = (f"Scoring only, no new model: with alerts up to 30 s before a window counted, the current model "
                    f"catches {e['windows_early']}/52 instead of {e['windows_standard']}/52, and stray alerts in "
                    f"theft videos fall from {e['stray_standard']} to {e['stray_early']}. Normal-video false "
                    f"alerts are unchanged. Reported for every model from here on.")
            best = choose(plan, 3, "early-warning score", best, [], note)

        # tracking features (idea 7) are extracted in the background while idea 6 trains
        track_thread = None
        if not checkpoint(plan, "feat_ucf_track_ucf_crime"):
            import threading

            def track_features():
                try:
                    extract(plan, "ucf_track")
                except Exception as error:  # idea 7 extracts again (resumes) and reports a real failure
                    plan.log(f"background track features stopped: {error}")

            track_thread = threading.Thread(target=track_features, daemon=True)

        # idea 6: ViT-L/14
        if not checkpoint(plan, "idea6"):
            tried = []
            swap = {"ucf_clip_b16": "ucf_clip_l14"}
            note = ""
            for name, mapping in (("l14_frame", swap), ("l14_frame_person", {**swap, "ucf_person_b16": "ucf_person_l14"})):
                features = [feats / mapping.get(Path(f).name, Path(f).name) for f in best["features"]]
                if name == "l14_frame_person" and not (key(tried[0]) > key(best)):
                    # speed-up agreed with the user: person crops with ViT-L/14 (the longest
                    # extraction) only when ViT-L/14 on the whole frame wins on training data
                    note = ("l14_frame_person was skipped: ViT-L/14 on the whole frame did not beat the carried-in "
                            "model on training data, so the ViT-L/14 person crops (about 5 h) were not extracted.")
                    plan.mark("skip_person_l14", True)
                    plan.log("skip l14_frame_person (whole-frame ViT-L/14 did not win on training data)")
                    break
                for f in features:
                    extract(plan, f.name)
                if track_thread is not None and not track_thread.is_alive() and not track_thread.ident:
                    track_thread.start()
                runs, report = experiment(plan, name, features, best["options"])
                tried.append(candidate(name, runs, features, best["options"],
                                       make_row(name, runs, features, best["options"], report)))
            best = choose(plan, 6, "bigger CLIP (ViT-L/14)", best, tried, note)

        # idea 7: tracking signals
        if not checkpoint(plan, "idea7"):
            if track_thread is not None and track_thread.ident:
                track_thread.join()
            extract(plan, "ucf_track")
            features = [*[Path(f) for f in best["features"]], feats / "ucf_track"]
            tried = []
            for name, options in (("track", best["options"]),
                                  ("track_norm", [*best["options"], "--per-source-norm"])):
                options = list(dict.fromkeys(options))
                runs, report = experiment(plan, name, features, options)
                tried.append(candidate(name, runs, features, options, make_row(name, runs, features, options, report)))
            best = choose(plan, 7, "tracking signals", best, tried)

        # idea 9: other crime categories as non-theft
        if not checkpoint(plan, "idea9"):
            if not checkpoint(plan, "download_other"):
                if download is not None:
                    download.wait()
                plan.run("download other categories", ["scripts/download_ucf_subset.py", "--output",
                                                       data / "raw" / "ucf_crime", "--only-categories", *OTHER],
                         "download_other.log")
                finish(plan, "download_other")
            manifests, count = other_manifests(data)
            plan.log(f"{count} other-category training videos")
            features = [Path(f) for f in best["features"]]
            for f in features:
                extract(plan, f.name, manifests["ucf_other"], "ucf_other", OTHER, ("train",))
            tried = []
            for name, manifest in (("other_all", manifests["ucf_other"]), ("other_human", manifests["ucf_other_human"])):
                options = [*best["options"], "--extra-negative", manifest]
                runs, report = experiment(plan, name, features, options)
                tried.append(candidate(name, runs, features, options, make_row(name, runs, features, options, report)))
            best = choose(plan, 9, "other crime categories as non-theft", best, tried)

        # idea 10: per-second labels from half of the test videos
        if not checkpoint(plan, "idea10"):
            halves = test_halves(data, plan.root / "test_halves.json")
            paths = []
            for h in (0, 1):
                paths.append(plan.root / f"test_half{h}.json")
                paths[h].write_text(json.dumps(halves[h]) + "\n")
            frame = merged_frame_row(plan, best, paths)
            note = ("Each half of the test videos was scored by the model trained on the other half's per-second "
                    "labels; the table merges both halves (52 windows). Its training recall is the mean of the two "
                    "models. A model trained on all test labels would leave no untouched test set, so it is not built.")
            best = choose(plan, 10, "per-second labels (test halves)", best, [frame], note)

        plan.mark("state", "done")
        plan.log(f"ROUND6_DONE; carried forward: {best['name']}")
        return 0
    except Exception as error:
        plan.mark("state", f"failed: {error}")
        plan.log(f"ROUND6_FAILED: {error}")
        return 1
    finally:
        if lock.exists() and lock.read_text().strip() == str(os.getpid()):
            lock.unlink()


if __name__ == "__main__":
    sys.exit(main())
