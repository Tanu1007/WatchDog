"""Round 7: ViT-L/14 person crops and CLIP text-prompt features, with confidence intervals. Resumable.

  idea 1  ViT-L/14 on the person crops too (round 6 skipped this ~5 h
          extraction because the whole-frame ViT-L/14 model lost the
          training-only rule; it is now the default)
  idea 2  CLIP text-prompt features: per second, how much the whole frame and
          the person crops look like theft vs ordinary-scene prompts
          (scripts/build_text_features.py), with and without per-source
          LayerNorm. A zero-shot diagnostic of the prompts alone is logged.
  idea 3  every model is compared with the model carried in by a paired
          bootstrap over test videos and an exact McNemar test
          (watchdog_cctv.significance), strict and with 30 s early warning

Starting point: the current default, l14_frame (whole-frame CLIP ViT-L/14 +
ViT-B/16 person crops) with timing tuned for 30 s early warning
(runs/exp6/l14_frame/ensemble_early30). Every new model follows the same
protocol: 5 folds on the UCF train split, pooled out-of-fold calibration at
<= 0.5 false alerts/h on training Normal video, 20 inner models, timing search
with re-alert 30 s, the spike path and --early-warning 30, then the UCF test.

The model carried forward is chosen on training data only (held-out training
theft recall, then Shoplifting training recall; a tie keeps the current one).
Test numbers and their intervals are reported, never used for the choice.
Results: <data>/runs/exp7/results_idea<N>.md, results_all.md, summary.json.

Usage:
    python scripts/run_round7.py --data C:/watchdog-data
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from watchdog_cctv import significance  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


r6 = _load("round6", "run_round6.py")
Plan, FOLDS, checkpoint, finish = r6.Plan, r6.FOLDS, r6.checkpoint, r6.finish
EARLY = 30.0

# CLIP activation. Recent open_clip builds "ViT-L-14" + "openai" with plain GELU and only warns
# ("QuickGELU mismatch"); OpenAI trained these weights with QuickGELU. On UCF frames the two give
# feature cosine 0.94 (ViT-L/14) / 0.97 (ViT-B/16). Round 6 (runs/exp6) used GELU, so on that machine
# round 7 keeps GELU to stay comparable; anywhere else everything is rebuilt with the "-quickgelu"
# models into new folders (suffix q), so the two kinds of features never mix.
r6.FEATURES.update({"ucf_clip_l14q": ("clip", "ViT-L-14-quickgelu"),
                    "ucf_person_b16q": ("person", "ViT-B-16-quickgelu"),
                    "ucf_person_l14q": ("person", "ViT-L-14-quickgelu")})
SUFFIX = "early30"


def tune_and_evaluate(plan, name, runs, features, report):
    if not (runs / f"tuning_{SUFFIX}" / "tuning.json").exists():
        plan.run(f"{name} tune", ["scripts/tune_scene_alarm.py", "--data", plan.data, "--features", *features,
                                  "--predictions", plan.tracks, "--runs-root", runs, "--fix", "realert_s=30",
                                  "--spike", "--early-warning", EARLY, "--output", runs / f"tuning_{SUFFIX}",
                                  "--ensemble-dir", runs / f"ensemble_{SUFFIX}"], f"{name}_tune.log")
    if not report.exists():
        plan.run(f"{name} evaluate", ["scripts/evaluate_ucf.py", "--data", plan.data, "--predictions", plan.tracks,
                                      "--config", REPO / "configs" / "rules_virat_moderate.json",
                                      "--anomaly", runs / f"ensemble_{SUFFIX}", "--features", *features,
                                      "--alarms", "both", "--early-warning", EARLY, "--report", report],
                 f"{name}_eval.log")


def experiment(plan, name, features, options):
    """Folds -> calibration -> inner models -> timing search -> test; finished parts are skipped."""
    runs = plan.root / name
    report = plan.data / "eval" / f"exp7_{name}_{SUFFIX}.json"
    if report.exists():
        return runs, report
    plan.mark(f"exp_{name}", "running")
    common = ["--data", plan.data, "--features", *features, "--dilations", "1", "2", *options]
    r6.run_parallel(plan, [(f"{name} fold{k}", ["scripts/train_anomaly.py", *common, "--output", runs / f"fold{k}",
                                                "--fold", k], f"{name}_fold{k}.log")
                           for k in range(FOLDS) if not (runs / f"fold{k}" / "held_out_scores.npz").exists()])
    if not (runs / "calibration.json").exists():
        plan.run(f"{name} calibrate", ["scripts/calibrate_anomaly.py", "--runs",
                                       *[runs / f"fold{k}" for k in range(FOLDS)]], f"{name}_train.log")
    r6.run_parallel(plan, [(f"{name} inner k{k} x{j}", ["scripts/train_anomaly.py", *common,
                                                        "--output", runs / "inner" / f"k{k}_x{j}", "--fold", k,
                                                        "--exclude-fold", j, "--seed", 10 * k + j],
                            f"{name}_inner_k{k}x{j}.log")
                           for k in range(FOLDS) for j in range(FOLDS)
                           if k != j and not (runs / "inner" / f"k{k}_x{j}" / "held_out_scores.npz").exists()])
    tune_and_evaluate(plan, name, runs, features, report)
    plan.mark(f"exp_{name}", "done")
    return runs, report


def counts(report):
    """Strict and early-warning numbers, re-scored from the raw alert times."""
    out = {}
    for label, early in (("strict", 0.0), ("early30", EARLY)):
        outcomes = significance.clip_outcomes(report, early)
        t = significance.totals(outcomes, list(outcomes))
        out[label] = {"windows": t["detected"], "of": t["windows"], "stray": t["stray"],
                      "by_category": significance.by_category(outcomes)}
    return out


def vs(base_report, report):
    """Paired bootstrap + McNemar against the carried-in model, both ways of counting."""
    out = {}
    for label, early in (("strict", 0.0), ("early30", EARLY)):
        c = significance.compare(base_report, report, early, n=10000, seed=0)
        w = c["bootstrap"]["metrics"]["windows"]
        out[label] = {"diff": w["diff"], "interval": w["diff_interval"], "p_better": w["p_b_better"],
                      "only_base": c["mcnemar"]["only_a"], "only_new": c["mcnemar"]["only_b"],
                      "mcnemar_p": c["mcnemar"]["p"],
                      "stray_diff": c["bootstrap"]["metrics"]["stray"]["diff"],
                      "stray_interval": c["bootstrap"]["metrics"]["stray"]["diff_interval"]}
    return out


def make_row(name, runs, features, options, report_path, base_report=None):
    tuning = json.loads((runs / f"tuning_{SUFFIX}" / "tuning.json").read_text())
    report = json.loads(report_path.read_text(encoding="utf-8"))
    cv = tuning["nested_cv"]["ensemble"]
    row = {
        "experiment": name,
        "features": [Path(f).name for f in features],
        "train_options": [Path(o).name if isinstance(o, Path) else str(o) for o in options],
        "train_heldout_theft_recall": round(Plan.train_recall(runs), 4),
        "train_recall_by_category": r6.category_recall(runs),
        "cv_windows_early30_mean_sd": cv["windows_detected_mean_sd"],
        "cv_normal_false_alerts_6h": cv["normal_false_alerts_mean_sd"][0],
        "deployed_policy": tuning["deployment"]["ensemble"]["policy"],
        "test": counts(report),
        "normal_false_alerts": report["normal"]["false_alerts"],
        "normal_fa_per_hour": report["normal"]["false_alerts_per_hour"],
        "second_auc": report["second_auc"],
        "report": str(report_path),
        "ensemble": str(runs / f"ensemble_{SUFFIX}"),
    }
    if base_report is not None:
        row["vs_carried_in"] = vs(base_report, report)
    return row


def candidate(name, runs, features, options, report, row):
    return {"name": name, "runs": str(runs), "features": [str(f) for f in features],
            "options": [str(o) for o in options], "report": str(report), "row": row}


def fmt_vs(v):
    if v is None:
        return "-"
    return (f"{v['diff']:+.0f} [{v['interval'][0]:+.0f}, {v['interval'][1]:+.0f}], "
            f"McNemar {v['only_base']}/{v['only_new']} p={v['mcnemar_p']:.2f}")


def results_table(plan, idea, title, best_before, tried, best_after, note=""):
    lines = [f"## Idea {idea}: {title}", "",
             "| Model | Features | Options | Train thefts alerted | Train Shoplifting | Nested CV windows, 30 s early "
             "(of 52) | Test windows strict / 30 s early | Shoplifting test strict / early | Normal FA/h "
             "| Stray alerts strict / early | vs carried in, strict: diff [95%], McNemar | "
             "vs carried in, 30 s early |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in [best_before, *tried]:
        r = c["row"]
        s, e = r["test"]["strict"], r["test"]["early30"]
        mark = " (carried in)" if c is best_before else ""
        mark += " **(kept)**" if c["name"] == best_after["name"] else ""
        comparison = r.get("vs_carried_in") or {}
        lines.append(
            f"| {c['name']}{mark} | {', '.join(r['features'])} | {' '.join(r['train_options']) or '-'} | "
            f"{r['train_heldout_theft_recall']:.3f} | {r['train_recall_by_category'].get('Shoplifting', '-')} | "
            f"{r['cv_windows_early30_mean_sd'][0]} ± {r['cv_windows_early30_mean_sd'][1]} | "
            f"{s['windows']} / {e['windows']} | {s['by_category'].get('Shoplifting', '-')} / "
            f"{e['by_category'].get('Shoplifting', '-')} | {r['normal_fa_per_hour']} | {s['stray']} / {e['stray']} | "
            f"{fmt_vs(comparison.get('strict'))} | {fmt_vs(comparison.get('early30'))} |")
    lines += ["", f"Carried forward (training-only choice): **{best_after['name']}**.",
              "Intervals: paired bootstrap over test videos within each category (10,000 resamples); McNemar: "
              "windows only the carried-in / only the new model catches. A difference is established only when "
              "the interval excludes 0 and McNemar p < 0.05; neither covers training randomness (fold models of "
              "one recipe differ by up to 6 windows).", note, ""]
    text = "\n".join(lines) + "\n"
    (plan.root / f"results_idea{idea}.md").write_text(text, encoding="utf-8")
    with (plan.root / "results_all.md").open("a", encoding="utf-8") as out:
        out.write(text + "\n")
    plan.log(f"IDEA{idea}_RESULTS best={best_after['name']} (see results_idea{idea}.md)")


def choose(plan, idea, title, best, tried, note=""):
    winner = best
    for c in tried:
        if r6.key(c) > r6.key(winner):
            winner = c
    results_table(plan, idea, title, best, tried, winner, note)
    plan.mark("best", winner)
    plan.mark(f"idea{idea}", {"tried": [c["name"] for c in tried], "kept": winner["name"]})
    finish(plan, f"idea{idea}")
    return winner


def text_folder(plan, source):
    """features/ucf_text_<source folder>, built once from the source folder."""
    source = Path(source)
    output = source.parent / f"ucf_text_{source.name.removeprefix('ucf_')}"
    key = f"text_{output.name}"
    if not checkpoint(plan, key):
        plan.mark(f"stage_{key}", "running")
        plan.run(f"text features from {source.name}", ["scripts/build_text_features.py", "--source", source,
                                                       "--output", output, "--diagnose", plan.data],
                 f"{output.name}.log")
        log = (plan.root / "logs" / f"{output.name}.log").read_text(encoding="utf-8").splitlines()
        zero_shot = [line.split(" ", 1)[1] for line in log if line.startswith("ZERO_SHOT ")]
        if zero_shot:
            plan.mark(f"zero_shot_{output.name}", json.loads(zero_shot[-1]))
        finish(plan, key)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    data = args.data
    plan = Plan(data, data / "runs" / "exp7")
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
    plan.log("round 7 (ViT-L/14 person crops, text prompts, intervals) started or resumed")
    feats = data / "features"
    try:
        round6_here = (data / "runs" / "exp6" / "l14_frame" / "calibration.json").exists()
        q = plan.status.setdefault("clip_suffix", "" if round6_here else "q")
        plan.mark("clip_activation", "QuickGELU" if q else "GELU (as round 6)")
        best = plan.status.get("best")
        if best is None:
            features = [feats / f"ucf_clip_l14{q}", feats / f"ucf_person_b16{q}"]
            runs = data / "runs" / "exp6" / "l14_frame"
            if not q:  # the machine that ran round 6
                report = data / "eval" / "l14_frame_early30_early30.json"
                tune_and_evaluate(plan, "l14_frame", runs, features, report)
            else:  # elsewhere: rebuild the default with the same recipe (exp7/l14_frame)
                for f in features:
                    r6.extract(plan, f.name)
                runs, report = experiment(plan, "l14_frame", features, [])
            row = make_row("current (l14_frame)", runs, features, [], report)
            best = candidate("current (l14_frame)", runs, features, [], report, row)
            plan.mark("best", best)

        # idea 1: ViT-L/14 person crops
        if not checkpoint(plan, "idea1"):
            r6.extract(plan, f"ucf_person_l14{q}")
            base = json.loads(Path(best["report"]).read_text(encoding="utf-8"))
            features = [feats / f"ucf_clip_l14{q}", feats / f"ucf_person_l14{q}"]
            options = [o for o in best["options"]]
            runs, report = experiment(plan, "l14_person", features, options)
            tried = [candidate("l14_person", runs, features, options, report,
                               make_row("l14_person", runs, features, options, report, base))]
            best = choose(plan, 1, "ViT-L/14 person crops", best, tried)

        # idea 2: CLIP text-prompt features from the whole frame and the person crops
        if not checkpoint(plan, "idea2"):
            frame_source, person_source = (Path(f) for f in best["features"][:2])
            text = [text_folder(plan, frame_source), text_folder(plan, person_source)]
            base = json.loads(Path(best["report"]).read_text(encoding="utf-8"))
            features = [frame_source, person_source, *text]
            tried = []
            for name, options in (("text", list(best["options"])),
                                  ("text_norm", list(dict.fromkeys([*best["options"], "--per-source-norm"])))):
                runs, report = experiment(plan, name, features, options)
                tried.append(candidate(name, runs, features, options, report,
                                       make_row(name, runs, features, options, report, base)))
            zero = {k.removeprefix("zero_shot_"): v for k, v in plan.status.items() if k.startswith("zero_shot_")}
            note = ("Zero-shot check (information only; the theft-prompt probability alone on the UCF test split): "
                    + "; ".join(f"{k}: per-second AUROC {v['second_auc']}, video AUROC {v['video_auc_peak']}"
                                for k, v in zero.items()) + ".") if zero else ""
            best = choose(plan, 2, "CLIP text-prompt features", best, tried, note)

        summary = {k: v for k, v in plan.status.items() if k.startswith(("idea", "zero_shot_"))}
        summary["best"] = best
        (plan.root / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        plan.mark("state", "done")
        plan.log(f"ROUND7_DONE; carried forward: {best['name']}")
        return 0
    except Exception as error:
        plan.mark("state", f"failed: {error}")
        plan.log(f"ROUND7_FAILED: {error}")
        return 1
    finally:
        if lock.exists() and lock.read_text().strip() == str(os.getpid()):
            lock.unlink()


if __name__ == "__main__":
    sys.exit(main())
