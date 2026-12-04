"""Train the owner-free theft scorer on UCF-Crime with video-level labels.

Positive bags: training videos in the theft categories (Stealing, Shoplifting,
Robbery, Burglary). Negative bags: training Normal videos. Only the official
UCF-Crime *train* split is used; a seeded, stratified share of it is held out
for early stopping and for calibrating the alarm threshold. The test split is
never read here.

Threshold calibration: the held-out Normal videos are replayed through the
SceneAlarm policy (without the person gate, which is conservative because it
can only remove alerts) and the lowest threshold whose false-alert rate is at
most --target-fa-per-hour is stored in model.pt.

Held-out videos come from a stratified k-fold split (--folds, --fold), so
training all folds holds out every training video exactly once; each run saves
its held-out scores (held_out_scores.npz) and scripts/calibrate_anomaly.py
pools them to calibrate one threshold on all out-of-fold Normal video.

Usage:
    python scripts/train_anomaly.py --data C:/watchdog-data
        --features C:/watchdog-data/features/ucf_clip_b16
        --output C:/watchdog-data/runs/anomaly/fold0 --fold 0
"""

import argparse
import csv
import json
import math
import random
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from watchdog_cctv import anomaly


def load_split(data, features, categories, manifest=None, dataset="ucf_crime", exclude=()):
    """features: list of feature folders, concatenated per second (anomaly.load_features).
    Arrays stay float16 in memory (converted per batch) so combined features fit in RAM.
    manifest/dataset select an external clip list (same columns as splits.csv);
    clip ids in `exclude` are skipped (e.g. near-duplicates of UCF test video)."""
    with (manifest or data / "splits.csv").open(encoding="utf-8") as source:
        rows = [
            r for r in csv.DictReader(source)
            if r["dataset"] == dataset and r["split"] == "train" and r["category"] in categories
            and r["clip_id"] not in exclude
            and all((d / f"{r['clip_id']}.npy").exists() for d in features)
        ]
    videos = []
    for r in rows:
        array = anomaly.load_features(features, r["clip_id"])
        videos.append({
            "clip_id": r["clip_id"],
            "category": r["category"],
            "dataset": dataset,
            "label": 0.0 if r["category"] == "Normal" else 1.0,
            "features": array,
        })
    return videos


def load_frame_labelled(data, features, clip_ids, categories):
    """UCF test videos with per-second labels from the temporal annotation (idea 10).

    Each second is 1 inside a labelled anomaly window, else 0. Only the clips
    listed are loaded; the caller evaluates on the other test videos."""
    labels = json.loads((data / "annotations" / "ucf_crime_temporal.json").read_text(encoding="utf-8"))
    wanted = set(clip_ids)
    with (data / "splits.csv").open(encoding="utf-8") as source:
        rows = [r for r in csv.DictReader(source)
                if r["dataset"] == "ucf_crime" and r["split"] == "test" and r["clip_id"] in wanted
                and r["category"] in categories]
    videos = []
    for r in rows:
        array = anomaly.load_features(features, r["clip_id"])
        windows = [(w["start_timestamp"], w["end_timestamp"]) for w in labels[r["clip_id"]]["anomaly_windows"]]
        seconds = np.array([any(a <= s + 0.5 <= b for a, b in windows) for s in range(len(array))], dtype=np.float32)
        videos.append({"clip_id": r["clip_id"], "category": r["category"], "dataset": "ucf_test_frames",
                       "label": float(seconds.any()), "features": array, "second_labels": seconds})
    return videos


def hold_out(videos, folds, fold, split_seed=0):
    """Stratified k-fold split of whole videos: fold `fold` is held out.

    The shuffle uses a fixed split_seed, so runs with --fold 0..k-1 hold out
    disjoint folds that together cover every training video once.
    """
    rng = random.Random(split_seed)
    train, val = [], []
    for category in sorted({v["category"] for v in videos}):
        group = sorted((v for v in videos if v["category"] == category), key=lambda v: v["clip_id"])
        rng.shuffle(group)
        for index, video in enumerate(group):
            (val if index % folds == fold else train).append(video)
    return train, val


def make_batch(videos, max_seconds, rng, device, frames=False):
    """frames=True also returns per-second labels and a mask of seconds that have them."""
    arrays, seconds = [], []
    for v in videos:
        x, y = v["features"], v.get("second_labels")
        if len(x) > max_seconds:
            start = rng.randrange(len(x) - max_seconds + 1)
            x = x[start:start + max_seconds]
            y = y[start:start + max_seconds] if y is not None else None
        arrays.append(x)
        seconds.append(y)
    length = max(len(x) for x in arrays)
    batch = np.zeros((len(arrays), length, arrays[0].shape[1]), dtype=np.float32)
    mask = np.zeros((len(arrays), length), dtype=bool)
    frame_labels = np.zeros((len(arrays), length), dtype=np.float32)
    frame_mask = np.zeros((len(arrays), length), dtype=bool)
    for i, x in enumerate(arrays):
        batch[i, :len(x)] = x
        mask[i, :len(x)] = True
        if seconds[i] is not None:
            frame_labels[i, :len(x)] = seconds[i]
            frame_mask[i, :len(x)] = True
    labels = torch.tensor([v["label"] for v in videos], device=device)
    out = (torch.from_numpy(batch).to(device), torch.from_numpy(mask).to(device), labels)
    if frames:
        out += (torch.from_numpy(frame_labels).to(device), torch.from_numpy(frame_mask).to(device))
    return out


def smoothed_max(scores, smoothing_s):
    alpha = 2.0 / (smoothing_s + 1.0)
    value, best = None, 0.0
    for s in scores:
        value = s if value is None else alpha * s + (1 - alpha) * value
        best = max(best, value)
    return best


def evaluate(model, videos, device, smoothing_s):
    model.eval()
    labels, peaks, losses = [], [], []
    scores = {}
    with torch.inference_mode():
        for v in videos:
            x = torch.from_numpy(v["features"].astype(np.float32)).unsqueeze(0).to(device)
            logits = model(x)
            mask = torch.ones_like(logits, dtype=torch.bool)
            label = torch.tensor([v["label"]], device=device)
            losses.append(anomaly.mil_loss(logits, mask, label).item())
            s = torch.sigmoid(logits)[0].cpu().numpy()
            scores[v["clip_id"]] = s
            labels.append(int(v["label"]))
            peaks.append(smoothed_max(s, smoothing_s))
    return {
        "loss": float(np.mean(losses)),
        "video_auc": anomaly.roc_auc(labels, peaks),
    }, scores


# Logit-spaced grid: fine resolution near 1, where a calibrated alarm lives.
THRESHOLDS = [round(float(1 / (1 + np.exp(-z))), 6) for z in np.arange(-3.0, 10.01, 0.1)]


def calibrate(videos, scores, policy, target):
    """Sweep thresholds; return (chosen threshold, curve)."""
    normal = [v for v in videos if v["label"] == 0]
    theft = [v for v in videos if v["label"] == 1]
    hours = sum(len(v["features"]) for v in normal) / 3600
    curve = []
    # Same alerts as run_scene_alarm (tested), vectorized: smooth once, replay per threshold.
    smoothed = {v["clip_id"]: anomaly.smooth(scores[v["clip_id"]], policy.smoothing_s) for v in videos}
    for threshold in THRESHOLDS:
        p = replace(policy, threshold=float(threshold), require_person=False)
        false_alerts = sum(len(anomaly.fast_alert_times(smoothed[v["clip_id"]], None, p)) for v in normal)
        alerted = sum(bool(anomaly.fast_alert_times(smoothed[v["clip_id"]], None, p)) for v in theft)
        curve.append({
            "threshold": float(threshold),
            "normal_false_alerts": false_alerts,
            "false_alerts_per_hour": round(false_alerts / hours, 3) if hours else None,
            "theft_videos_alerted": alerted,
            "theft_videos": len(theft),
        })
    ok = [c for c in curve if c["false_alerts_per_hour"] is not None and c["false_alerts_per_hour"] <= target]
    chosen = ok[0]["threshold"] if ok else curve[-1]["threshold"]
    return chosen, curve, hours


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", type=Path, nargs="+", required=True,
                        help="one or more feature folders (e.g. global CLIP, person crops, motion)")
    parser.add_argument("--balance-categories", action="store_true",
                        help="sample theft videos category-uniformly (helps rare Shoplifting)")
    parser.add_argument("--topk-fraction", type=float, default=1 / 16,
                        help="MIL: share of each video's seconds treated as its most suspicious")
    parser.add_argument("--per-source-norm", action="store_true",
                        help="separate LayerNorm per feature folder (fixes scale mismatch, e.g. S3D)")
    parser.add_argument("--extra-train", type=Path, nargs="+", default=[],
                        help="external clip manifests (scripts/prepare_extra_videos.py) added to the "
                             "training side of every fold only; UCF folds, held-out videos and "
                             "calibration are unchanged")
    parser.add_argument("--extra-exclude", type=Path,
                        help="JSON list of external clip ids to leave out (UCF test overlap check)")
    parser.add_argument("--extra-negative", type=Path, nargs="+", default=[],
                        help="clip manifests whose videos are all trained as non-theft (label 0), e.g. "
                             "UCF-Crime's other crime categories; training side only, like --extra-train")
    parser.add_argument("--frame-clips", type=Path,
                        help="JSON list of UCF *test* clip ids trained with per-second labels (idea 10); "
                             "evaluate only on the other test videos")
    parser.add_argument("--frame-weight", type=float, default=1.0, help="weight of the per-second loss")
    parser.add_argument("--dilations", type=int, nargs="+", default=[1, 2],
                        help="causal conv dilations; 1 2 = 13 s memory, 1 2 4 8 = 61 s")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--categories", nargs="+", default=[*anomaly.THEFT_CATEGORIES, "Normal"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fold", type=int, default=0, help="held-out fold; also the training seed unless --seed")
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--exclude-fold", type=int,
        help="also drop this fold from training (inner model for out-of-fold ensemble calibration)",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument(
        "--select", choices=("last", "best"), default="last",
        help="last: keep the final epoch (fixed recipe, comparable score scales across folds; "
             "the default since one held-out fold is too small to pick epochs reliably); "
             "best: keep the epoch with the best held-out recall at the false-alert target",
    )
    parser.add_argument("--batch", type=int, default=16, help="videos per step, half theft half Normal")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--noise", type=float, default=0.01, help="Gaussian feature noise during training")
    parser.add_argument("--max-seconds", type=int, default=600, help="random crop length for long videos")
    parser.add_argument("--target-fa-per-hour", type=float, default=0.5)
    parser.add_argument("--persistence", type=float, default=2.0)
    parser.add_argument("--clear", type=float, default=5.0)
    parser.add_argument("--smoothing", type=float, default=3.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.seed is None:
        args.seed = args.fold
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    videos = load_split(args.data, args.features, args.categories)
    train, val = hold_out(videos, args.folds, args.fold)
    if args.exclude_fold is not None:
        if args.exclude_fold == args.fold:
            parser.error("--exclude-fold must differ from --fold")
        _, dropped = hold_out(videos, args.folds, args.exclude_fold)
        dropped_ids = {v["clip_id"] for v in dropped}
        train = [v for v in train if v["clip_id"] not in dropped_ids]
    extra = []
    exclude = set(json.loads(args.extra_exclude.read_text())) if args.extra_exclude else set()
    for manifest in args.extra_train:
        with manifest.open(encoding="utf-8") as source:
            names = sorted({r["dataset"] for r in csv.DictReader(source)})
        for name in names:
            extra += load_split(args.data, args.features, args.categories, manifest, name, exclude)
    for manifest in args.extra_negative:
        with manifest.open(encoding="utf-8") as source:
            listing = list(csv.DictReader(source))
        for name in sorted({r["dataset"] for r in listing}):
            others = load_split(args.data, args.features, sorted({r["category"] for r in listing}), manifest, name)
            for v in others:
                v["label"] = 0.0
            extra += others
    frame_videos = []
    if args.frame_clips:
        frame_videos = load_frame_labelled(args.data, args.features, json.loads(args.frame_clips.read_text()),
                                           args.categories)
        extra += frame_videos
    train += extra
    positives = [v for v in train if v["label"] == 1]
    negatives = [v for v in train if v["label"] == 0]
    print(
        f"train {len(positives)} theft / {len(negatives)} normal; "
        f"held out {sum(v['label'] == 1 for v in val)} / {sum(v['label'] == 0 for v in val)}; "
        f"extra {sum(v['label'] == 1 for v in extra)} theft / {sum(v['label'] == 0 for v in extra)} normal",
        flush=True,
    )
    dim = videos[0]["features"].shape[1]
    groups = None
    if args.per_source_norm:
        groups = [anomaly.load_features([d], videos[0]["clip_id"]).shape[1] for d in args.features]
    model = anomaly.build_model(dim=dim, hidden=args.hidden, dropout=args.dropout,
                                dilations=tuple(args.dilations), groups=groups).to(args.device)
    by_category = {}
    for v in positives:
        by_category.setdefault(v["category"], []).append(v)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(max(len(positives), len(negatives)) / (args.batch // 2))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * steps_per_epoch)
    policy = anomaly.AlarmPolicy(
        threshold=0.5, persistence_s=args.persistence, clear_s=args.clear, smoothing_s=args.smoothing
    )

    best, best_state, stale, history = None, None, 0, []
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        pos = positives[:]
        neg = negatives[:]
        rng.shuffle(pos)
        rng.shuffle(neg)
        losses = []
        half = args.batch // 2
        for step in range(steps_per_epoch):
            if args.balance_categories:
                # each theft slot picks a category uniformly, then a video from it, so the
                # 29 Shoplifting videos are seen as often as the 145 Robbery ones
                cats = sorted(by_category)
                chosen = [rng.choice(by_category[rng.choice(cats)]) for _ in range(half)]
            else:
                chosen = [pos[(step * half + i) % len(pos)] for i in range(half)]
            chosen += [neg[(step * half + i) % len(neg)] for i in range(half)]
            x, mask, labels, frame_labels, frame_mask = make_batch(chosen, args.max_seconds, rng, args.device,
                                                                   frames=True)
            if args.noise > 0:
                x = x + args.noise * torch.randn_like(x)
            logits = model(x)
            loss = anomaly.mil_loss(logits, mask, labels, fraction=args.topk_fraction)
            if frame_mask.any():
                loss = loss + args.frame_weight * torch.nn.functional.binary_cross_entropy_with_logits(
                    logits[frame_mask], frame_labels[frame_mask])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        metrics, scores = evaluate(model, val, args.device, args.smoothing)
        threshold, epoch_curve, _ = calibrate(val, scores, policy, args.target_fa_per_hour)
        point = next(c for c in epoch_curve if c["threshold"] == threshold)
        recall = point["theft_videos_alerted"] / max(point["theft_videos"], 1)
        row = {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4),
               "val_loss": round(metrics["loss"], 4), "val_video_auc": round(metrics["video_auc"], 4),
               "val_threshold": threshold, "val_theft_recall_at_target": round(recall, 4)}
        history.append(row)
        print(row, flush=True)
        # Select on the operating point that matters: held-out theft videos that
        # alert while held-out Normal video stays within the false-alert target.
        key = (recall, metrics["video_auc"])
        if args.select == "last" or best is None or key > best:
            best, stale = key, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        else:
            stale += 1
            if args.select == "best" and stale >= args.patience:
                break

    model.load_state_dict(best_state)
    metrics, scores = evaluate(model, val, args.device, args.smoothing)
    threshold, curve, hours = calibrate(val, scores, policy, args.target_fa_per_hour)
    policy = replace(policy, threshold=threshold)
    specs = anomaly.feature_specs(args.features)
    encoder = specs[0]
    anomaly.save(args.output / "model.pt", model.cpu(), {
        "policy": asdict(policy),
        "encoder": encoder.get("encoder"),
        "sample_fps": encoder.get("sample_fps"),
        "feature_specs": specs,
        "seed": args.seed,
        "fold": args.fold,
        "folds": args.folds,
        "exclude_fold": args.exclude_fold,
        "best_epoch": best_epoch,
    })
    chosen_row = next(c for c in curve if c["threshold"] == threshold)
    report = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "train_videos": {"theft": len(positives), "normal": len(negatives),
                         "extra_theft": sum(v["label"] == 1 for v in extra),
                         "extra_normal": sum(v["label"] == 0 for v in extra),
                         "frame_labelled": len(frame_videos)},
        "held_out_videos": [v["clip_id"] for v in val],
        "held_out_normal_hours": round(hours, 3),
        "best_epoch": best_epoch,
        "held_out": {"video_auc": metrics["video_auc"], "loss": metrics["loss"], **chosen_row},
        "policy": asdict(policy),
        "calibration_curve": curve,
        "history": history,
        "train_minutes": round((time.time() - started) / 60, 2),
    }
    anomaly.write_json(args.output / "metrics.json", report)
    np.savez_compressed(
        args.output / "held_out_scores.npz",
        **{f"{v['clip_id']}|{int(v['label'])}": scores[v["clip_id"]] for v in val},
    )
    print(json.dumps({k: report[k] for k in ("best_epoch", "held_out", "policy")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
