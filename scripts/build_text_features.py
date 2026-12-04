"""Build CLIP text-prompt features from an existing per-second feature folder (resumable).

For every <clip_id>.npy in --source (whole-frame CLIP or person-crop CLIP
features from extract_ucf_features.py), writes <output>/<clip_id>.npy:
float16 [seconds, K + 1], the softmax over K theft and normal prompts at
CLIP's logit scale plus the total theft-prompt probability (see
watchdog_cctv.features.text_features). No video is decoded; only the CLIP
text encoder of the source's model is loaded, once. encoder.json stores the
prompts and their embeddings, so a trained model computes the same feature
live from the source vector.

--diagnose DATA prints, for information only, how well the theft-prompt
probability alone ranks seconds of the UCF test split (per-second AUROC
against the temporal labels) and theft vs Normal videos (video AUROC of the
peak). It is never used to choose anything.

Usage:
    python scripts/build_text_features.py --source C:/watchdog-data/features/ucf_clip_l14
        --output C:/watchdog-data/features/ucf_text_clip_l14 [--diagnose C:/watchdog-data]
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from watchdog_cctv import anomaly
from watchdog_cctv import features as feature_module


def diagnose(data, output, theft_column):
    labels = json.loads((data / "annotations" / "ucf_crime_temporal.json").read_text(encoding="utf-8"))
    with (data / "splits.csv").open(encoding="utf-8") as source:
        rows = [r for r in csv.DictReader(source)
                if r["dataset"] == "ucf_crime" and r["split"] == "test"
                and r["category"] in (*anomaly.THEFT_CATEGORIES, "Normal") and (output / f"{r['clip_id']}.npy").exists()]
    second_labels, second_scores, video_labels, video_scores = [], [], [], []
    for r in rows:
        theft = np.load(output / f"{r['clip_id']}.npy")[:, theft_column].astype(np.float32)
        windows = [(w["start_timestamp"], w["end_timestamp"]) for w in labels[r["clip_id"]]["anomaly_windows"]]
        second_labels += [any(a <= s + 0.5 <= b for a, b in windows) for s in range(len(theft))]
        second_scores += theft.tolist()
        video_labels.append(int(r["category"] != "Normal"))
        video_scores.append(float(anomaly.smooth(theft, 3.0).max()) if len(theft) else 0.0)
    return {"test_videos": len(rows),
            "second_auc": round(anomaly.roc_auc(second_labels, second_scores), 4),
            "video_auc_peak": round(anomaly.roc_auc(video_labels, video_scores), 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="feature folder with encoder.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompts", type=Path,
                        help='JSON {"theft": [...], "normal": [...]} (default: features.THEFT/NORMAL_PROMPTS)')
    parser.add_argument("--diagnose", type=Path, metavar="DATA", help="print zero-shot test AUROC (information only)")
    args = parser.parse_args()
    import torch

    device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    source_spec = anomaly.feature_specs([args.source])[0]
    if source_spec.get("kind", "clip") not in ("clip", "person"):
        parser.error(f"--source must hold clip or person features, not {source_spec.get('kind')}")
    if not source_spec.get("encoder"):
        source_spec["encoder"] = f"{anomaly.CLIP_MODEL}/{anomaly.CLIP_PRETRAINED}"
    if args.prompts:
        payload = json.loads(args.prompts.read_text(encoding="utf-8"))
        theft, normal = payload["theft"], payload["normal"]
    else:
        theft, normal = feature_module.THEFT_PROMPTS, feature_module.NORMAL_PROMPTS
    prompts = [*theft, *normal]

    args.output.mkdir(parents=True, exist_ok=True)
    meta = args.output / "encoder.json"
    if meta.exists():
        spec = json.loads(meta.read_text())
        if spec["prompts"] != prompts or spec["source"]["encoder"] != source_spec["encoder"]:
            parser.error(f"{args.output} was built with other prompts or another source; use a new folder")
    else:
        embeddings, scale = feature_module.text_embeddings(source_spec["encoder"], prompts, device)
        spec = feature_module.text_spec(source_spec, embeddings, prompts, len(theft), scale)
        meta.write_text(json.dumps(spec) + "\n")
    embeddings = np.asarray(spec["embeddings"], dtype=np.float32)
    if source_spec.get("kind") == "person" and embeddings.shape[1] + 1 != np.load(next(args.source.glob("*.npy"))).shape[1]:
        parser.error("person features and the text embeddings disagree on the CLIP dimension")

    sources = sorted(p for p in args.source.glob("*.npy") if not p.name.endswith(".part.npy"))
    todo = [p for p in sources if not (args.output / p.name).exists()]
    print(f"{len(sources)} feature files, {len(sources) - len(todo)} already done; "
          f"{len(prompts)} prompts ({len(theft)} theft), source {source_spec['kind']} {source_spec['encoder']}",
          flush=True)
    started = time.time()
    for number, path in enumerate(todo, 1):
        values = feature_module.text_features(np.load(path), embeddings, spec["theft_prompts"], spec["logit_scale"])
        partial = args.output / (path.stem + ".part.npy")
        np.save(partial, values.astype(np.float16))
        partial.replace(args.output / path.name)
        if number % 200 == 0 or number == len(todo):
            print(f"{number}/{len(todo)} in {time.time() - started:.0f} s", flush=True)
    if args.diagnose:
        print("ZERO_SHOT", json.dumps(diagnose(args.diagnose, args.output, len(prompts))), flush=True)
    print("TEXT_FEATURES_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
