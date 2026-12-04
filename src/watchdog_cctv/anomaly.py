"""Owner-free theft alarm: a causal scene-anomaly scorer trained on UCF-Crime.

The owner-protection FSM in engine.py only fires when an item it saw being
carried is later handled by someone else. Shoplifting, burglary and robbery
rarely show that story (no owner on screen, tiny items at 320x240), so this
module adds a second, independent alarm path:

1. Frame features. A frozen CLIP image encoder embeds frames sampled at
   ``sample_fps``; embeddings are averaged into one feature per second of
   source video ("snippet").
2. Causal scorer. ``CausalAnomalyScorer`` maps the snippet sequence to a
   per-second theft-anomaly score. It uses only causal (left-padded)
   convolutions, so the score for second i depends on seconds <= i and a
   live camera computes exactly the same values. The score for snippet i
   becomes available at time i + 1 s.
3. Weak supervision. UCF-Crime training videos only carry a video-level label
   (theft category vs Normal). ``mil_loss`` is a multiple-instance objective:
   the top-k scores of a theft video should be high, the top-k and every
   snippet of a Normal video low, with smoothness and sparsity terms
   (Sultani et al., CVPR 2018).
4. Alarm policy. ``SceneAlarm`` turns scores into at most one alert per
   episode: the smoothed score must stay at or above the threshold for
   ``persistence_s`` while a tracked person is present; it re-arms after
   ``clear_s`` below the threshold.

Torch and open_clip are imported lazily so the rules engine stays
dependency-free.
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .types import Alert

THEFT_CATEGORIES = ("Stealing", "Shoplifting", "Robbery", "Burglary")
CLIP_MODEL = "ViT-B-16"
CLIP_PRETRAINED = "openai"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


# ---------------------------------------------------------------------------
# Frame features


class FrameEncoder:
    """Frozen CLIP image encoder on full frames (squashed to 224x224, no crop,
    so events at the image border are kept). Thread-safe ``encode``."""

    def __init__(self, device="cuda", model_name=CLIP_MODEL, pretrained=CLIP_PRETRAINED):
        import open_clip
        import torch

        self.torch = torch
        self.device = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model = model.visual.to(self.device).eval()
        self.dim = int(getattr(self.model, "output_dim", 512))
        self.half = self.device.type == "cuda"
        if self.half:
            self.model.half()
        self.mean = torch.tensor(CLIP_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=self.device).view(1, 3, 1, 1)
        self.name = f"{model_name}/{pretrained}"
        self.lock = threading.Lock()

    def encode(self, frames_rgb):
        """frames_rgb: uint8 array [N, 224, 224, 3] -> float32 unit vectors [N, D]."""
        torch = self.torch
        with torch.inference_mode():
            batch = torch.from_numpy(frames_rgb).to(self.device).permute(0, 3, 1, 2).float() / 255.0
            batch = (batch - self.mean) / self.std
            if self.half:
                batch = batch.half()
            with self.lock:
                features = self.model(batch)
            features = torch.nn.functional.normalize(features.float(), dim=-1)
        return features.cpu().numpy()


def extract_video_features(path, encoder, sample_fps=4.0, batch_size=64, fps=None):
    """Per-second CLIP features for one video.

    Returns (features float16 [seconds, D], info dict). Second i averages the
    embeddings of frames sampled in [i, i + 1) on the source timeline
    (frame index / FPS); seconds with no decodable frame repeat the previous
    feature.
    """
    import cv2
    import numpy as np

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"cannot open {path}")
    source_fps = fps or capture.get(cv2.CAP_PROP_FPS) or 30.0
    interval = 1.0 / sample_fps
    next_sample = 0.0
    sums, counts = {}, {}
    pending_frames, pending_seconds = [], []

    def flush():
        if not pending_frames:
            return
        embeddings = encoder.encode(np.stack(pending_frames))
        for second, embedding in zip(pending_seconds, embeddings):
            if second in sums:
                sums[second] += embedding
                counts[second] += 1
            else:
                sums[second] = embedding.copy()
                counts[second] = 1
        pending_frames.clear()
        pending_seconds.clear()

    index = 0
    while capture.grab():
        timestamp = index / source_fps
        # Same timestamp-based sampling as StreamingScene, so live == offline.
        if timestamp + 1e-9 >= next_sample:
            while next_sample <= timestamp + 1e-9:
                next_sample += interval
            ok, frame = capture.retrieve()
            if ok:
                frame = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
                pending_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                pending_seconds.append(int(timestamp))
                if len(pending_frames) >= batch_size:
                    flush()
        index += 1
    flush()
    capture.release()
    if not sums:
        raise OSError(f"no frames decoded from {path}")
    seconds = max(sums) + 1
    dim = next(iter(sums.values())).shape[0]
    features = np.zeros((seconds, dim), dtype=np.float32)
    last = None
    for second in range(seconds):
        if second in sums:
            vector = sums[second] / counts[second]
            last = vector / max(np.linalg.norm(vector), 1e-6)
        if last is not None:
            features[second] = last
    first = min(sums)
    features[:first] = features[first]
    info = {"fps": source_fps, "frames": index, "seconds": seconds, "duration_seconds": index / source_fps}
    return features.astype(np.float16), info


# ---------------------------------------------------------------------------
# Model and loss


def _torch():
    import torch

    return torch


def load_features(dirs, clip_id):
    """One video's per-second features from one or more feature folders,
    trimmed to the shortest and concatenated (float16, [seconds, total dim])."""
    import numpy as np

    arrays = [np.load(Path(d) / f"{clip_id}.npy") for d in dirs]
    length = min(len(a) for a in arrays)
    return np.concatenate([a[:length].astype(np.float16) for a in arrays], axis=1)


def feature_specs(dirs):
    """What each feature folder holds (its encoder.json), in concatenation order."""
    specs = []
    for d in dirs:
        meta = Path(d) / "encoder.json"
        payload = json.loads(meta.read_text()) if meta.exists() else {}
        payload.setdefault("kind", "clip")
        specs.append(payload)
    return specs


def build_model(dim=512, hidden=128, kernel=5, dropout=0.3, dilations=(1, 2), groups=None):
    torch = _torch()
    nn = torch.nn

    class CausalAnomalyScorer(nn.Module):
        """[B, T, D] snippet features -> [B, T] anomaly logits, causal in T."""

        def __init__(self):
            super().__init__()
            self.config = {"dim": dim, "hidden": hidden, "kernel": kernel, "dropout": dropout,
                           "dilations": list(dilations), "groups": list(groups) if groups else None}
            # groups: sizes of the concatenated feature sources (e.g. 512 CLIP, 513 person,
            # 1024 motion). Each gets its own LayerNorm so no source drowns the others.
            if groups:
                if sum(groups) != dim:
                    raise ValueError(f"groups {groups} do not add up to dim {dim}")
                self.norms = nn.ModuleList(nn.LayerNorm(g) for g in groups)
                self.groups = list(groups)
                self.inp = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, hidden), nn.GELU())
            else:
                self.norms = None
                self.inp = nn.Sequential(
                    nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, hidden), nn.GELU()
                )
            # More dilations = longer causal memory: (1, 2) sees 13 s, (1, 2, 4, 8) 61 s.
            self.convs = nn.ModuleList(
                nn.Conv1d(hidden, hidden, kernel, dilation=d) for d in dilations
            )
            self.pads = [(kernel - 1) * d for d in dilations]
            self.drop = nn.Dropout(dropout)
            self.out = nn.Linear(hidden, 1)

        @property
        def receptive_field(self):
            return 1 + sum(self.pads)

        def forward(self, x):
            if self.norms is not None:
                x = torch.cat([n(part) for n, part in zip(self.norms, x.split(self.groups, dim=-1))], dim=-1)
            h = self.inp(x).transpose(1, 2)  # [B, H, T]
            for conv, pad in zip(self.convs, self.pads):
                h = h + torch.nn.functional.gelu(conv(torch.nn.functional.pad(h, (pad, 0))))
                h = self.drop(h)
            return self.out(h.transpose(1, 2)).squeeze(-1)

    return CausalAnomalyScorer()


def topk_mean(values, mask, fraction=1 / 16):
    """Mean of the top max(1, ceil(fraction * valid length)) values per row."""
    torch = _torch()
    lengths = mask.sum(1)
    masked = values.masked_fill(~mask, float("-inf"))
    ordered = masked.sort(dim=1, descending=True).values
    k = torch.clamp(torch.ceil(lengths.float() * fraction), min=1).long()
    ranks = torch.arange(values.shape[1], device=values.device).unsqueeze(0)
    keep = ranks < k.unsqueeze(1)
    return (ordered.masked_fill(~keep, 0.0)).sum(1) / k


def mil_loss(logits, mask, labels, fraction=1 / 16, normal_weight=0.5, smooth_weight=0.1, sparse_weight=0.01):
    """Weakly supervised loss for a batch of whole videos.

    logits, mask: [B, T]; labels: [B] float, 1 = theft video, 0 = Normal.
    """
    torch = _torch()
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    top = topk_mean(logits, mask, fraction)
    loss = bce(top, labels)
    negative = labels < 0.5
    if negative.any():
        neg_logits = logits[negative][mask[negative]]
        loss = loss + normal_weight * bce(neg_logits, torch.zeros_like(neg_logits))
    positive = ~negative
    if positive.any():
        scores = torch.sigmoid(logits[positive])
        pmask = mask[positive]
        pair = pmask[:, 1:] & pmask[:, :-1]
        if pair.any():
            loss = loss + smooth_weight * ((scores[:, 1:] - scores[:, :-1]) ** 2)[pair].mean()
        loss = loss + sparse_weight * scores[pmask].mean()
    return loss


def save(path, model, extra):
    torch = _torch()
    torch.save({"config": model.config, "state_dict": model.state_dict(), **extra}, path)


def load(path, device="cpu"):
    torch = _torch()
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint


def score_features(model, features, device="cpu"):
    """Per-second probabilities for one video's feature array [T, D]."""
    import numpy as np

    torch = _torch()
    with torch.inference_mode():
        x = torch.from_numpy(np.asarray(features, dtype=np.float32)).unsqueeze(0).to(device)
        return torch.sigmoid(model(x))[0].cpu().numpy()


# ---------------------------------------------------------------------------
# Alarm policy


@dataclass(frozen=True)
class AlarmPolicy:
    threshold: float = 0.5
    persistence_s: float = 2.0
    clear_s: float = 5.0
    smoothing_s: float = 3.0
    require_person: bool = True
    realert_s: float = 0.0  # > 0: alert again every realert_s while one episode stays high
    spike_threshold: float = 0.0  # > 0: a single raw (unsmoothed) second at or above it alerts at once

    def __post_init__(self):
        if not 0 < self.threshold < 1:
            raise ValueError("threshold must be in (0, 1)")
        for name in ("persistence_s", "clear_s"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.smoothing_s < 1:
            raise ValueError("smoothing_s must be at least 1 (one snippet)")
        if self.realert_s < 0:
            raise ValueError("realert_s must be >= 0 (0 disables re-alerting)")
        if not 0 <= self.spike_threshold < 1:
            raise ValueError("spike_threshold must be in [0, 1) (0 disables the spike path)")

    @classmethod
    def from_dict(cls, payload):
        known = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in payload.items() if key in known})


class SceneAlarm:
    """Causal scene-level alarm. ``update`` once per snippet, in time order.

    timestamp: when the snippet's score became available (snippet end).
    people: {track_id: frames seen} for person tracks visible during the snippet.

    One alert per episode; the alarm re-arms after clear_s below threshold.
    With policy.realert_s > 0, an episode that stays high alerts again every
    realert_s seconds (a long theft is not hidden behind an early alert).
    ``fast_alert_times`` replays the same logic vectorized, for tuning.
    """

    def __init__(self, policy: AlarmPolicy, camera_id="camera-1"):
        self.policy = policy
        self.camera_id = camera_id
        self.alpha = 2.0 / (policy.smoothing_s + 1.0)
        self.smoothed = None
        self.above_since = None
        self.below_since = None
        self.armed = True
        self.people = {}
        self.last_alert = None

    def update(self, timestamp, score, people=None):
        p = self.policy
        self.smoothed = score if self.smoothed is None else self.alpha * score + (1 - self.alpha) * self.smoothed
        people = people or {}
        present = bool(people) or not p.require_person
        # Fast path for short, sharp events: one raw second at or above spike_threshold.
        spike = p.spike_threshold > 0 and score >= p.spike_threshold and present
        if (self.smoothed >= p.threshold and present) or spike:
            self.below_since = None
            if self.above_since is None:
                self.above_since = timestamp
                self.people = {}
            for track_id, count in people.items():
                self.people[track_id] = self.people.get(track_id, 0) + count
            fire = self.armed and (spike or timestamp - self.above_since + 1e-9 >= p.persistence_s)
            fire = fire or (
                not self.armed
                and p.realert_s > 0
                and self.last_alert is not None
                and self.last_alert >= self.above_since
                and timestamp - self.last_alert + 1e-9 >= p.realert_s
            )
            if fire:
                self.armed = False
                self.last_alert = timestamp
                actor = max(self.people, key=self.people.get) if self.people else None
                return Alert(
                    event_id=uuid4().hex,
                    camera_id=self.camera_id,
                    item_track_id=None,
                    owner_track_id=None,
                    actor_track_id=actor,
                    cue_timestamp=self.above_since,
                    decision_timestamp=timestamp,
                    dispatch_timestamp=datetime.now(timezone.utc).isoformat(),
                    risk_score=round(float(self.smoothed), 4),
                    trigger_reason="scene_theft_anomaly",
                )
            return None
        self.above_since = None
        if self.below_since is None:
            self.below_since = timestamp
        if timestamp - self.below_since + 1e-9 >= p.clear_s:
            self.armed = True
        return None


def smooth(scores, smoothing_s):
    """The SceneAlarm EMA over a whole score sequence (float64 array)."""
    import numpy as np

    alpha = 2.0 / (smoothing_s + 1.0)
    out = np.empty(len(scores), dtype=np.float64)
    value = None
    for i, score in enumerate(scores):
        value = float(score) if value is None else alpha * float(score) + (1 - alpha) * value
        out[i] = value
    return out


def fast_alert_times(smoothed, present, policy, raw=None):
    """Decision times of SceneAlarm alerts, from pre-smoothed scores.

    smoothed: smooth(scores, policy.smoothing_s); present: bool per second (or
    None = always). Equivalent to run_scene_alarm, but loops over above-
    threshold runs instead of seconds, so threshold sweeps are cheap.
    raw: the unsmoothed scores, needed when policy.spike_threshold > 0.
    """
    import numpy as np

    gate = present if (present is not None and policy.require_person) else None
    above = smoothed >= policy.threshold
    spikes = None
    if policy.spike_threshold > 0:
        if raw is None:
            raise ValueError("spike_threshold needs the raw scores")
        spikes = np.asarray(raw) >= policy.spike_threshold
        if gate is not None:
            spikes &= gate
    if gate is not None:
        above &= gate
    if spikes is not None:
        above |= spikes
    if not above.any():
        return []
    edges = np.diff(np.concatenate(([0], above.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    first = math.ceil(policy.persistence_s - 1e-9)
    every = math.ceil(policy.realert_s - 1e-9) if policy.realert_s > 0 else 0
    times = []
    armed = True
    previous_end = None
    for start, end in zip(starts, ends):
        if previous_end is not None and (start - previous_end - 2) + 1e-9 >= policy.clear_s:
            armed = True
        index = start + first
        if spikes is not None:
            hits = np.flatnonzero(spikes[start:end + 1])
            if len(hits):
                index = min(index, start + int(hits[0]))
        if armed and index <= end:
            armed = False
            times.append(index + 1.0)
            while every and index + every <= end:
                index += every
                times.append(index + 1.0)
        previous_end = end
    return times


def people_per_second(frames, seconds):
    """[{person track_id: frames seen}] for each second [i, i + 1) of the source."""
    buckets = [dict() for _ in range(seconds)]
    for frame in frames:
        second = int(frame.timestamp)
        if 0 <= second < seconds:
            bucket = buckets[second]
            for observation in frame.observations:
                if observation.kind == "person":
                    bucket[observation.track_id] = bucket.get(observation.track_id, 0) + 1
    return buckets


def run_scene_alarm(scores, policy, people=None, camera_id="evaluation"):
    """Alerts for one video. scores[i] covers [i, i + 1) and is decided at i + 1."""
    alarm = SceneAlarm(policy, camera_id)
    alerts = []
    for second, score in enumerate(scores):
        alert = alarm.update(second + 1.0, float(score), people[second] if people is not None else None)
        if alert is not None:
            alerts.append(alert)
    return alerts


class SceneScorer:
    """Load a scene-alarm run: one train_anomaly run folder (model.pt), or an
    ensemble folder whose ensemble.json lists member runs and holds the policy.
    An ensemble scores each second with the mean of its members' probabilities.
    """

    def __init__(self, run, device="cpu"):
        run = Path(run)
        self.device = device
        manifest = run / "ensemble.json"
        if manifest.exists():
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            members = [Path(m) if Path(m).is_absolute() else run / m for m in payload["members"]]
            loaded = [load(m / "model.pt", device) for m in members]
            self.models = [model for model, _ in loaded]
            checkpoint = loaded[0][1]
            self.policy = AlarmPolicy.from_dict(payload["policy"])
        else:
            model, checkpoint = load(run / "model.pt", device)
            self.models = [model]
            self.policy = AlarmPolicy.from_dict(checkpoint.get("policy", {}))
        self.model = self.models[0]
        self.receptive_field = max(m.receptive_field for m in self.models)
        self.encoder_name = checkpoint.get("encoder", f"{CLIP_MODEL}/{CLIP_PRETRAINED}")
        self.sample_fps = checkpoint.get("sample_fps", 4.0)
        self.feature_specs = checkpoint.get("feature_specs") or [{"kind": "clip"}]

    def scores(self, features):
        import numpy as np

        return np.mean([score_features(m, features, self.device) for m in self.models], axis=0)


def _model_and_weights(name):
    """'ViT-L-14/openai' -> ('ViT-L-14', 'openai')."""
    model, _, weights = (name or f"{CLIP_MODEL}/{CLIP_PRETRAINED}").partition("/")
    return model, weights or CLIP_PRETRAINED


class StreamingScene:
    """Live scene alarm for ``watchdog video``: same features, model and policy
    as the offline path. ``observe`` takes each (Frame, BGR image) in order and
    returns alerts decided at that frame; ``finish`` closes the last second.
    Frames are sampled by source timestamp every 1 / sample_fps seconds.
    """

    def __init__(self, run, device="cuda", camera_id="camera-1", encoder=None, extras=None):
        self.scorer = SceneScorer(run)
        self.encoder = encoder or FrameEncoder(device, *_model_and_weights(self.scorer.encoder_name))
        own = getattr(self.encoder, "name", self.scorer.encoder_name)
        encoders = {own: self.encoder}

        def encoder_for(spec):
            # a feature source may use a different CLIP model than the global frame (e.g. ViT-L/14 crops)
            name = spec.get("encoder") or own
            if name not in encoders:
                encoders[name] = FrameEncoder(device, *_model_and_weights(name))
            return encoders[name]

        from . import features as feature_module

        # Extra feature kinds (person crops, motion) the model was trained with,
        # computed by the same featurizers as offline extraction. Derived kinds
        # (text prompts) are computed each second from another source's vector.
        specs = self.scorer.feature_specs
        derived = feature_module.DERIVED_KINDS
        framed = [i for i, spec in enumerate(specs) if spec.get("kind", "clip") not in ("clip", *derived)]
        if extras is None:
            extras = [
                feature_module.build(specs[i]["kind"], encoder_for(specs[i]), device,
                                     **{k: v for k, v in specs[i].items() if k not in ("kind", "encoder")})
                for i in framed
            ]
        self.extras = extras
        self.extra_slot = dict(zip(framed, range(len(extras))))  # spec index -> extras index
        self.derived = {
            i: (feature_module.TextPromptFeature(spec), feature_module.source_index(specs, i))
            for i, spec in enumerate(specs) if spec.get("kind") in derived
        }
        self.spec_kinds = [spec.get("kind", "clip") for spec in specs]
        self.extra_values = [dict() for _ in extras]
        self.extra_last = [None for _ in extras]
        self.alarm = SceneAlarm(self.scorer.policy, camera_id)
        self.interval = 1.0 / float(self.scorer.sample_fps or 4.0)
        self.window = self.scorer.receptive_field
        self.next_sample = 0.0
        self.second = 0
        self.total = None
        self.count = 0
        self.people = {}
        self.history = []
        self.last_feature = None
        self.last_score = None

    def observe(self, frame, image):
        import cv2

        alerts = []
        if image is not None:
            for extra, values in zip(self.extras, self.extra_values):
                extra.push(frame.timestamp, image)
                values.update(extra.flush())
        while frame.timestamp >= self.second + 1:
            alerts += self._close_second()
        if image is not None and frame.timestamp + 1e-9 >= self.next_sample:
            small = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
            embedding = self.encoder.encode(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)[None])[0]
            self.total = embedding if self.total is None else self.total + embedding
            self.count += 1
            while self.next_sample <= frame.timestamp + 1e-9:
                self.next_sample += self.interval
        for observation in frame.observations:
            if observation.kind == "person":
                self.people[observation.track_id] = self.people.get(observation.track_id, 0) + 1
        return alerts

    def finish(self):
        for extra, values in zip(self.extras, self.extra_values):
            values.update(extra.flush(final=True))
        return self._close_second() if self.count or self.people else []

    def _close_second(self):
        import numpy as np

        if self.count:
            mean = self.total / self.count
            self.last_feature = mean / max(np.linalg.norm(mean), 1e-6)
        alerts = []
        for i, (extra, values) in enumerate(zip(self.extras, self.extra_values)):
            if self.second in values:
                self.extra_last[i] = values.pop(self.second)
        if self.last_feature is not None:
            parts = []
            for i, kind in enumerate(self.spec_kinds):
                if i in self.derived:
                    feature, source = self.derived[i]
                    parts.append(feature(parts[source]))
                elif i in self.extra_slot:
                    j = self.extra_slot[i]
                    parts.append(self.extra_last[j] if self.extra_last[j] is not None
                                 else np.zeros(self.extras[j].dim, dtype=np.float32))
                else:
                    parts.append(self.last_feature)
            vector = np.concatenate(parts) if len(parts) > 1 else parts[0]
            self.history.append(vector.astype(np.float16).astype(np.float32))
            self.history = self.history[-self.window:]
            self.last_score = float(self.scorer.scores(np.stack(self.history))[-1])
            alert = self.alarm.update(self.second + 1.0, self.last_score, self.people)
            if alert is not None:
                alerts.append(alert)
        self.second += 1
        self.total, self.count, self.people = None, 0, {}
        return alerts


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=1, default=_default) + "\n", encoding="utf-8")


def _default(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    raise TypeError(type(value).__name__)


def roc_auc(labels, scores):
    """Rank-based AUROC without scikit-learn; None when one class is missing."""
    pairs = sorted(zip(scores, labels))
    positives = sum(1 for label in labels if label)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        average_rank = (i + j + 1) / 2
        rank_sum += average_rank * sum(1 for k in range(i, j) if pairs[k][1])
        i = j
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def isfinite_or_none(value):
    return value if value is not None and math.isfinite(value) else None
