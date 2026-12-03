"""Extra per-second scene features for the owner-free theft alarm.

Each featurizer turns a video into one feature vector per second of source
video, aligned with the global CLIP features in anomaly.py (second i covers
[i, i + 1) and is final once a frame at t >= i + 1 arrives). The same class
serves offline extraction (frames pushed in bulk, flushed in large batches for
GPU efficiency) and live video (flushed after every frame), so both compute
identical features up to floating-point batching noise.

* ``person``: CLIP embeddings of enlarged crops around detected people, so a
  hand slipping an item into a pocket is not lost in a 224x224 whole-frame
  thumbnail (shoplifting). 513-D: mean crop embedding (512, unit length) plus
  the mean number of people per sampled frame / max_people.
* ``motion``: S3D (Kinetics-400) clip embeddings of the last 2 s, 16 frames at
  8 fps, for actions that are movements rather than poses (grabbing, breaking
  in, fleeing). 1024-D.
* ``track``: 10 hand-made signals from a light person + item tracker (yolo11n
  detections at 5 fps, greedy IoU tracking): people and items in view, how
  fast people and items move, how close a person is to an item, items that
  vanish next to a person, people leaving at the frame edge, new people, and
  person presence. All in [0, 1].
"""

from __future__ import annotations

import math
import threading

import numpy as np

KINDS = ("person", "motion", "track")


def _sampled(timestamp, state, interval):
    """Timestamp-based sampling shared by offline and live paths."""
    if timestamp + 1e-9 >= state["next"]:
        while state["next"] <= timestamp + 1e-9:
            state["next"] += interval
        return True
    return False


class PersonCropFeaturizer:
    kind = "person"

    def __init__(self, encoder, device="cuda", sample_fps=4.0, max_people=3, expand=1.5,
                 detector="yolo11n.pt", det_imgsz=320, det_conf=0.3, detector_model=None):
        self.encoder = encoder
        self.device = device
        self.interval = 1.0 / sample_fps
        self.max_people = max_people
        self.expand = expand
        self.det_imgsz = det_imgsz
        self.det_conf = det_conf
        if detector_model is None:
            from ultralytics import YOLO

            detector_model = YOLO(detector)
        self.detector = detector_model
        self.lock = threading.Lock()
        self.dim = encoder_dim(encoder) + 1
        self.reset()

    def reset(self):
        self.state = {"next": 0.0}
        self.pending = []  # (second, bgr)
        self.latest = -1.0

    def spec(self):
        return {"kind": self.kind, "sample_fps": 1.0 / self.interval, "max_people": self.max_people,
                "expand": self.expand, "det_imgsz": self.det_imgsz, "det_conf": self.det_conf}

    def push(self, timestamp, bgr):
        self.latest = max(self.latest, timestamp)
        if _sampled(timestamp, self.state, self.interval):
            self.pending.append((int(timestamp), bgr))

    def _boxes(self, images):
        if self.detector is None:
            return [[] for _ in images]
        with self.lock:
            results = self.detector.predict(images, imgsz=self.det_imgsz, conf=self.det_conf,
                                            classes=[0], verbose=False, device=self.device_arg())
        out = []
        for result in results:
            boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else np.zeros((0, 4))
            out.append(boxes)
        return out

    def device_arg(self):
        return 0 if str(self.device).startswith("cuda") else "cpu"

    def _crops(self, bgr, boxes):
        import cv2

        h, w = bgr.shape[:2]
        if len(boxes) == 0:
            return []
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        crops = []
        for x1, y1, x2, y2 in boxes[np.argsort(-areas)][: self.max_people]:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            half = max(x2 - x1, y2 - y1) * self.expand / 2  # square, includes hands and shelf
            a, b = int(max(0, cx - half)), int(max(0, cy - half))
            c, d = int(min(w, cx + half)), int(min(h, cy + half))
            if c - a < 4 or d - b < 4:
                continue
            crop = cv2.resize(bgr[b:d, a:c], (224, 224), interpolation=cv2.INTER_AREA)
            crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        return crops

    def flush(self, final=False):
        """Features for every complete second: [(second, vector)]."""
        limit = math.inf if final else int(self.latest)  # seconds < limit are complete
        ready = [(s, f) for s, f in self.pending if s < limit]
        self.pending = [(s, f) for s, f in self.pending if s >= limit]
        if not ready:
            return []
        boxes = self._boxes([f for _, f in ready])
        crops, owners, people = [], [], {}
        for (second, frame), frame_boxes in zip(ready, boxes):
            frame_crops = self._crops(frame, frame_boxes)
            crops += frame_crops
            owners += [second] * len(frame_crops)
            count, n = people.get(second, (0, 0))
            people[second] = (count + min(len(frame_boxes), self.max_people), n + 1)
        embeddings = self.encoder.encode(np.stack(crops)) if crops else np.zeros((0, self.dim - 1))
        out = []
        for second in sorted(people):
            mine = embeddings[[i for i, s in enumerate(owners) if s == second]]
            vector = np.zeros(self.dim, dtype=np.float32)
            if len(mine):
                mean = mine.mean(0)
                vector[:-1] = mean / max(np.linalg.norm(mean), 1e-6)
            count, n = people[second]
            vector[-1] = count / n / self.max_people
            out.append((second, vector))
        return out


class MotionFeaturizer:
    kind = "motion"

    def __init__(self, device="cuda", sample_fps=8.0, clip_frames=16, model=None):
        import torch

        self.torch = torch
        self.device = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
        if model is None:
            from torchvision.models.video import S3D_Weights, s3d

            model = s3d(weights=S3D_Weights.KINETICS400_V1)
        self.model = model.to(self.device).eval()
        self.half = self.device.type == "cuda"
        if self.half:
            self.model.half()
        self.mean = torch.tensor([0.43216, 0.394666, 0.37645], device=self.device).view(1, 3, 1, 1, 1)
        self.std = torch.tensor([0.22803, 0.22145, 0.216989], device=self.device).view(1, 3, 1, 1, 1)
        self.interval = 1.0 / sample_fps
        self.clip_frames = clip_frames
        self.lock = threading.Lock()
        self.dim = 1024
        self.reset()

    def reset(self):
        self.state = {"next": 0.0}
        self.frames = []  # (timestamp, rgb 224)
        self.next_second = 0
        self.latest = -1.0

    def spec(self):
        return {"kind": self.kind, "sample_fps": 1.0 / self.interval, "clip_frames": self.clip_frames}

    def push(self, timestamp, bgr):
        import cv2

        self.latest = max(self.latest, timestamp)
        if _sampled(timestamp, self.state, self.interval):
            small = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)
            self.frames.append((timestamp, cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))

    def _embed(self, clips):
        torch = self.torch
        with torch.inference_mode():
            x = torch.from_numpy(np.stack(clips)).to(self.device)  # [B, T, H, W, 3]
            x = x.permute(0, 4, 1, 2, 3).float() / 255.0
            x = (x - self.mean) / self.std
            if self.half:
                x = x.half()
            with self.lock:
                h = self.model.features(x)
            return h.float().mean(dim=(2, 3, 4)).cpu().numpy()

    def flush(self, final=False):
        last = (int(self.latest) + 1) if final else int(self.latest)  # seconds < last are complete
        clips, seconds = [], []
        while self.next_second < last and self.frames:
            end = self.next_second + 1
            window = [f for t, f in self.frames if t < end - 1e-9][-self.clip_frames:]
            if window:
                while len(window) < self.clip_frames:
                    window.insert(0, window[0])
                clips.append(np.stack(window))
                seconds.append(self.next_second)
            self.next_second += 1
        # keep only frames that a later second can still use
        keep_after = self.next_second - 2.5
        self.frames = [(t, f) for t, f in self.frames if t >= keep_after] or self.frames[-self.clip_frames:]
        out = []
        for i in range(0, len(clips), 32):
            for second, vector in zip(seconds[i:i + 32], self._embed(clips[i:i + 32])):
                out.append((second, vector.astype(np.float32)))
        return out


class TrackSignalFeaturizer:
    """Per-second signals from detection + simple tracking (see module docstring).

    Index: 0 people, 1 items, 2 max person speed, 3 mean person speed,
    4 person-item proximity, 5 max item speed, 6 items vanishing next to a
    person, 7 people leaving at the frame edge, 8 new people, 9 person presence.
    Speeds are in person heights (items: item diagonals) per second.
    """

    kind = "track"
    # COCO backpack, handbag, suitcase, bottle, cup, laptop, cell phone, book
    ITEM_CLASSES = (24, 26, 28, 39, 41, 63, 67, 73)
    dim = 10

    def __init__(self, encoder=None, device="cuda", sample_fps=5.0, detector="yolo11n.pt", det_imgsz=640,
                 det_conf=0.25, iou=0.2, lost_samples=2, detector_model=None):
        self.device = device
        self.interval = 1.0 / sample_fps
        self.det_imgsz = det_imgsz
        self.det_conf = det_conf
        self.iou = iou
        self.lost_samples = lost_samples
        if detector_model is None:
            from ultralytics import YOLO

            detector_model = YOLO(detector)
        self.detector = detector_model
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.state = {"next": 0.0}
        self.pending = []  # (timestamp, bgr)
        self.latest = -1.0
        self.tracks = []  # {"group", "box", "missed"}
        self.previous_t = None
        self.stats = {}

    def spec(self):
        return {"kind": self.kind, "sample_fps": 1.0 / self.interval, "det_imgsz": self.det_imgsz,
                "det_conf": self.det_conf, "iou": self.iou, "lost_samples": self.lost_samples}

    def push(self, timestamp, bgr):
        self.latest = max(self.latest, timestamp)
        if _sampled(timestamp, self.state, self.interval):
            self.pending.append((timestamp, bgr))

    def _detect(self, images):
        out = []
        for i in range(0, len(images), 64):
            with self.lock:
                results = self.detector.predict(images[i:i + 64], imgsz=self.det_imgsz, conf=self.det_conf,
                                                classes=[0, *self.ITEM_CLASSES], verbose=False,
                                                device=0 if str(self.device).startswith("cuda") else "cpu")
            for result in results:
                if result.boxes is None or len(result.boxes) == 0:
                    out.append((np.zeros((0, 4)), np.zeros(0, dtype=int)))
                else:
                    out.append((result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy().astype(int)))
        return out

    def _step(self, timestamp, shape, boxes, classes):
        """Update the tracker with one sampled frame and add to that second's statistics."""
        h, w = shape[:2]
        second = int(timestamp + 1e-9)
        s = self.stats.setdefault(second, {"frames": 0, "people": 0, "items": 0, "present": 0, "pspeed": [],
                                           "ispeed": [], "prox": 0.0, "vanish": 0, "exits": 0, "entries": 0})
        dt = None if self.previous_t is None else max(timestamp - self.previous_t, 1e-3)
        detections = [("person" if c == 0 else "item", b) for b, c in zip(boxes, classes)]
        pairs = []
        for ti, track in enumerate(self.tracks):
            for di, (group, box) in enumerate(detections):
                if group == track["group"]:
                    overlap = _iou(track["box"], box)
                    if overlap >= self.iou:
                        pairs.append((overlap, ti, di))
        matched, used = set(), set()
        for _, ti, di in sorted(pairs, reverse=True):  # greedy, best overlaps first
            if ti in matched or di in used:
                continue
            matched.add(ti)
            used.add(di)
            track, box = self.tracks[ti], detections[di][1]
            if dt is not None:
                (ax, ay), (bx, by) = _center(track["box"]), _center(box)
                distance = math.hypot(bx - ax, by - ay)
                old = track["box"]
                if track["group"] == "person":
                    s["pspeed"].append(distance / max(old[3] - old[1], 1.0) / dt)
                else:
                    s["ispeed"].append(distance / max(math.hypot(old[2] - old[0], old[3] - old[1]), 1.0) / dt)
            track["box"], track["missed"] = box, 0
        people_now = [b for g, b in detections if g == "person"]
        items_now = [b for g, b in detections if g == "item"]
        survivors = []
        for ti, track in enumerate(self.tracks):
            if ti in matched:
                survivors.append(track)
                continue
            track["missed"] += 1
            if track["missed"] < self.lost_samples:
                survivors.append(track)
                continue
            x1, y1, x2, y2 = track["box"]
            if track["group"] == "person":
                if x1 < 0.05 * w or x2 > 0.95 * w or y1 < 0.05 * h or y2 > 0.95 * h:
                    s["exits"] += 1
            elif any(_near(track["box"], p) < 1.0 for p in people_now):
                s["vanish"] += 1
        for di, (group, box) in enumerate(detections):
            if di not in used:
                survivors.append({"group": group, "box": box, "missed": 0})
                if group == "person" and self.previous_t is not None:
                    s["entries"] += 1
        self.tracks = survivors
        s["frames"] += 1
        s["people"] += min(len(people_now), 3)
        s["items"] += min(len(items_now), 3)
        s["present"] += bool(people_now)
        for p in people_now:
            for item in items_now:
                s["prox"] = max(s["prox"], 1.0 / (1.0 + _near(item, p)))
        self.previous_t = timestamp

    def flush(self, final=False):
        """Features for every complete second: [(second, vector)]."""
        limit = math.inf if final else int(self.latest)  # seconds < limit are complete
        ready = [(t, f) for t, f in self.pending if int(t + 1e-9) < limit]
        self.pending = [(t, f) for t, f in self.pending if int(t + 1e-9) >= limit]
        if ready:
            for (timestamp, frame), (boxes, classes) in zip(ready, self._detect([f for _, f in ready])):
                self._step(timestamp, frame.shape, boxes, classes)
        out = []
        for second in sorted(k for k in self.stats if k < limit):
            s = self.stats.pop(second)
            n = max(s["frames"], 1)
            ps, its = s["pspeed"], s["ispeed"]
            out.append((second, np.array([
                s["people"] / n / 3, s["items"] / n / 3,
                min(max(ps, default=0.0), 2.0) / 2, min(float(np.mean(ps)) if ps else 0.0, 2.0) / 2,
                s["prox"], min(max(its, default=0.0), 2.0) / 2,
                min(s["vanish"], 2) / 2, min(s["exits"], 2) / 2, min(s["entries"], 2) / 2,
                s["present"] / n,
            ], dtype=np.float32)))
        return out


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _near(item, person):
    """Centre distance from an item to a person, in person heights."""
    (ax, ay), (bx, by) = _center(item), _center(person)
    return math.hypot(ax - bx, ay - by) / max(person[3] - person[1], 1.0)


def encoder_dim(encoder):
    return getattr(encoder, "dim", 512)


def build(kind, encoder=None, device="cuda", **kwargs):
    if kind == "person":
        return PersonCropFeaturizer(encoder, device, **kwargs)
    if kind == "motion":
        return MotionFeaturizer(device, **kwargs)
    if kind == "track":
        return TrackSignalFeaturizer(encoder, device, **kwargs)
    raise ValueError(f"unknown feature kind {kind!r}; choose from {KINDS}")


def extract_video(path, featurizer, fps=None, flush_every=32):
    """Offline: one video -> (float16 [seconds, dim], info). Missing seconds repeat
    the previous vector (zeros before the first)."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"cannot open {path}")
    source_fps = fps or capture.get(cv2.CAP_PROP_FPS) or 30.0
    featurizer.reset()
    collected = {}
    index = 0
    next_flush = flush_every
    while capture.grab():
        timestamp = index / source_fps
        ok, frame = capture.retrieve()
        if ok:
            featurizer.push(timestamp, frame)
        if timestamp >= next_flush:
            collected.update(featurizer.flush())
            next_flush += flush_every
        index += 1
    capture.release()
    collected.update(featurizer.flush(final=True))
    if not collected:
        raise OSError(f"no frames decoded from {path}")
    seconds = max(int(index / source_fps - 1e-9) + 1, max(collected) + 1)
    out = np.zeros((seconds, featurizer.dim), dtype=np.float32)
    last = np.zeros(featurizer.dim, dtype=np.float32)
    for second in range(seconds):
        if second in collected:
            last = collected[second]
        out[second] = last
    info = {"fps": source_fps, "frames": index, "seconds": seconds, "duration_seconds": index / source_fps}
    return out.astype(np.float16), info
