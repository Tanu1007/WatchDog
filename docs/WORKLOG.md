# WatchDog work log

A running record of completed work, with when each step happened and how long it took. Times are local (CST, UTC−6). Durations come from file timestamps and command logs in [`logs/`](logs/). "≈" marks a duration estimated from neighbouring timestamps rather than measured directly.

Owner of this session: Tanvi Patel. Data lives on an external drive at `D:\watchdog-data` (see [SETUP.md](SETUP.md)).

## Status at a glance

| Area | Status |
| --- | --- |
| Environment (Python 3.11, PyTorch CUDA 12.8, Ultralytics, FFmpeg) | ✅ Done, verified on RTX 5060 |
| Synthetic baseline (milestone 1) | ✅ Verified: demo alerts 0/0/0/1, all tests pass |
| PETS 2006 | ❌ Unobtainable: every host is offline |
| VIRAT videos and annotations | ✅ 79 videos (17.2 GB) and both annotation formats |
| VIRAT → `tracks.jsonl` converter | ✅ 79 of 79 converted, replay works |
| UCF-Crime download | ✅ 103 GB zip, size verified |
| UCF-Crime extraction | ✅ 1,981/1,981 entries, all checksums verified (1,950 videos) |
| Split manifest and UCF temporal labels | ✅ Built and verified: 0 problems |
| Filming or staging campus clips | ⏸ Out of scope for now |
| **Part 2:** evaluation tooling (tracking, binding, tuning) | ✅ Built, 25/25 tests pass |
| Part 2: crash on a class change mid-track in `watchdog video` | ✅ Fixed (`tracking.py`) |
| Part 2: rule tuning on ground-truth tracks | ✅ Validation coverage 38% → 62–77% at 100% accuracy, 0 false alarms |
| Part 2: YOLO11m@1280 + BoT-SORT on all 79 VIRAT videos | ✅ Done in 1 h 43 min (≈21 processed FPS) |
| Part 2: end-to-end evaluation on VIRAT | ✅ Person IDF1 0.42 (val) / 0.43 (train); binding coverage 23% (val) with moderate rules, 100% accuracy, 0 false alarms |
| Part 2: UCF-Crime alert evaluation | ✅ Fix for [issue #1](https://github.com/Tanu1007/WatchDog/issues/1) (branch `feature/ucf-theft-anomaly`). An owner-free scene alarm trained on UCF-Crime detects **7–13/52** theft windows (rules: 0/52) with **0 false alerts in 6 h Normal**; per-second AUROC 0.92. Shoplifting stays hard (0–3/25). |
| ST-LSTM | ✅ 14-feature model; hybrid binding in the alert FSM: VIRAT 12/13 (gt) and 7/13 (detector) owners, 0 false alerts |
| Part 2: item detection on VIRAT | ✅ YOLO-World tried and dropped (not feasible: 6.5% recall, 7% precision). Using yolo11m fine-tuned on VIRAT person + item boxes: item recall 35% (was 2.9%), precision 67%, binding 6/13 with moderate rules, 0 false alarms |

## Timeline

```mermaid
gantt
    title WatchDog Part 1 — 24–25 Nov 2026 (CST)
    dateFormat YYYY-MM-DD HH:mm
    axisFormat %H:%M
    section Setup
    Review repo and plan           :done, 2026-11-24 20:12, 8m
    venv and PyTorch cu128         :done, 2026-11-24 20:18, 5m
    Vision extras and FFmpeg       :done, 2026-11-24 20:23, 5m
    Verify baseline and GPU        :done, 2026-11-24 20:28, 2m
    section Dataset sourcing
    PETS 2006 search (failed)      :crit, 2026-11-24 20:30, 8m
    VIRAT annotations and ranking  :done, 2026-11-24 20:38, 7m
    UCF-Crime and DIVA feasibility :done, 2026-11-24 20:45, 8m
    External drive check           :done, 2026-11-24 20:55, 4m
    section Downloads
    VIRAT 79 videos (17.2 GB)      :done, 2026-11-24 20:59, 12m
    UCF-Crime zip (103 GB)         :done, 2026-11-24 20:59, 45m
    Extraction attempt 1 (stopped) :crit, 2026-11-24 21:45, 10m
    Extraction attempt 2           :done, 2026-11-25 00:16, 58m
    section Tooling
    VIRAT to tracks converter      :done, 2026-11-25 00:19, 12m
    Split manifest and UCF labels  :done, 2026-11-25 00:58, 8m
    Docs and setup guide           :done, 2026-11-25 01:09, 5m
    Verify manifest and videos     :done, 2026-11-25 01:14, 1m
    section Part 2 evaluation
    Tracking runner and pilot 1    :done, 2026-11-25 01:40, 10m
    Evaluation code and fixes      :done, 2026-11-25 01:50, 10m
    Pilot 2 (4 detector setups)    :done, 2026-11-25 01:56, 11m
    Oracle eval and rule tuning    :done, 2026-11-25 02:00, 4m
    Full VIRAT tracking (79)       :done, 2026-11-25 02:07, 103m
    End-to-end evaluation          :done, 2026-11-25 03:50, 8m
    YOLO-World support and pilot 3 :done, 2026-11-25 04:05, 12m
    YOLO-World validation run      :done, 2026-11-25 05:42, 57m
    YOLO-World evaluation          :done, 2026-11-25 06:39, 5m
    Export YOLO dataset            :done, 2026-11-25 07:05, 15m
    Fine-tune attempt 1 (stopped)  :crit, 2026-11-25 07:20, 10m
    Restart tuning (batch, workers):done, 2026-11-25 14:20, 9m
    Fine-tune epochs 1–4 (stopped) :crit, 2026-11-25 14:29, 56m
    Fine-tune epochs 5–6 (stopped) :crit, 2026-11-25 15:45, 30m
    Fine-tune epochs 7–15          :done, 2026-11-25 16:18, 108m
    Per-class validation           :done, 2026-11-25 18:07, 15m
    VIRAT val tracking (fine-tuned):done, 2026-11-25 18:18, 38m
    UCF-Crime tracking (yolo11m)   :done, 2026-11-25 18:56, 140m
    UCF alert evaluation           :done, 2026-11-25 21:22, 8m
    section ST-LSTM
    Features, windows, labels      :done, 2026-11-25 19:12, 12m
    Model, training, first run     :done, 2026-11-25 19:26, 7m
    Seeds, detector test, analysis :done, 2026-11-25 19:36, 24m
    History features, pair binding :done, 2026-11-25 20:01, 14m
    Git repo, commits, push        :done, 2026-11-25 20:15, 12m
    ST-LSTM binding in alert FSM   :done, 2026-11-25 20:22, 16m
```

## Detailed log

| # | Start | End | Duration | What was done | Result |
| --- | --- | --- | --- | --- | --- |
| 1 | 11-24 20:12 | 20:20 | ≈8 min | Unpacked the repo, read `README.md` and `WatchDog_Project_Context.md`, and checked the tools already installed. Took "part 1" to mean development-plan step 1 (data). | Python 3.11.9, Git 2.52 and an RTX 5060 Laptop GPU found. No FFmpeg. |
| 2 | 20:15 | — | — | Scope decision: no filming or staging; use public datasets instead. | The plan moved to PETS 2006, VIRAT and UCF-Crime. |
| 3 | 20:18 | 20:23 | 5 min | Created `.venv`. Installed `torch`/`torchvision` from the **cu128** index (the RTX 5060 is a Blackwell GPU, so older CUDA builds of PyTorch don't support it). | `torch 2.11.0+cu128`, `cuda.is_available() == True`. |
| 3a | 20:23 | 20:25 | ≈2 min | **Problem:** a pip self-upgrade ran at the same time as the user's torch install and broke pip in the venv. | Fixed with `ensurepip`, and removed the leftover `~ip` folders. Torch was unaffected. |
| 4 | 20:24 | 20:26 | 2 min | `pip install -e ".[vision]"` | Ultralytics 8.4.218, OpenCV 4.14.0, NumPy 2.4.6 and `lap` installed. |
| 5 | — | 20:27 | — | User installed FFmpeg (`winget install Gyan.FFmpeg`). | FFmpeg 9.1. |
| 6 | 20:28 | 20:30 | 2 min | Checked the baseline: `watchdog demo`, `watchdog demo --video`, the unit tests, and YOLO11n on `cuda:0`. | Alerts 0/0/0/1 as expected, 18/18 tests pass, about 15 ms YOLO inference per frame. |
| 7 | 20:30 | 20:38 | ≈8 min | Searched for PETS 2006: the official site, both Reading FTP hosts, the Wayback Machine, ResearchGate and MLDTA. | **Unobtainable.** Every host is offline, and the archived zips are truncated (about 100 MB of each roughly 1 GB file). |
| 8 | 20:38 | 20:45 | ≈7 min | Downloaded the VIRAT Release 2 annotations (41 MB) and ranked the videos by carrying and loading events. | 315 of 329 videos annotated. The top 20 videos are 2.8 GB with 265 carrying events. |
| 9 | 20:45 | 20:53 | ≈8 min | UCF-Crime feasibility: listed the 103 GB zip remotely with HTTP range requests. Downloaded the DIVA VIRAT annotations (194 MB). | UCF-Crime has 1,981 entries in 16 categories. DIVA has 40 activity types, including PickUp, SetDown and Object_Transfer. |
| 10 | 20:55 | 20:59 | ≈4 min | Checked the external drive: WD My Passport, 1.86 TB, NTFS, USB 3. Wrote and read a 2 GB test file. | 1,577 GB free, 69 MB/s sustained write. Moving the repo's `data/` folder onto it was blocked by a safety check, so data goes to `D:\watchdog-data` directly. |
| 11 | 20:59 | 21:11 | **12 min** | `scripts/download_virat.py`: 79 DIVA-annotated videos, 4 at a time, resumable, sizes checked. | 79/79 downloaded, 17.2 GB, no failures. 40 annotated videos were never published (listed in `missing_videos.txt`). |
| 12 | 20:59 | 21:44 | **45 min** | Downloaded `UCF_Crimes.zip` with curl (resume and retries), plus the temporal annotations and instruction file. | 102,957,372,377 bytes, exactly the expected size. The zip opens with 1,981 entries. |
| 13 | 21:45 | (stopped) | — | Extraction attempt 1. | Claude Code stopped it because the system was low on memory, after about 1.1 GB. |
| 14 | 00:16 | 01:14 | **58 min** | Extraction attempt 2: skips finished files, verifies checksums, flushes each file to disk (now `scripts/extract_ucf.py`). | `EXTRACT_OK`: 1,981/1,981 entries (104.9 GB), all checksums verified, 1,950 videos, no `.part` files left. |
| 15 | 00:19 | 00:31 | **12 min** | Wrote `src/watchdog_cctv/virat.py`, `scripts/virat_to_tracks.py` and `tests/test_virat.py`. Converted all videos (stride 2, so 15 FPS) and replayed 3 of them. | 79/79 converted (49 MB), 24 videos with item tracks, 21/21 tests pass. **Engine binding item 114 to owner 83 matches the ground-truth PickUp and carry labels.** |
| 16 | 00:58 | 01:06 | ≈8 min | `scripts/build_manifest.py`: `splits.csv` and `annotations/ucf_crime_temporal.json`. | VIRAT 119 clips (64 train / 55 validation). UCF-Crime 1,900 clips (1,610 train / 290 test). 290 temporal labels, 140 with anomaly windows. |
| 17 | 01:09 | 01:14 | ≈5 min | This `docs/` folder: work log, setup guide, architecture diagrams, logs and the pip lock file. Also turned the extraction into `scripts/extract_ucf.py`. | — |
| 18 | 01:14:34 | 01:14:52 | **18 s** | `build_manifest.py --verify`: checked every video's existence and size, and read the FPS of each UCF test video. | **0 problems.** All 79 VIRAT and 1,900 UCF-Crime split videos are present at the expected sizes. All 290 test videos are 30 FPS, so anomaly windows now have seconds too (e.g. `Stealing019`: 91.0–93.0 s and 139.0–145.0 s). |

The gap between 21:45 and 00:16 was idle time between sessions.

### Part 2: run the pipeline and measure (README development-plan step 2)

| # | Start | End | Duration | What was done | Result |
| --- | --- | --- | --- | --- | --- |
| 19 | 01:40 | 01:49 | ≈9 min | Installed `motmetrics` 1.4.0 (new `eval` extra). Wrote `scripts/track_videos.py`, which saves tracks only and is resumable. Pilot 1: yolo11n/s/m at 640 on 2 validation clips. | 15–21 processed frames/s, about real time. |
| 20 | 01:50 | 01:59 | ≈9 min | Wrote `src/watchdog_cctv/evaluation.py` (IDF1/MOTA via motmetrics, ID mapping, owner-binding scoring) and `scripts/evaluate_virat.py`. Two fixes: (a) motmetrics' IoU helper uses `numpy.asfarray`, removed in NumPy 2, so we compute IoU ourselves; (b) **bug in the existing pipeline: BoT-SORT can change a track's class mid-sequence, which crashed the engine (`track 193 changed kind`).** Fixed in `tracking.py`: a class change continues under ID + 1,000,000. Added `--imgsz`. | 25/25 tests pass, 4 new. Overlaying ground truth on a frame confirmed the alignment; low recall comes from small, occluded people. |
| 21 | 01:56 | 02:07 | 11 min | Pilot 2, after the fix: yolo11n@640, n@1280, s@1280, m@1280. | **yolo11m@1280 is best**: person IDF1 0.32 (default 0.07), recall 34%, about 22 processed FPS. **Item recall is at most 2.4%**: VIRAT props (boxes, carts, assorted bags) are tiny and mostly not COCO backpack, handbag or suitcase. |
| 22 | 02:00 | 02:01 | ≈1 min | Oracle evaluation: the rules engine on ground-truth tracks, all 79 clips. | Default rules: coverage 37% (train) / 38% (validation), **owner accuracy 100%, 0 false alarms in 2.4 h**. |
| 23 | 02:01 | 02:03 | 34 s + ≈1 min | `scripts/tune_rules.py`: 54 + 108 grid candidates on train, best checked on validation. | Moderate set (`configs/rules_virat_moderate.json`): validation coverage 62%, accuracy 100%. Aggressive set (`configs/rules_virat_aggressive.json`): 77%, 100%, but 0.1 direction threshold and 0.2 s binding, so overfitting risk. 0 alerts for both. |
| 24 | 02:07 | 03:50 | 1 h 43 min | `track_videos.py` with yolo11m@1280 + BoT-SORT on all 79 VIRAT videos (2.67 h of footage), validation first. Output: `D:\watchdog-data\tracks\virat_yolo11m_1280_botsort`. | 79/79 clips, ≈21 processed FPS (≈42 source FPS), faster than real time at 15 FPS. |
| 25 | 03:50 | 03:58 | ≈8 min | End-to-end evaluation (`evaluate_virat.py`), both splits × default / moderate / aggressive rules. Fixed two crashes on a train clip that annotates only vehicles (`tracking_metrics` now returns empty; per-clip line skips IDF1). Reports: `logs/{validation,train}_yolo11m_1280_*.json`. | See the results table below. 25/25 tests still pass. |
| 26 | 04:05 | 04:17 | ≈12 min | Chose YOLO-World (open-vocabulary prompts) to improve item detection. Added `--item-classes` to the tracker, `watchdog video` and `track_videos.py`; Ultralytics auto-installed `clip` and downloaded `yolov8l-worldv2.pt` (338 MB). Pilot on the two pilot clips. | Item recall 2.4% → 9.9% on the pilot, so tried the full validation split (27). |
| 27 | 04:17 | 06:39 | 56 min compute (2 h 22 min wall) | YOLO-World-L @1280, conf 0.1, on the full validation split. Output: `tracks/virat_yolov8l-worldv2_1280_c0.1_botsort`. The first clip did not start until ≈05:42; the log gives no reason for the 85-minute delay (possibly the laptop or drive sleeping). | 34/34 clips, 16.7 processed FPS. |
| 28 | 06:39 | 06:44 | ≈5 min | Evaluated the YOLO-World validation tracks with default, moderate and aggressive rules. Reports: `logs/validation_yolov8l-worldv2_1280_c0.1_*.json`. | **Not feasible:** item recall 6.5% with 7% precision, and a false alert. YOLO-World dropped; moved to fine-tuning yolo11m (29). |
| 29 | 07:05 | 07:20 | ≈15 min (export 5 min 19 s) | YOLO-World was not feasible, so: fine-tune yolo11m on VIRAT boxes. Checked label completeness: only 2.3% of yolo11m person detections with confidence ≥ 0.6 have no DIVA person box (IoU < 0.3), so no pseudo-labels are needed. Wrote `scripts/export_yolo_dataset.py` (train split only; frames with items every 6th frame, others every 30th; every 5th clip held out as YOLO val, separately for clips with and without items), `scripts/train_detector.py`, and a test. The tracker now also accepts a class named `item`. Dataset: `D:\watchdog-data\yolo\virat_person_item`. | Train 7,260 images (25,862 person, 4,115 item boxes, 35 clips); held-out val 1,329 images (4,643 / 673, 8 clips). VIRAT validation split untouched. 26/26 tests pass. |
| 30 | 07:20 | stopped | — | `train_detector.py`: yolo11m (COCO) → person + item, imgsz 1280, batch 4, 4 data-loader workers, 30 epochs, patience 8. Output: `D:\watchdog-data\runs\detect\virat_person_item`. Claude Code stopped it during epoch 1 because system RAM ran low (16 GB laptop; on Windows each data-loader worker loads its own copy of PyTorch). No checkpoint was saved, so it has to start again from scratch. | Restarted after the user approved (see 31). |
| 31 | 14:20 | 14:29 | ≈9 min | Restart tuning. (1) `--workers 1`, batch 4: 1.2 s per batch, **8.05 of 8.15 GB VRAM**, so Windows spilled GPU memory into system RAM (97% commit, 1.3 GB free); 30 epochs would take ≈18 h. Stopped after 3 min. (2) Batch 2: 4.8 GB VRAM, 5.5 batches/s (≈11 images/s), ≈12.5 min per epoch, 30 epochs ≈6.3 h. Stopped after 2 min at the user's request. Ultralytics accumulates gradients to a nominal batch of 64, so the smaller batch keeps the effective batch size. | Final settings: batch 2, 1 worker, 15 epochs. |
| 32 | 14:29 | 18:06 | 3 h 37 min wall (≈2 h 55 min training; 2 stops) | `train_detector.py --epochs 15 --batch 2 --workers 1 --name virat_person_item_e15`. Log: `D:\watchdog-data\runs\train_virat_person_item_e15.log`. **Per-epoch metrics: [logs/training_virat_person_item_e15.md](logs/training_virat_person_item_e15.md)**, regenerated after every epoch by `scripts/training_log.py`. | Epoch 1 (13.5 min): precision 0.73, recall 0.42, mAP50 0.48, mAP50-95 0.20. Best so far, epoch 4: 0.78 / 0.57 / 0.64 / 0.31. **Claude Code stopped the run at ≈15:25, partway through epoch 5, for low system RAM** (other apps such as Discord were open). The epoch-4 checkpoint `weights/last.pt` is saved, so it can resume with `--resume`. Resumed at 15:45 (epochs 5–6 done; best epoch 5: 0.83 / 0.55 / 0.64 / 0.32). **Stopped again for low RAM at ≈16:14, partway through epoch 7**, although other apps were closed and 7.7 GB was free afterwards. The epoch-6 `last.pt` is saved. Resumed at 16:18 in the user's own terminal (outside Claude Code's background-job memory check) and finished all 15 epochs at 18:06 with no further stops. **Best checkpoint: epoch 11** (precision 0.80, recall 0.63, mAP50 0.695, mAP50-95 0.345), copied to `weights/yolo11m_virat_person_item.pt`. Curves: `logs/training_virat_person_item_e15_results.png`. |
| 34 | 18:07 | 18:22 | ≈15 min | Per-class validation of the best checkpoint on the held-out clips (`logs/val_best_per_class.log`). The first attempt hung: a data-loader worker cannot start when the script is piped through stdin on Windows; rerun with `workers=0`. | **Person** P 0.87, R 0.76, mAP50 0.83, mAP50-95 0.40. **Item** P 0.74, R 0.51, mAP50 0.56, mAP50-95 0.29 (673 item boxes, 490 images). 23 ms per image at 1280. |
| 35 | 18:18 | 18:56 | 37 min | `track_videos.py` with the fine-tuned detector on the 34 VIRAT validation clips (output `D:\watchdog-data\tracks\virat_yolo11m-ft-e15_1280_botsort`), then `evaluate_virat.py` with default / moderate / aggressive rules. Reports: `logs/validation_yolo11m-ft-e15_1280_*.json`. | ≈25 processed FPS. **Item recall 2.9% → 35.3%, precision 23% → 67%; moderate-rule binding 3/13 → 6/13 with 0 false alarms.** See the comparison table below. |
| 37 | 19:12 | 19:24 | ≈12 min | **ST-LSTM step 1: pairwise features, windows and labels** (README dev-plan step 3), on CPU while UCF tracking runs. New `src/watchdog_cctv/pairwise.py`, `scripts/build_windows.py`, `tests/test_pairwise.py` (6 tests). Feature schema agreed with the user (see "ST-LSTM input schema" below); `wrist_distance` = 0 with `pose_available` = 0 until pose is added as an ablation. Built windows from DIVA ground-truth tracks at 15 FPS: `D:\watchdog-data\windows\virat_gt_{train,validation}.npz` (+ `.json`). | Train: 971 windows from 43 clips (ownership 375 positive / 516 negative / 80 ignored; interaction none 694, carry 215, load_unload 39, handle 23). Validation: 260 windows from 34 clips (191 / 63 / 6; none 94, carry 126, load_unload 13, handle 27). No NaNs, 98.8% of frames have both boxes. 33/33 tests pass. Built in 26 s. |
| 38 | 19:26 | 19:33 | ≈7 min (training 12.6 s on CPU) | **ST-LSTM model and training.** User installed scikit-learn 1.9.1 (new `stlstm` extra; lock file refreshed). New `src/watchdog_cctv/stlstm.py` (BiLSTM, 12 standardized features + 3 masks → embed 64 → BiLSTM 64 → ownership logit + 4-way interaction logits; scikit-learn metrics), `scripts/train_stlstm.py` (AdamW 1e-3, weight decay 1e-2, cosine annealing, pos-weighted BCE + sqrt-inverse-frequency CE, early stopping on held-out train clips, box-gap rule and majority baselines), `tests/test_stlstm.py` (5 tests). First run on ground-truth windows: `D:\watchdog-data\runs\stlstm\baseline_gt`. | 38/38 tests pass. Best epoch 13 of 28. See "ST-LSTM baseline results" below. |
| 39 | 19:36 | 20:00 | ≈24 min (5 seeds trained in 2 min 36 s) | **ST-LSTM: detector-track test, threshold tuning, 5 seeds.** Built validation windows from the fine-tuned detector's tracks (`windows/virat_ft_validation`, labels via the predicted → ground-truth ID mapping). Added `stlstm.best_threshold` (F1-optimal cut-off on the selection clips, stored in `model.pt`), `scripts/evaluate_stlstm.py` (mean ± std over runs plus the gap rule on any window sets), 1 test. Trained seeds 0–4 (`runs/stlstm/gt_seed{0..4}`). Diagnosed missed owners and scored ownership per pair. | 39/39 tests pass. See "ST-LSTM: seeds, detector tracks, per-pair" below. |
| 40 | 20:01 | 20:15 | ≈14 min | **ST-LSTM (a) history features + (b) per-pair binding**, approved by the user. (a) Two causal pair-history features appended to the schema (14 total): `comotion_seconds`, `since_comotion`; windows rebuilt as `windows/virat_*_v2`; 5 seeds retrained (`runs/stlstm/hist_seed{0..4}`). (b) `stlstm.pair_scores` + `stlstm.bind_owners`: score every candidate pair every 15 frames, keep each pair's best score so far, bind an item once a pair reaches the run's threshold (highest score wins, binding kept); `scripts/evaluate_binding.py` scores it with the same `score_bindings` as the rules. A test caught a same-timestamp ordering bug in `bind_owners` (fixed: all scores at a time are updated before binding). Older 12-feature models still load (they read the first 12 columns). | 43/43 tests pass. See "ST-LSTM with history features and per-pair binding" below. |
| 41 | 20:15 | 20:27 | ≈12 min | **Git.** `git init`; `.gitattributes` (LF in the repo); three commits, each tested in an isolated worktree: pre-LSTM (27 tests), ST-LSTM baseline (39 tests), then the history features, per-pair binding and docs (43 tests). `data/`, `weights/`, `runs/` and `*.pt` stay ignored (VIRAT agreement). The user created [github.com/Tanu1007/WatchDog](https://github.com/Tanu1007/WatchDog) with a placeholder README; the commits were rebased onto it (keeping the project README) instead of force-pushing. | On GitHub `main`: `151c58e` pre-LSTM, `d9f12e1` ST-LSTM baseline, `709628a` history features + binding + docs, then log updates. At the user's request the commit messages were rewritten (20:35) to drop the `Co-Authored-By: Claude` trailer; code unchanged, force-pushed with a lease. |
| 42 | 20:28 | 20:35 | ≈7 min | Removed the `Co-Authored-By: Claude` trailer from every commit at the user's request (`git filter-branch --msg-filter`; trees unchanged) and force-pushed with a lease. | No trailers on GitHub; Tanvi Patel is the only author. |
| 43 | 20:22 | 20:38 | ≈16 min (5 seeds × 2 modes evaluated in 1 min 49 s) | **ST-LSTM binding inside the alert FSM.** `OwnershipEngine(binder=..., binding="rules" \| "learned" \| "hybrid")`: learned binding asks the binder for an owner; hybrid falls back to the co-motion rules; everything after binding (deposit, guard, alert) is the unchanged rule policy. `stlstm.ScheduledBinder` replays the causal binding schedule from `binding_events`; `engine.engine_options` builds it per clip. `--binding` / `--stlstm` / `--hop` added to `evaluate_virat.py` and `evaluate_ucf.py`. 5 tests. | 48/48 tests pass. See "Binding modes under one alert policy" below. |
| 36 | 18:56 | ≈21:15 | 2 h 25 min compute | `track_videos.py` on UCF-Crime test videos: Stealing, Shoplifting, Robbery, Burglary and Normal (194 videos, 7.7 h), yolo11m COCO at imgsz 640. Output: `D:\watchdog-data\tracks\ucf_crime_yolo11m_640_botsort`. One Normal video is 60 min long (≈17 min to process), which made progress look stalled. | 194/194 videos, 47.6 processed FPS. 1.10 M person and 52,935 item observations; 106 of 194 videos have any item track. |
| 44 | 21:22 | 21:30 | ≈8 min (scoring ≈5 min) | **UCF-Crime alert evaluation**: `evaluate_ucf.py`, rules (default and moderate) and hybrid ST-LSTM binding (5 seeds, moderate rules). Fixed an out-of-memory crash: `pairwise.track_arrays` allocated a full-length array per track, which on the 60-min video (54k frames, thousands of track fragments) × 5 parallel runs exhausted RAM. Now `sparse_tracks` + `dense` per scored pair; rebuilt validation windows are byte-identical to the saved ones; 1 test. | 49/49 tests pass. See "UCF-Crime alert results" below. |
| 45 | 23:15 | 23:20 | ≈5 min | Docs: merged the 14 ST-LSTM features into one table in "ST-LSTM input schema" (group, definition and plain-language meaning for each, plus the 3 masks); the history section now points to it. `ARCHITECTURE.md`: `pairwise.py` label 12-D → 14-D. | Docs only. |
| 33 | 14:40 | 14:55 | ≈15 min | UCF-Crime alert evaluation tooling, written while the GPU trains: `evaluation.score_alerts` (alert ↔ anomaly window matching with tolerance, lead time = window end − first alert, delay = first alert − window start), `scripts/evaluate_ucf.py` (theft and normal summaries, per category, false alerts per hour outside windows), `--categories` for `track_videos.py`, 1 test. Evaluation set: test-split Stealing 5, Shoplifting 21, Robbery 5, Burglary 13 (1.67 h, 18.5 min of labelled windows) and Normal 150 (6.0 h). All 320×240. | 27/27 tests pass; smoke test on dummy tracks OK. Detection waits for training to free the GPU (≈2–2½ h at imgsz 640). |

### Fine-tuning progress: yolo11m → person + item (run `virat_person_item_e15`)

Updated automatically after every epoch.

<!-- training:virat_person_item_e15 start -->
Source: `D:/watchdog-data/runs/detect/virat_person_item_e15/results.csv`. Updated 2026-11-25 18:05 after epoch 15 of 15.

Metrics are on the YOLO val clips held out from the VIRAT train split, for persons and items together. Elapsed is wall time since the run started. Ultralytics keeps the checkpoint with the best fitness (mostly mAP50-95) as `best.pt`.

| Epoch | Elapsed | Box loss | Class loss | Precision | Recall | mAP50 | mAP50-95 | Val box loss | Val class loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0:13:30 | 1.716 | 1.197 | 0.726 | 0.420 | 0.477 | 0.204 | 2.311 | 1.862 |
| 2 | 0:26:33 | 1.659 | 1.091 | 0.790 | 0.538 | 0.597 | 0.288 | 1.826 | 2.016 |
| 3 | 0:38:35 | 1.602 | 1.022 | 0.710 | 0.520 | 0.539 | 0.243 | 2.021 | 2.466 |
| 4 | 0:50:36 | 1.570 | 0.971 | 0.782 | 0.572 | 0.635 | 0.307 | 1.824 | 2.233 |
| 5 | 0:12:17 | 1.511 | 0.911 | 0.826 | 0.554 | 0.642 | 0.322 | 1.868 | 1.698 |
| 6 | 0:24:03 | 1.563 | 0.919 | 0.821 | 0.539 | 0.606 | 0.293 | 1.846 | 1.443 |
| 7 | 0:11:54 | 1.519 | 0.882 | 0.805 | 0.562 | 0.622 | 0.303 | 1.897 | 1.345 |
| 8 | 0:23:24 | 1.496 | 0.860 | 0.902 | 0.539 | 0.643 | 0.303 | 1.879 | 1.622 |
| 9 | 0:34:58 | 1.457 | 0.820 | 0.816 | 0.587 | 0.658 | 0.321 | 1.891 | 1.207 |
| 10 | 0:46:45 | 1.416 | 0.788 | 0.824 | 0.620 | 0.683 | 0.322 | 1.907 | 1.330 |
| **11** | **0:58:33** | **1.393** | **0.774** | **0.802** | **0.631** | **0.695** | **0.345** | **1.801** | **1.117** |
| 12 | 1:10:34 | 1.350 | 0.749 | 0.881 | 0.609 | 0.691 | 0.330 | 1.840 | 1.262 |
| 13 | 1:22:30 | 1.315 | 0.712 | 0.845 | 0.620 | 0.678 | 0.315 | 1.924 | 1.126 |
| 14 | 1:34:28 | 1.281 | 0.680 | 0.812 | 0.647 | 0.698 | 0.327 | 1.851 | 1.098 |
| 15 | 1:46:16 | 1.255 | 0.652 | 0.849 | 0.620 | 0.686 | 0.310 | 1.893 | 1.051 |
<!-- training:virat_person_item_e15 end -->

### Part 2 results (VIRAT, yolo11m@1280 + BoT-SORT, 15 FPS)

| Split | Person IDF1 | Person recall / precision | Person ID switches | Item recall |
| --- | --- | --- | --- | --- |
| Validation (34 clips, 1.0 h) | 0.415 | 44.6% / 67.0% | 387 | 2.9% |
| Train (45 clips, 1.6 h) | 0.426 | 49.2% / 71.8% | 621 | 2.9% |

Owner binding: items correctly bound / items with a ground-truth owner. Oracle = rules on ground-truth tracks; end-to-end = rules on detector tracks.

| Rules | Val oracle | Val end-to-end | Train oracle | Train end-to-end | False alarms (2.7 h) |
| --- | --- | --- | --- | --- | --- |
| Default | 5/13 (38%) | 0/13 (0%) | 13/35 (37%) | 1/35 (3%) | 0 |
| Moderate | 8/13 (62%) | 3/13 (23%) | 20/35 (57%) | 3/35 (9%) | 0 |
| Aggressive | 10/13 (77%) | 3/13 (23%) | 23/35 (66%) | 3/35 (9%) | 0 |

Every binding that could be judged named the correct owner (accuracy 100%, except 20/21 for moderate on the train oracle). Unjudged bindings, where a predicted track maps to no annotated item, rise with looser rules: 6 → 11 on validation, 13 → 34 on train. On predicted tracks the aggressive set gains nothing over moderate and makes 2–3× more unjudged bindings, so **moderate is the recommended rule set**. The gap between oracle and end-to-end is almost entirely item detection.

### Item detection: YOLO-World tried and dropped; yolo11m fine-tuned instead

The COCO-trained yolo11m found only 2.9% of VIRAT's items. **We first chose YOLO-World** (open-vocabulary prompts "backpack, handbag, suitcase, bag, box, cart", no training). **It was not feasible:** on the validation split it found 6.5% of items, but 93% of its item detections were wrong, and it caused the first false alert. **So we fine-tuned yolo11m on VIRAT's own person and item boxes**, which is the detector used from then on (`weights/yolo11m_virat_person_item.pt`). YOLO-World is no longer used; only the optional `--item-classes` flag remains in the code.

Evidence, VIRAT validation split (34 clips, 1.0 h, 13 owned items). The fine-tuned model never saw these clips; it was trained on 35 train clips and its checkpoint was chosen on 8 others.

| Metric | yolo11m@1280 (COCO) | YOLO-World-L @1280, conf 0.1 | **yolo11m fine-tuned on VIRAT @1280** |
| --- | --- | --- | --- |
| Person IDF1 / recall / precision | 0.415 / 44.6% / 67.0% | 0.453 / 51.8% / 59.3% | **0.600 / 71.7% / 74.9%** |
| Item IDF1 / recall / precision | 0.035 / 2.9% / 23.0% | 0.044 / 6.5% / 7.1% | **0.368 / 35.3% / 67.4%** |
| Binding, default rules | 0/13 (2 unjudged) | 3/13 (14 unjudged) | **4/13 (0 unjudged)** |
| Binding, moderate rules | 3/13 (6 unjudged) | 4/13 (43 unjudged) | **6/13 (3 unjudged)** |
| Binding, aggressive rules | 3/13 (11 unjudged) | 6/13 (76 unjudged), 1 false alert | **7/13 (8 unjudged)** |
| False alerts (1.0 h) | 0 | 1 | **0** |
| Processed FPS | ≈21 | ≈17 | **≈25** |

Every judged binding names the correct owner. With moderate rules, end-to-end binding (6/13) is now close to the ground-truth-track ceiling (8/13 oracle), so the remaining gap is mostly the rules, not detection. YOLO-World pilot runs and reports are kept in `logs/` (`pilot3_*`, `validation_yolov8l-worldv2_*`) for reference.

### ST-LSTM input schema (agreed 25 Nov, 19:12; features 13–14 added 20:01)

Per frame, per person–item pair: **14 features + 3 masks** (`pairwise.FEATURE_NAMES`, `pairwise.MASK_NAMES`). Features 1–12 are the originally agreed set; 13–14 are the pair-history features added in row 40. Distances are image-space (normalized box coordinates ÷ the person's box height, so near and far pairs look alike); speeds are person heights per second. Values are clipped to ±10. Pair features are set to 0 where either box is missing (the two speeds need only their own box; the history features keep their value). Every feature is causal: it uses only the current and earlier frames, so a live camera computes the same values.

| # | Feature | Group | Definition | In plain words |
| --- | --- | --- | --- | --- |
| 1 | `dx` | Position | Item center x minus person center x | How far right of the person the item is |
| 2 | `dy` | Position | Item center y minus person center y | How far below the person the item is |
| 3 | `box_gap` | Position | Minimum gap between the boxes (the rules engine's distance) | How close they are; 0 when touching |
| 4 | `center_distance` | Position | Distance between centers | Straight-line distance |
| 5 | `iou` | Position | Box intersection over union | How much the boxes overlap |
| 6 | `person_speed` | Motion | From the previous visible sample within 0.5 s | How fast the person moves |
| 7 | `item_speed` | Motion | Same, for the item | How fast the item moves |
| 8 | `velocity_cosine` | Motion | Cosine of the two velocities; 0 unless both move faster than 0.05 heights/s | Same direction? (1 = yes) |
| 9 | `relative_speed` | Motion | Magnitude of the velocity difference | ≈0 when the item is carried |
| 10 | `item_displacement` | Motion | Item's distance from where it was first seen in the clip | How far the item has been moved |
| 11 | `wrist_distance` | Pose | Placeholder: always 0 until pose is added (ablation) | Not used yet |
| 12 | `copresence_seconds` | Time | Time since the pair was first visible together, capped at 10 s, ÷ 10 | How long they've been together |
| 13 | `comotion_seconds` | History | Total co-motion time so far in the clip, capped at 10 s, ÷ 10 | How long they've moved together |
| 14 | `since_comotion` | History | Seconds since the last co-motion frame, capped at 30 s, ÷ 30 (1 if none yet) | How long ago they last moved together |

A frame counts as **co-motion** when both move faster than 0.05 heights/s, velocity cosine ≥ 0.7 and box gap ≤ 0.5 heights. Features 13–14 let a stationary owner stay recognized after putting the bag down.

| Mask | Meaning |
| --- | --- |
| `person_visible` | Person box seen in this frame |
| `item_visible` | Item box seen in this frame |
| `pose_available` | Pose keypoints available (always 0 for now) |

The model input per frame is these 17 values (14 standardized features + 3 masks).

Windows: 60 frames at 15 FPS (4 s), hop 30 (50% overlap). Candidate pairs: the boxes come within 0.1 (normalized image units) at least once. Splits are whole clips from `splits.csv`.

Labels (from DIVA): **ownership** = 1 if the person is an annotated actor with the item in an owner activity (same definition as the binding evaluation), 0 for other people near an owned item, −1 (ignore) when the item has no annotated owner. **Interaction** at the window's last frame: `none`, `carry` (Transport_HeavyCarry, Pull, Push), `load_unload` (Loading, Unloading), `handle` (PickUp, SetDown, Drop, Interacts). The deck's pickup / set-down / transfer split is not learnable from VIRAT: PickUp, SetDown and Drop have only 11 instances (≈16 s), and Object_Transfer and activity_carrying never involve an annotated item.

Train-set feature means (frames with both boxes), owner vs non-owner: `box_gap` 0.005 vs 2.91, `iou` 0.20 vs 0.02, `velocity_cosine` 0.33 vs 0.05, `dx` −0.02 vs 2.38. Most negatives are far-away people, so they are easy; hard negatives (a stranger next to the bag) are rare in VIRAT.

### ST-LSTM baseline results (ground-truth windows, run `baseline_gt`)

Trained on 880 windows from 35 train clips; checkpoint chosen on 91 windows from the 8 held-out train clips (the same clips held out for the detector); tested once on the 260 VIRAT validation windows. Threshold 0.5 for the LSTM; the gap rule's threshold (mean gap ≤ 0.0056 person heights) was tuned on the training clips.

| Ownership (254 test windows, 191 owner) | AUROC | F1 | Precision | Recall |
| --- | --- | --- | --- | --- |
| Box-gap rule | 0.948 | **0.947** | 0.962 | **0.932** |
| ST-LSTM | **0.973** | 0.886 | **0.969** | 0.817 |

| Interaction (260 test windows) | Macro-F1 | none | carry | load_unload | handle |
| --- | --- | --- | --- | --- | --- |
| Majority class (none) | 0.133 | — | — | — | — |
| ST-LSTM | **0.432** | 0.707 | 0.689 | 0.333 | 0.000 |
| Support | | 94 | 126 | 13 | 27 |

Reading: the LSTM ranks owners better than the rule (AUROC 0.973 vs 0.948) but its fixed 0.5 threshold misses more owners, so F1 is lower; the threshold should be calibrated on the selection clips. On ground-truth boxes, owners almost always touch their item, which makes the gap rule unusually strong; detector tracks (noisier boxes, gaps, ID switches) are the more realistic test. Interaction: carry vs none is learned; `handle` (23 training windows) is never predicted, and 42 of 126 carry windows are called `none`.

### ST-LSTM: seeds, detector tracks, per-pair (5 seeds, trained on ground-truth windows)

Test windows: `gt` = 260 windows from ground-truth tracks; `ft` = 183 windows from the fine-tuned detector's tracks (79 owner, 62 non-owner, 42 ignored because the item was not matched). ST-LSTM thresholds are tuned per seed on the selection clips (0.43–0.67).

| Ownership, per window | AUROC | F1 | Precision | Recall |
| --- | --- | --- | --- | --- |
| gt: ST-LSTM (mean ± std) | **0.978 ± 0.003** | 0.886 ± 0.017 | **0.979** | 0.809 |
| gt: gap rule | 0.948 | **0.947** | 0.962 | **0.932** |
| ft: ST-LSTM | **0.974 ± 0.005** | 0.832 ± 0.089 | **0.947** | 0.752 |
| ft: gap rule | 0.956 | **0.923** | 0.935 | **0.911** |

| Interaction macro-F1 | gt | ft |
| --- | --- | --- |
| ST-LSTM | 0.430 ± 0.029 | 0.433 ± 0.071 |
| (per class, gt) | none 0.70, carry 0.69, load_unload 0.30, handle 0.03 | none 0.78, carry 0.78, load_unload 0.04, handle 0.13 |

Findings:

1. **The ST-LSTM ranks owners better on every seed and on detector tracks** (AUROC 0.97–0.98 vs 0.95–0.96), with little seed-to-seed spread.
2. **At its chosen threshold it misses ≈20% of owner windows, so window-level F1 trails the rule.** Tuning the threshold on all training windows instead of the 91 selection windows does not fix it (F1 0.889 gt, 0.794 ft).
3. **Cause: stationary owners.** The 41 missed owner windows (seed 0) touch the item (median gap 0) but barely move (person speed 0.007 vs 0.17 heights/s for found owners; velocity cosine 0.01 vs 0.37). The model learned "owner = moves with the item". 28 of the 41 come from one clip (`VIRAT_S_040103_01_000132_000195`).
4. **Per pair (max score over the pair's windows), which is what the FSM needs** since it keeps a binding once made: gt 26 pairs, ST-LSTM F1 0.903 (AUROC 0.966) = rule F1 0.903 (AUROC 0.941); ft 23 pairs, ST-LSTM F1 0.954 ± 0.028 (AUROC 0.967) vs rule 0.933 (AUROC 0.933). With 23–26 pairs this is a tie within noise, not a win.
5. Interaction stays weak on the rare classes (`load_unload`, `handle`).

### ST-LSTM with history features and per-pair binding (25 Nov, 20:01–20:15)

**Schema change (approved by the user):** two causal pair-history features appended as #13 `comotion_seconds` and #14 `since_comotion`, so ownership evidence persists after a pair stops moving together (full 14-feature table in "ST-LSTM input schema" above). Both keep their value while a box is briefly missing. Every feature is causal (a test checks that features of a clip prefix equal the prefix of the full clip's features).

**Per window, 5 seeds each (mean ± std):**

| Ownership F1 | gt windows | ft (detector) windows |
| --- | --- | --- |
| Box-gap rule | 0.947 | 0.923 |
| ST-LSTM, 12 features | 0.886 ± 0.017 | 0.832 ± 0.089 |
| **ST-LSTM, 14 features** | 0.936 ± 0.032 | **0.984 ± 0.012** |

| Other metrics, 14 features | gt | ft |
| --- | --- | --- |
| Ownership AUROC | 0.996 ± 0.001 (rule 0.948) | 0.995 ± 0.003 (rule 0.956) |
| Ownership precision / recall | 1.000 / 0.882 | 0.980 / 0.987 |
| Interaction macro-F1 | 0.502 ± 0.065 (was 0.430) | 0.578 ± 0.084 (was 0.433) |

**Per-pair binding on the 34 validation clips (13 owned items), scored like the rules:**

| Owners bound correctly | Rules (moderate) | ST-LSTM 12 features | ST-LSTM 14 features |
| --- | --- | --- | --- |
| Ground-truth tracks | 8/13 (3 unjudged) | **12/13** on all 5 seeds (2.8 unjudged) | **12/13** on all 5 seeds (3 unjudged) |
| Fine-tuned detector tracks | 6/13 (3 unjudged) | 6.8 ± 0.4 (12 ± 2.5 unjudged) | **7/13** on all 5 seeds (13.2 ± 0.8 unjudged) |

Reading:

1. **The history features fix the stationary-owner problem at window level:** detector-track F1 rises from 0.83 to 0.98 and now clearly beats the rule (0.92); recall goes from 0.75 to 0.99.
2. **Per-pair binding with best-so-far scores beats the rules engine:** 12/13 vs 8/13 on ground-truth tracks and 7/13 vs 6/13 on detector tracks, with every judged binding correct. Best-so-far already gives per-pair memory, so at pair level the 12- and 14-feature models are close; the history features mainly make the per-window scores (and seeds) consistent.
3. **Caveat: more unjudged bindings on detector tracks** (≈13 vs 3 for the rules): the LSTM binds people to detected items that have no DIVA annotation. Some are real bags DIVA did not label, some are false detections; they cannot be scored as right or wrong, and the rules are more conservative. A higher binding threshold or a minimum item-track length would trade some coverage for fewer of these.
4. Still small samples (13 owned items, 183–260 windows); results are consistent across seeds but need more data before strong claims.

### Binding modes under one alert policy (VIRAT validation, 34 clips, 1.0 h; 14-feature ST-LSTM, 5 seeds; moderate rules)

Scored by `evaluate_virat.py` inside the engine (same as the earlier binding tables). "Oracle" = ground-truth tracks; "end-to-end" = fine-tuned detector tracks.

| Binding | Oracle correct | End-to-end correct | End-to-end unjudged | False alerts |
| --- | --- | --- | --- | --- |
| Rules | 8/13 | 6/13 | 3 | 0 |
| Learned (ST-LSTM) | **12/13** | 6/13 | 5 | 0 |
| **Hybrid** (ST-LSTM, rules fallback) | **12/13** | **7/13** | 7 | 0 |

All five seeds give identical counts; every judged binding names the right owner. Inside the engine, learned-only end-to-end binding is 6/13 rather than the 7/13 of `evaluate_binding.py`, because the engine only applies a binding when the item is observed at or after the bind time (and drops items after `track_retention_s`). **Hybrid is the recommended mode**: it keeps the rules' bindings and adds the LSTM's (stationary owners, short co-motion), at no false-alarm cost on VIRAT. Alert behaviour on real thefts is measured on UCF-Crime next.

### UCF-Crime alert results (test split; theft = Stealing 5, Shoplifting 21, Robbery 5, Burglary 13; 52 labelled windows, 1.67 h; Normal 150 videos, 6.0 h)

COCO yolo11m at 640 + BoT-SORT, 15 FPS. An alert inside a labelled window ± 2 s detects it; any other alert is false.

| Binding (rules after binding) | Theft windows detected | False alerts in theft videos | False alerts in Normal (6.0 h) | Normal videos with an alert |
| --- | --- | --- | --- | --- |
| Rules, default | 0/52 | 0 | 0 | 0/150 |
| Rules, moderate | 0/52 | 1 | 0 | 0/150 |
| Hybrid ST-LSTM, moderate (5 seeds) | 0–1/52 (Burglary017 on 2 seeds; lead 7.5 s) | 1–2 | 2–6 (0.3–1.0/h) | 2–5/150 |

Reading:

1. **The current alert rule almost never fires on UCF thefts.** It looks for one pattern: an item bound to an owner, set down, then handled by someone else. Most UCF thefts do not show that: shop or building property has no owner in view (Shoplifting, Burglary), the theft happens at 320×240 where COCO yolo11m rarely sees the object (items appear in only 106 of 194 videos), and Robbery rarely involves a tracked item.
2. **Hybrid binding adds false alarms on UCF** (2–6 in 6 h vs 0 for the rules), unlike on VIRAT where it added none. The ST-LSTM was trained only on VIRAT's high-resolution ground-truth tracks; on UCF's noisy low-resolution tracks it binds more people to items, giving the guard stage more chances to fire. It also varies by seed here.
3. **What this means:** on VIRAT, ST-LSTM binding clearly improves owner binding; on UCF, neither method is a theft detector yet. Next options: a theft cue that does not require a visible owner (e.g. item displacement by a person, using the interaction head), a stricter binding threshold for hybrid mode on unfamiliar cameras, UCF anomaly pretraining as the deck plans, and labelled campus clips.

### Part 3: owner-free theft alarm on UCF-Crime (30 Nov 2026, second machine: RTX 5060 Laptop, data at `C:\watchdog-data`)

| # | Start | End | Duration | What was done | Result |
| --- | --- | --- | --- | --- | --- |
| 46 | 19:10 | 19:21 | ≈11 min | New laptop setup: Python 3.12.10 (winget, user scope), venv `C:\watchdog-data\venv`, torch cu128, project extras, open_clip. Cloned the repo; branch `feature/ucf-theft-anomaly`. | 49/49 existing tests pass. |
| 47 | 19:21 | 19:41 | 20 min | `scripts/download_ucf_subset.py`: pulled 801 selected files straight out of the remote 103 GB zip using HTTP range requests (6 threads, CRC-checked). The files are all Stealing, Shoplifting, Robbery and Burglary videos, all 150 test Normal videos, and 240 seeded-random training Normal videos. `build_manifest.py` now works without the zip. | 31.8 GB, `DOWNLOAD_OK`; manifest `verify: 0 problems`. |
| 48 | 19:25 | 19:40 | ≈15 min | `src/watchdog_cctv/anomaly.py`: CLIP features, causal scorer, MIL loss, `SceneAlarm`, `StreamingScene`. Also `extract_ucf_features.py`, `train_anomaly.py`, `evaluate_ucf.py --anomaly/--alarms`, `watchdog video --anomaly`, and 13 tests, including live == offline scores on the same video. | 62/62 tests pass. |
| 49 | 19:45 | 20:11 | 25 min | Per-second CLIP ViT-B/16 features for 790 videos (40.3 h), in parallel with YOLO11m@640 + BoT-SORT tracking of the 194 test videos (finished ≈22:10). | 95× real time. |
| 50 | 20:12 | 20:50 | ≈40 min | Training iterations, chosen only on held-out *training* videos. (1) First run overfit within 3 epochs and was overconfident; at ≤ 0.5 FA/h on 3.2 h of held-out Normal, only 16/71 held-out theft videos alerted. (2) Lower learning rate, more dropout and weight decay, feature noise, a logit-spaced threshold grid, and selection by recall at the target. (3) Per-fold thresholds varied too much (0.09–0.995, a small Normal sample), so switched to stratified 5-fold CV with a fixed 20-epoch recipe and one threshold calibrated on the pooled out-of-fold Normal video (`calibrate_anomaly.py`; 240 videos, 18.7 h). | Threshold 0.921: 0.43 FA/h pooled, 123/356 held-out theft videos alerted. |
| 51 | 22:10 | 22:20 | ≈10 min | Final test evaluation, 5 folds × {scene, both} plus the rules baseline. Live check: `watchdog video --anomaly` on Robbery048 alerted at 20.0 s, the same as offline, with a ready evidence clip. | See the results below. |

### UCF-Crime results with the scene alarm (test split, same videos and ±2 s rule as above)

| Alarms | Theft windows detected (of 52) | False alerts in Normal (6.0 h) | Alerts outside windows in theft videos | Per-second AUROC |
| --- | --- | --- | --- | --- |
| Owner alarm only (rules, moderate) | 0 | 0 | 1 | n/a |
| Scene alarm only (5 folds) | 10.0 ± 2.8 (7–13) | 0 on every fold | 14 (8–19) | 0.922 |
| **Owner + scene (5 folds)** | **10.0 ± 2.8 (7–13)** | **0 on every fold** | 15 (9–20) | 0.922 |

| Category (both alarms) | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | --- | --- | --- | --- | --- |
| Stealing (7) | 4 | 2 | 2 | 3 | 4 |
| Shoplifting (25) | 1 | 0 | 2 | 3 | 2 |
| Robbery (5) | 2 | 0 | 0 | 1 | 2 |
| Burglary (15) | 5 | 5 | 3 | 4 | 5 |

Reading:

1. **The scene alarm detects real UCF-Crime thefts that have no visible owner** (0 → 10 of 52 windows on average) and still has no false alerts on 6 h of Normal video. The owner alarm adds nothing on UCF, as before, but stays in place for the campus case it was built for.
2. **The operating point is conservative.** The threshold was calibrated on training Normal video only, and test Normal ended with 0 alerts where the target would allow about 3. For information only, not used for any choice: the window count barely changes at threshold 0.5–0.8 (≈10/52), while alerts outside windows rise. The ranking is good (AUROC 0.92); the remaining misses are seconds the model never scores highly.
3. **Many "false" alerts in theft videos are early.** In fold 0, 14 of 18 alerts outside the windows fire *before* the labelled window (4–330 s), and 7 of the 41 missed windows had an alert in the 60 s before. Some are plausibly real cues such as casing; the ±2 s rule counts them as false.
4. **Shoplifting is the weak category** (0–3/25): concealment is subtle at 320×240.
5. Not done here: the stricter hybrid-binding threshold (`--binding-threshold`) needs the VIRAT ST-LSTM runs, which are on the other machine.

### Part 4: alarm timing and fold ensemble (1 Dec 2026)

**What changed:**
- **Re-alerting:** `AlarmPolicy.realert_s` lets a long high-score episode alert again, so an early alert no longer hides the theft that follows.
- **Ensemble:** one model that averages the 5 fold models (`runs/anomaly/ensemble/ensemble.json`).
- **Tuning:** `scripts/tune_scene_alarm.py` searches 36 timing policies: hold time 1/2 s, reset 1/2/5 s, smoothing 1/3 s, re-alert off/10/30 s.

**How it stays honest:**
- Every threshold comes from training Normal video only (≤ 0.5 FA/h).
- The ensemble threshold uses 20 inner models, so each training video is scored by models that never trained on it.
- Timing settings need labelled theft times, which only the test split has. They are chosen by nested 2-fold cross-validation over test videos (10 repeats); a score never comes from settings picked on the same videos.

| Scene alarm (test split, 52 theft windows, 6.0 h Normal) | Thefts detected | Normal false alerts | Stray alerts in theft videos |
| --- | --- | --- | --- |
| Before: single fold model, old timing (mean of 5) | 10.0 (7–13) | 0 | 13.6 |
| Ensemble, old timing | 11 | 0 | 13 |
| Single model, tuned timing (nested CV) | 11.9 ± 0.5 | 0 | 26.1 |
| **Ensemble, tuned timing (nested CV)** | **11.2 ± 0.8** | **0** | **16.4** |
| Ensemble, tuned timing chosen on all test videos (deployed; optimistic) | 14 (Stealing 3/7, Shoplifting 3/25, Robbery 2/5, Burglary 6/15) | 0 | 20 (incl. 1 owner-alarm) |

Deployed policy: threshold 0.921, persistence 1 s, reset 2 s, smoothing 3 s, re-alert every 10 s. Ensemble per-second AUROC is 0.925 (single models 0.922).

Reading:
1. **Timing and ensembling give a real but small gain**, about +1 to +2 thefts out of 52 by the honest estimate. Normal false alerts stay at 0.
2. **Re-alerting** drives most of it. It also adds stray alerts in theft videos, mostly before and after the labelled windows; the ensemble keeps these lower (16 vs 26).
3. **The ensemble is the deployed model.** It matches the single models on detection, with fewer stray alerts and no fold-to-fold lottery (single models ranged 7–13).
4. **The bottleneck is still the per-second scores.** Most missed thefts are never scored highly, especially Shoplifting. The next levers are the extra Normal training data (downloading now) and person-centred features.

### Part 5: all 800 training Normal videos (1 Dec 2026)

**What changed:**
- **Data:** downloaded the other 560 training Normal videos (58 GB), so all 800 are now used. Features for 69.1 h of new video took 28.6 min.
- **Retraining:** the same recipe as Part 4 (5 folds, 20 inner models, timing search), written to `runs/anomaly_n800`.
- **Calibration data:** threshold calibration now uses 87.8 h of out-of-fold training Normal video (was 18.7 h).

| Scene alarm (test split) | Thefts detected (of 52) | Normal false alerts (6.0 h) | Stray alerts in theft videos |
| --- | --- | --- | --- |
| 240 Normal, ensemble, tuned (nested CV) — Part 4 | 11.2 ± 0.8 | 0 | 16.4 |
| 800 Normal, single models, old timing | 13.8 (13–15) | 2 | 24.6 |
| 800 Normal, single models, tuned (nested CV) | 15.7 ± 0.5 | 0.5 | 46.0 |
| **800 Normal, ensemble, tuned (nested CV)** | **21.9 ± 1.3** | **2.2 (0.37/h)** | 78.5 |
| 800 Normal, ensemble, deployed (timing chosen on all test videos; optimistic) | 23 | 1 (0.17/h) | 79 (incl. 1 owner-alarm) |

Deployed ensemble (`runs/anomaly_n800/ensemble`): threshold 0.928, persistence 2 s, reset 2 s, smoothing 1 s, re-alert every 10 s. By category: Stealing 6/7, Shoplifting 7/25, Burglary 9/15, Robbery 1/5. Median lead 9 s. Per-second AUROC 0.914.

Reading:
1. **More Normal data is the biggest single gain so far.** The honest estimate roughly doubles (11.2 → 21.9 of 52) and Normal false alerts stay within the 0.5/h target. With 4.7× more calibration video, the threshold is set less defensively, and the models vary much less (single models 13–15, before 7–13).
2. **The cost is alerts inside theft videos.** Re-alerting every 10 s repeats alerts through long suspicious stretches: 61 of 79 fire before the labelled window and 25 lie within 30 s of one. From the full grid, for information only:

   | Re-alert setting | Thefts detected | Stray alerts in theft videos |
   | --- | --- | --- |
   | Every 30 s | 21 | 44 |
   | Off | 15 | ≈30 |

   This trade-off is a product decision (how many repeat alerts an operator sees during one incident).
3. Per-second AUROC fell slightly (0.925 → 0.914) while alarm-level detection rose. The extra Normal data mainly improved calibration of the score's high tail, which is what the alarm uses.

**Decision (user, 1 Dec): re-alert every 30 s.** The tuning was re-run with `--fix realert_s=30`; the other timing settings were still searched, and the threshold is still calibrated on training video only.

| 800 Normal ensemble, re-alert 30 s | Thefts detected (of 52) | Normal false alerts (6.0 h) | Stray alerts in theft videos |
| --- | --- | --- | --- |
| Nested CV (honest) | **19.2 ± 1.5** | 3.1 (0.52/h) | 44.5 |
| Deployed (`runs/anomaly_n800/ensemble_realert30`; optimistic) | **21** (Stealing 5/7, Shoplifting 5/25, Robbery 2/5, Burglary 9/15) | 3 (0.499/h) | 45 (incl. 1 owner-alarm) |

Deployed policy: threshold 0.818, persistence 2 s, reset 2 s, smoothing 3 s, re-alert 30 s. Median lead 13.7 s.

Compared with re-alerting every 10 s, this halves the repeat alerts (79 → 45) for 2 fewer detected thefts. The Normal false-alert rate is right at the 0.5/h target, with no margin, so it should be re-checked on new cameras.

### Part 6: scene-alarm rounds 1 and 2 — memory length, person crops, motion (2 Dec 2026)

Same 800-Normal recipe and re-alert 30 s as Part 5; each variant has its own nested-CV tuning and deployed ensemble under `C:\watchdog-data\runs\exp\`. The variant is chosen on held-out *training* thefts only.

| Experiment | Features | Memory (dilations) | Held-out training theft recall (selection metric) | Thefts, nested CV (of 52) | Normal FA per 6 h (CV) | Deployed thefts (of 52) | Deployed Normal FA/h | Stray alerts in theft videos | Stealing / Shoplifting / Robbery / Burglary (deployed) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mem13 (deployed baseline) | ucf_clip_b16 | 13 s (1,2) | 0.674 (240/356) | 19.2 ± 1.47 | 3.1 | 21 | 0.499 | 45 | 5/7 · 5/25 · 2/5 · 9/15 |
| mem61 | ucf_clip_b16 | 61 s (1,2,4,8) | 0.657 (234/356) | 17.6 ± 1.2 | 4.2 | 20 | 0.499 | 44 | 5/7 · 6/25 · 2/5 · 7/15 |
| mem125 | ucf_clip_b16 | 125 s (1,2,4,8,16) | 0.624 (222/356) | 17.7 ± 1.0 | 4.2 | 18 | 0.333 | 44 | 5/7 · 4/25 · 2/5 · 7/15 |
| **person** | **ucf_clip_b16 + ucf_person_b16** | **13 s (1,2)** | **0.739 (263/356)** | **20.3 ± 1.1** | **0.7** | **23** | **0.333** | **38** | **6/7 · 6/25 · 3/5 · 8/15** |
| motion | ucf_clip_b16 + ucf_motion_s3d | 13 s (1,2) | 0.430 (153/356) | 8.8 ± 0.6 | 0 | 10 | 0.000 | 23 | 2/7 · 2/25 · 1/5 · 5/15 |
| person_motion | ucf_clip_b16 + ucf_person_b16 + ucf_motion_s3d | 13 s (1,2) | 0.441 (157/356) | 9.9 ± 0.7 | 2 | 11 | 0.333 | 25 | 2/7 · 3/25 · 1/5 · 5/15 |

- **Recommended by the training-only metric (held-out training theft recall): `person`** (global CLIP + person crops, 13 s memory). Ensemble: `C:\watchdog-data\runs\exp\person\ensemble_realert30`.
- Compared with the deployed baseline `mem13` (19.2 CV, 21/52 deployed, 0.499 FA/h): 20.3 ± 1.1 thefts in nested CV (+1.1), 23/52 deployed (+2), Normal false alerts 0.7 per 6 h in CV (≈0.12/h) and 0.333/h deployed. That is **within the 0.5/h target**, with margin (the baseline sat right at it). Stray alerts in theft videos fall 45 → 38.
- Per category it gains on Stealing (5→6/7), Shoplifting (5→6/25) and Robbery (2→3/5) and loses one Burglary (9→8/15). Shoplifting is still the weak spot.
- Longer memory (61 s, 125 s) did not help; adding S3D motion features as configured roughly halved detection (likely a scale mismatch: unnormalized 1,024-D S3D vs unit-length CLIP). Person+motion inherits the motion problem.
- Per-second AUROC barely moves across variants (0.904–0.919); the gains are at the alarm level.
- **The default model has NOT been changed.** The README still points to `runs\anomaly_n800\ensemble_realert30`. Switching to `C:\watchdog-data\runs\exp\person\ensemble_realert30` is the user's decision.

### Part 7: scene-alarm round 3 — shoplifting and short thefts (2 Dec 2026)

Same recipe as Part 6 (person crops, 13 s memory, re-alert 30 s). Tried: a spike alarm path, category-balanced theft sampling, MIL top 1/32, and S3D motion with a LayerNorm per feature source. The variant is chosen on held-out *training* thefts only.

| Experiment | Training options | Held-out training theft recall (selection metric) | Thefts, nested CV (of 52) | Normal FA per 6 h (CV) | Deployed thefts (of 52) | Deployed Normal FA/h | Stray alerts in theft videos | Spike path deployed? | Stealing / Shoplifting / Robbery / Burglary (deployed) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current default (person crops, `runs\exp\person\ensemble_realert30`) | (none) | 0.739 | 20.3 ± 1.1 | 0.7 | 23 | 0.333 | 38 | no | 6/7 · 6/25 · 3/5 · 8/15 |
| **person_spike** | **(none)** | **0.739** | **20.2 ± 0.98** | **0.6** | **23** | **0.333** | **38** | **no (spike_threshold 0)** | **6/7 · 6/25 · 3/5 · 8/15** |
| bal | `--balance-categories` | 0.739 | 20.2 ± 1.25 | 2.5 | 23 | 0.499 | 40 | no (spike_threshold 0) | 6/7 · 5/25 · 3/5 · 9/15 |
| topk32 | `--topk-fraction 0.03125` | 0.711 | 20.6 ± 1.43 | 0.3 | 23 | 0.000 | 44 | no (spike_threshold 0) | 6/7 · 5/25 · 3/5 · 9/15 |
| bal_topk32 | `--balance-categories --topk-fraction 0.03125` | 0.719 | 20.6 ± 1.28 | 1.9 | 23 | 0.333 | 44 | no (spike_threshold 0) | 6/7 · 5/25 · 3/5 · 9/15 |
| pm_norm | `--per-source-norm (+ S3D motion features)` | 0.579 | 17.7 ± 0.78 | 1 | 19 | 0.166 | 36 | no (spike_threshold 0) | 4/7 · 5/25 · 3/5 · 7/15 |

- **Recommended by the training-only metric (held-out training theft recall): `person_spike`**, ensemble `C:\watchdog-data\runs\exp\person\ensemble_spike`. `person_spike` and `bal` tie at 0.7388; the plan kept `person_spike` (no extra training option). `topk32` 0.7107, `bal_topk32` 0.7191, `pm_norm` 0.5787.
- **The spike alarm path was never chosen.** In every experiment the timing search picked `spike_threshold` = 0, so the deployed policies are plain threshold + persistence. `person_spike` therefore deploys exactly like the current default: 23/52, 0.333 Normal FA/h (within the 0.5/h target), 38 stray alerts, nested CV 20.2 ± 0.98 (current default 20.3 ± 1.1).
- **Shoplifting did not improve.** Best deployed Shoplifting is 6/25 (current default 6/25); balanced sampling, top-k 1/32 and motion all reach 5/25. They trade one Shoplifting for one Burglary (8 → 9/15) at the same 23/52 total.
- `topk32` is the only variant with fewer Normal false alerts (0.000/h deployed, 0.3 per 6 h in CV) and a slightly higher CV mean (20.6 ± 1.43), but it has more stray alerts (44 vs 38) and a lower training metric, so the training-only rule does not pick it. `bal` reaches 0.499 FA/h deployed, right at the target.
- Motion with per-source LayerNorm (`pm_norm`) no longer collapses (round 2: about 10/52) but is still worse than without motion: 17.7 CV, 19/52 deployed, Stealing 4/7. Its per-second AUROC is the highest (0.921), so the gain does not reach the alarm level.
- **The default model has NOT been changed.** The README still points to `runs\exp\person\ensemble_realert30`. Since round 3 found nothing that deploys better, keeping it is the natural choice, but switching is the user's decision.
- Full numbers: `docs\logs\exp3_summary_round3.json` (copy of `C:\watchdog-data\runs\exp3\summary.json`). Models: `C:\watchdog-data\runs\exp3\<experiment>\` (`person_spike` reuses `C:\watchdog-data\runs\exp\person\`).

### Part 8: round 4 — extra shoplifting footage (2 Dec 2026)

- **Data:** Zenodo 10149996 (UET Lahore, CC BY 4.0, MD5-checked): 431 shoplifting + 363 normal clips, about 4 s each, 640x352 at 30 fps, trims of the same store recordings. Normalized to UCF format (`scripts/prepare_extra_videos.py`: letterbox to 320x240, 30 fps, mp4v; 0 duplicates or unreadable clips dropped) and saved under `C:\watchdog-data\raw\zenodo_shoplifting_norm`.
- **Leak check** (`scripts/check_extra_overlap.py`): the best CLIP cosine of any external second against any UCF test second is 0.928 (median 0.854, 99th percentile 0.910); 0 clips reached the 0.95 cut. The closest pair was inspected by eye: two different stores.
- **Protocol:** the external clips are only added to the training side of every fold (`train_anomaly.py --extra-train`). UCF folds, held-out videos, pooled calibration on UCF training Normal video (<= 0.5 FA/h), inner models, timing search (re-alert 30 s, spike searched) and the UCF test are unchanged.

| Variant | Training thefts alerted | Training Shoplifting | Nested CV windows | CV Normal FA / 6 h | Deployed windows | Normal FA/h | Stray alerts | Deployed Stealing · Shoplifting · Robbery · Burglary |
|---|---|---|---|---|---|---|---|---|
| current default (person) | 263/356 (0.739) | 13/29 | 20.2 ± 0.98 | 0.6 | 23/52 | 0.333 | 38 | 6/7 · 6/25 · 3/5 · 8/15 |
| ext (+ Zenodo clips) | 248/356 (0.697) | 13/29 | 19.5 ± 0.67 | 1.0 | 21/52 | 0.166 | 45 | 6/7 · 5/25 · 3/5 · 7/15 |
| ext_bal (+ Zenodo, category-balanced) | 269/356 (0.756) | 15/29 | 20.3 ± 1.27 | 1.7 | 23/52 | 0.166 | 47 | 6/7 · 4/25 · 3/5 · 10/15 |

- **Training-only rule picks `ext_bal`** (269 vs 263 held-out training thefts; Shoplifting 15/29 vs 13/29). Ensemble: `C:\watchdog-data\runs\exp4\ext_bal\ensemble_spike`.
- **But the gain does not reach the UCF test.** ext_bal deploys the same 23/52 as the current model; Shoplifting drops to 4/25 (current 6/25), Burglary rises to 10/15. Normal false alerts are lower deployed (0.166/h) but higher in nested CV (1.7 vs 0.6 per 6 h), and stray alerts on theft videos rise to 47 (current 38). Nested CV 20.3 vs 20.2 is within the spread.
- Plain `ext` is worse on every count. The external clips are short staged acts in bright modern stores, while UCF shoplifting is long, grainy CCTV; the domain gap likely explains why they do not help.
- **The default model has NOT been changed** (`C:\watchdog-data\runs\exp\person\ensemble_realert30`). Switching is the user's decision.
- Full numbers: `docs\logs\exp4_summary_round4.json`. Run log and checkpoints: `C:\watchdog-data\runs\exp4`.

### Part 9: round 5 — CamNuvem robbery footage (3 Dec 2026)

- **Data:** CamNuvem (Sensors 2022, doi 10.3390/s222410016): all 486 robbery videos (training 437 + test 49) from the authors' public Google Drive, real CCTV at about 320x240 / 30 fps. Only the robbery videos are used, because CamNuvem's normal videos are copied from UCF-Crime. Normalized with `scripts/prepare_extra_videos.py` (480 readable, unique clips), saved under `C:\watchdog-data\raw\camnuvem_norm`.
- **Leak check:** 10 of the 480 clips reach CLIP cosine >= 0.95 against a UCF test second (top 0.999), so CamNuvem does contain UCF footage; those 10 are excluded. 470 clips are used. Median best cosine 0.913.
- **Protocol:** same as round 4. The clips are only added to the training side of every fold; UCF folds, calibration (<= 0.5 FA/h on UCF training Normal video), timing search and the UCF test are unchanged.

| Variant | Training thefts alerted | Training Shoplifting | Nested CV windows | CV Normal FA / 6 h | Deployed windows | Normal FA/h | Stray alerts | Deployed Stealing · Shoplifting · Robbery · Burglary |
|---|---|---|---|---|---|---|---|---|
| current default (person) | 263/356 (0.739) | 13/29 | 20.2 ± 0.98 | 0.6 | 23/52 | 0.333 | 38 | 6/7 · 6/25 · 3/5 · 8/15 |
| cn (+ CamNuvem robbery) | 166/356 (0.466) | 10/29 | 8.8 ± 0.75 | 0 | 11/52 | 0 | 20 | 3/7 · 3/25 · 1/5 · 4/15 |
| cn_bal (+ CamNuvem, category-balanced) | 219/356 (0.615) | 13/29 | 14.2 ± 1.72 | 0 | 16/52 | 0 | 26 | 4/7 · 6/25 · 2/5 · 4/15 |
| cn_zen_bal (+ CamNuvem + Zenodo, balanced) | 220/356 (0.618) | 13/29 | 7.9 ± 0.70 | 0 | 10/52 | 0 | 23 | 4/7 · 2/25 · 1/5 · 3/15 |

- **Training-only rule picks the current default.** Every CamNuvem variant is worse on training held-out recall (166–220 vs 263 of 356) and on the UCF test (10–16 vs 23 of 52 windows).
- **Why:** 470 extra robbery videos give the model many easy, high-scoring positives, so UCF Normal video also scores higher and the calibrated threshold rises from 0.89 to 0.995+. False alerts drop to 0, but recall collapses. Shoplifting is at best unchanged (6/25 for cn_bal).
- **The default model has NOT been changed** (`C:\watchdog-data\runs\exp\person\ensemble_realert30`).
- Full numbers: `docs\logs\exp5_summary_round5.json`. Run log and checkpoints: `C:\watchdog-data\runs\exp5`.
- Code: commits `74eddd7` (Drive downloader, resumable `run_camnuvem_plan.py`), `0e980c5` (download retry). Resume script `C:\watchdog-data\start_camnuvem.ps1`; the hourly Claude task is disabled now that the round is done.
- Undo: revert those commits and this docs commit; delete `C:\watchdog-data\runs\exp5`, the `cn_*` files in the feature folders and `C:\watchdog-data\raw\camnuvem*`. No default model change to undo.

### Part 10: round 6 — remaining ideas (3 Dec 2026)

- **Protocol (unchanged):** thresholds calibrated on UCF training Normal video only (<= 0.5 false alerts/h), re-alert every 30 s, and after each idea the model carried forward is chosen on training data only (held-out training theft recall). The UCF test numbers are reported but never used for the choice. Run by `scripts/run_round6.py` (resumable, `C:\watchdog-data\start_round6.ps1`), started 2026-12-03 02:23, finished 2026-12-03 17:53 (the laptop slept for most of the night until sleep on AC was turned off at 11:05).
- **Result: after every idea the training-only rule kept the current default (global CLIP B/16 + person crops, `C:\watchdog-data\runs\exp\person\ensemble_realert30`).** No new model was carried forward.

| Model (idea) | Features / options | Train thefts alerted | Train Shoplifting | Nested CV windows (of 52) | Test windows (of 52) | Test with 30 s early warning | Shoplifting test (standard / early) | Normal FA/h | Stray alerts (standard / early) |
|---|---|---|---|---|---|---|---|---|---|
| **current (person), kept** | clip_b16 + person_b16 | 0.739 | 13/29 | 20.2 ± 0.98 | 23 | 28 | 6/25 / 9 | 0.333 | 38 / 29 |
| l14_frame (6) | clip_l14 + person_b16 | 0.730 | 16/29 | 24.3 ± 0.78 | 26 | 31 | 7/25 / 9 | 0.0 | 55 / 45 |
| track (7) | + ucf_track | 0.722 | 13/29 | 19.9 ± 0.54 | 22 | 29 | 5/25 / 8 | 0.333 | 44 / 35 |
| track_norm (7) | + ucf_track, `--per-source-norm` | 0.691 | 15/29 | 19.4 ± 1.02 | 22 | 28 | 4/25 / 8 | 0.0 | 48 / 38 |
| other_all (9) | `--extra-negative ucf_other_splits.csv` | 0.292 | 8/29 | 7.7 ± 0.64 | 10 | 12 | 4/25 / 5 | 0.499 | 27 / 21 |
| other_human (9) | `--extra-negative ucf_other_human_splits.csv` | 0.337 | 10/29 | 7.5 ± 1.02 | 9 | 12 | 3/25 / 5 | 0.333 | 23 / 16 |
| frame (10) | `--frame-clips <other test half>` | 0.652 | 12/29 | 18.8 ± 1.41 | 22 | 26 | 5/25 / 7 | 0.0 | 39 / 32 |

- **Idea 3 (early-warning score, scoring only):** counting alerts up to 30 s before a labelled theft window, the current model catches 28/52 instead of 23/52 and stray alerts in theft videos fall from 38 to 29; Normal false alerts unchanged. Reported for every model since.
- **Idea 6 (ViT-L/14):** kept current, because l14_frame's held-out training recall is slightly lower (0.730 vs 0.739). **Honest note: the UCF test disagrees.** l14_frame is better on test (nested CV 24.3 vs 20.2, deployed 26 vs 23 of 52, 31 vs 28 with early warning, Shoplifting 7/25 vs 6/25, 0 vs 0.33 Normal FA/h) and on training Shoplifting (16/29 vs 13/29), but it makes more stray alerts inside theft videos (55 vs 38). The training gap is small (about 3 of 356 thefts), so this is the one result worth a look in the morning. Because the whole-frame L/14 model did not win on training data, the ViT-L/14 person crops (about 5 h) were not extracted (`skip_person_l14`).
- **Idea 7 (tracking signals):** both variants lower on training (0.722, 0.691) and on test (22 of 52); more stray alerts. Kept current.
- **Idea 9 (other UCF categories as non-theft):** adding the other crime categories (550 files, 14.2 GB) as negatives collapses recall (training 0.29–0.34, test 9–10 of 52): those videos look too much like theft scenes, so the model learns to suppress them. Kept current.
- **Idea 10 (per-second labels on test halves):** each test half was scored by a model trained with the other half's per-second labels (52 windows merged; training recall is the mean of both models). Lower on training (0.652) and test (22 vs 23). Kept current. A model trained on all test labels would leave no untouched test set, so it was not built.
- **Default model not changed by the run.** Afterwards (3 Dec evening) the user switched the default to l14_frame; see SESSION_LOG step 25. Files: `C:\watchdog-data\runs\exp6` (results_all.md, status.json, plan.log); copies `docs\logs\exp6_results_round6.md`, `docs\logs\exp6_status_round6.json`. Code: commits `cc3d99e`, `868d698`. Details and undo notes: SESSION_LOG step 24.

### Part 11: review of rounds 1–6, confidence intervals, round 7 prepared (3 Dec 2026, Tanvi's laptop)

Dushyant's trained models and feature folders are on his laptop (`C:\watchdog-data`). The full UCF-Crime dataset is also on Tanvi's external drive (`D:\watchdog-data`: all videos, splits, labels, UCF test tracks), so round 7 runs here and rebuilds the features and the current default from scratch.

| # | Start | End | Duration | What was done | Result |
| --- | --- | --- | --- | --- | --- |
| 52 | ≈20:15 | ≈20:35 | ≈20 min | Reviewed Dushyant's branch (PR #2, 40 commits, 30 Nov–3 Dec): scene alarm, rounds 1–6, default model. Picked the next three steps: ViT-L/14 person crops, CLIP text-prompt features, confidence intervals. | Summary and plan below. |
| 53 | ≈20:40 | 21:04 | ≈25 min | `significance.py` + `scripts/compare_reports.py`: paired bootstrap over test videos (stratified by category) and exact McNemar test. Re-scores each report from raw alert times, so strict and early-warning counts both work. Run on the committed reports. | Results below; log `logs/2026-12-03_compare_reports.log`, JSON `logs/ci_*.json`. |
| 54 | ≈20:45 | 20:59 | ≈15 min | Text-prompt features: `features.text_features` / `TextPromptFeature` (derived kind `text`), `scripts/build_text_features.py`. `StreamingScene` now computes derived features from another source's vector each second (existing models unchanged). Checked with real CLIP ViT-B/16 (20 prompts × 512-D, logit scale 100). | Live == offline test with two text features passes. |
| 55 | 21:00 | 21:05 | ≈5 min | `scripts/run_round7.py`: idea 1 (extract `ucf_person_l14`, train `l14_person`), idea 2 (`text`, `text_norm` on top of the idea-1 winner), each compared with the carried-in model (intervals + McNemar). Smoke-tested the reporting on fake runs with committed reports. | 91/91 tests pass (78 before). |
| 56 | 22:00 | 22:12 | ≈12 min | Round 7 set up on `D:\watchdog-data`. Extraction speed measured: ViT-L/14 frame ≈17–27×, person crops ≈28× real time. Found that open_clip builds `ViT-L-14`/`openai` with plain GELU instead of QuickGELU (it only warns). On UCF frames the GELU and QuickGELU features have cosine 0.94 (ViT-L/14) / 0.97 (ViT-B/16). Round 7 here uses the `-quickgelu` models in new folders (`ucf_clip_l14q`, `ucf_person_b16q`, `ucf_person_l14q`) and retrains the l14_frame baseline with them. Started 22:12. | Running, resumable (`runs\exp7\plan.log`); expect ≈16–18 h. |
| 57 | ≈01:30 (4 Dec) | ≈01:45 | ≈15 min | Downloaded the Kaggle "Shoplifting Video Dataset" (kipshidze; re-upload of Mendeley `r3yjf35hzr`, MNNIT Allahabad, CC BY 4.0) to `D:\watchdog-data\external\kaggle_shoplifting` (not committed). 182 mp4 clips: 90 normal (16.9 min, median 11 s) and 92 shoplifting (16.8 min, median 11 s); 30 fps, 640×480 and 1920×1080. Staged in one office room (a table of boxes, people hiding items in bags or pockets), not real CCTV. Labels per clip. | Plan: after round 7, first a test-only check with the round 7 models, then a training experiment (adopted only if UCF does not get worse). |
| 58 | 06:00 | 06:21 | ≈20 min | Round 7 check: `ucf_clip_l14q` done (1,350 clips, 22:12–01:50). `ucf_person_b16q` logged 278 "NMS time limit 8.400s exceeded" warnings in 708 clips. On that warning ultralytics stops NMS and returns **no detections for the rest of the batch** (128 frames = 32 s), so some seconds lost their person crops. The cause: other threads keep the GPU busy with CLIP, so NMS waits. Ruled out: shared-YOLO thread race (0/24 wrong results in a 4-thread test; ultralytics locks its predictor) and a memory leak (memory flat; the falling "× real time" figure comes from 5.8 h and 9 h Normal videos still in progress). Fix: `features.disable_nms_time_limit()`, called by the person and track featurizers; test added (92/92 pass). Re-run on the same clips: 0 warnings, same speed. Deleted the 708 affected files and restarted round 7 at 06:21 (the frame features are kept). | Running; about 4 h added. **Open:** person and track features from earlier rounds (Dushyant's machine) were extracted with the same code, so they may have the same gaps; check their extraction logs for this warning. |

**Confidence intervals on earlier decisions** (95%, 10,000 resamples; windows of 52):

| Comparison | Counting | Windows (first → second) | Difference [95%] | McNemar (only first / only second, p) | Established? |
| --- | --- | --- | --- | --- | --- |
| 240 → 800 training Normal videos (re-alert 10 s) | strict | 14 → 23 | +9 [+3.1, +15.3] | 1 / 10, p = 0.012 | **Yes** |
| 240 → 800 training Normal videos (re-alert 30 s) | strict | 13 → 21 | +8 [+3.5, +13.5] | 1 / 9, p = 0.021 | **Yes** |
| 240 → 800 training Normal videos (re-alert 30 s) | 30 s early | 15 → 25 | +10 [+5.1, +15.7] | 0 / 10, p = 0.002 | **Yes** |
| Re-alert 10 s → 30 s | strict | 23 → 21 | −2 [−6.5, +2.2] | 4 / 2, p = 0.69 | No (stray alerts: −34 [−62, −10], yes) |
| Fold 0 → folds 1–4 of one recipe (30 Nov, scene only) | strict | 12 → 7, 7, 11, 13 | −5 to +1 | p = 0.06 to 1.0 | No |

Reading:
1. **More Normal training video is the one gain that is clearly real.** Every other change in rounds 1–6 moved the count by 1–3 windows, and each model's own interval is about ±7 windows wide. Those changes cannot be told apart on this test set.
2. **Re-alerting every 30 s instead of 10 s costs no detection we can measure**, and it clearly cuts repeat alerts.
3. **Training randomness is as large as most reported gains.** Fold models of the same recipe range 7–13. With few discordant windows (5 vs 0) the bootstrap interval alone looks decisive (fold 0 vs 1: [−8.7, −1.9]) while McNemar says p = 0.06. Rule from now on: a gain is established only if the interval excludes 0 **and** McNemar p < 0.05.
4. The l14_frame vs person comparison (26 vs 23) can't be checked yet: those per-clip reports are on the data machine (`C:\watchdog-data\eval\exp3_person_spike_both.json`, `exp6_l14_frame_both.json`). Run `scripts\compare_reports.py` on them there.

**Round 7** (`python scripts\run_round7.py --data D:\watchdog-data`, resumable). On the round-6 machine it starts from the current default (`runs\exp6\l14_frame\ensemble_early30`, GELU features). Elsewhere it first rebuilds that default as `runs\exp7\l14_frame` with QuickGELU features, so all round-7 comparisons are like-for-like. Every model is tuned and scored for the 30 s early warning, as the default is. Selection stays training-only; the results table adds the strict and early-warning differences against the carried-in model with intervals and McNemar p.
- Idea 1: `l14_person` = ViT-L/14 whole frame + ViT-L/14 person crops.
- Idea 2: `text` / `text_norm` = idea-1 winner + text-prompt features from the whole frame and the person crops (20 prompts: 10 theft, 10 ordinary scenes; 21-D each). A zero-shot check of the prompts alone is logged for information. Caveat: CLIP's text embeddings of "shoplifting in a store" and "shopping normally in a store" are close (cosine 0.95), so the prompts are expected to help as extra features for the trained scorer rather than on their own.

## Decisions and why

| Decision | Why |
| --- | --- |
| Public datasets only, no filming | Filming is out of scope for now; it may come back later if time permits. |
| VIRAT as the main dataset for owner–item work | It has real surveillance footage with person and object box tracks, plus PickUp, SetDown and Object_Transfer labels. |
| UCF-Crime for anomaly pretraining and alert evaluation | It has 1,900 real CCTV videos in 13 anomaly categories, including Stealing and Shoplifting, with temporal labels on the test set. |
| Full UCF-Crime zip rather than a 16 GB subset | Once the 1.86 TB drive was connected, space was no longer a constraint, and the normal training videos are needed for weakly supervised training. |
| `--stride 2` for VIRAT tracks | VIRAT is about 30 FPS; the deck's windows are 60 frames at 15 FPS. |
| Default scene model: whole-frame CLIP ViT-L/14 + ViT-B/16 person crops (`runs/exp6/l14_frame/ensemble_spike`) | User choice (3 Dec), after round 6. It lost the training-only metric narrowly (0.730 vs 0.739 held-out training recall) but did better on the UCF test (26 vs 23 of 52, 0 vs 0.33 Normal FA/h, nested CV 24.3 vs 20.2), so the test numbers are optimistic for it. Costs: more stray alerts in theft videos (55 vs 38) and a bigger CLIP model. Live run matches offline (max score difference 0.013). |
| Scene alarm timing tuned for 30 s early warning (`runs/exp6/l14_frame/ensemble_early30`) | User choice (3 Dec): an alert up to 30 s before a labelled theft counts as catching it. Re-tuned timing (persistence 1 s, smoothing 1 s, clear 5 s; threshold 0.825 from training Normal video) catches 34 of 52 that way (nested CV 33.6) vs 31 for the earlier timing, with 0 Normal FA/h and fewer stray alerts (41 vs 45). By the strict count it is 23 vs 26. |
| Previous default: global CLIP + person crops (`runs/exp/person/ensemble_realert30`) | User choice (2 Dec), after it won on the training-only metric (263 vs 240 of 356 held-out training thefts) and on test (20.3 vs 19.2 nested CV, 23 vs 21 deployed, 0.33 vs 0.50 Normal FA/h). Live run matches offline. |
| Scene alarm re-alerts every 30 s | User choice (1 Dec): about half the repeat alerts of 10 s for 2 fewer detected thefts (21 vs 23 of 52). |
| Item detector: fine-tuned yolo11m, not YOLO-World | YOLO-World was chosen first but was not feasible on VIRAT (6.5% item recall, 7% precision, a false alert). Fine-tuning yolo11m on VIRAT boxes gave 35% recall and 67% precision with no false alerts. |
| DIVA items = `Prop` and `Push_Pulled_Object` | Those are the object types involved in PickUp, SetDown and Object_Transfer. `Other` is a catch-all and can be added with `--item-types`. |

## Open items

- [x] Finish the UCF-Crime extraction and run `build_manifest.py --verify` (done 01:14, 0 problems).
- [ ] Optionally delete `UCF_Crimes.zip` (103 GB) once the check passes.
- [ ] Teammates accept the VIRAT usage agreement before using the data.
- [x] Put the repo under git (3 commits on `main`).
- [x] Push to GitHub: [Tanu1007/WatchDog](https://github.com/Tanu1007/WatchDog). Keep committing each finished stage.
- [x] Run YOLO11 and BoT-SORT on VIRAT and measure IDF1 and owner-binding accuracy against ground truth; tune thresholds (done; see Part 2).
- [x] Improve item detection (done: fine-tuned yolo11m, item recall 2.9% → 35% on validation).
- [ ] UCF-Crime alert evaluation: tracking running, then `evaluate_ucf.py`.
- [ ] Optional: re-tune rules on fine-tuned-detector tracks; try the fine-tuned detector on UCF-Crime.
- [x] ST-LSTM on 60-frame pairwise windows: baseline, history features, per-pair binding (done).
- [x] ST-LSTM binding in the alert FSM (`--binding hybrid`); VIRAT: 0 false alerts.
- [x] Score UCF-Crime alerts for rules vs hybrid (done: neither detects UCF thefts; hybrid adds 2–6 false alerts in 6 h).
- [x] UCF-Crime theft detection: owner-free scene alarm (Part 3); 7–13/52 windows, 0 Normal false alerts. Shoplifting is still weak.
- [ ] Measure `--binding-threshold` for hybrid ST-LSTM binding on UCF (needs the VIRAT ST-LSTM runs).
- [ ] Round 7 is running on Tanvi's laptop since 3 Dec 22:12 (`D:\watchdog-data\runs\exp7`; Part 11). When done, copy `runs\exp7\results_all.md` + `summary.json` into `docs/logs/`.
- [ ] Interval check of l14_frame vs person on the data machine (`scripts\compare_reports.py`, Part 11).
- [ ] ~~PENDING: UCF-Crime theft detection~~ ([GitHub issue #1](https://github.com/Tanu1007/WatchDog/issues/1), copy in [docs/issues/001-ucf-theft-detection.md](issues/001-ucf-theft-detection.md)): the owner-based alert rule misses thefts with no visible owner (0/52), and hybrid binding adds 2–6 false alarms in 6 h. Fix options: theft cue without an owner, stricter hybrid threshold on unfamiliar cameras, UCF anomaly pretraining, campus clips.
- [ ] Streaming binder for live `watchdog video`; pose ablation.
