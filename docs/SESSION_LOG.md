# Session log

A running, step-by-step record of everything done in the Claude Code sessions on this laptop, so any step can be traced and undone. Newest entries go at the bottom. Detailed results live in [WORKLOG.md](WORKLOG.md); this file is the "what, why, where, how to undo" trail.

## How to go back

- Every code step is a git commit on branch `feature/ucf-theft-anomaly` (branched from `main` at `c80becb`). To inspect an older state: `git switch --detach <commit>`. To drop the newest commits locally: `git reset --hard <commit>`, but only if they were never pushed.
- `main` is untouched until the branch is merged.
- Data and models are outside git, under `C:\watchdog-data`. Each run writes to its own folder (listed below), so older runs stay in place unless an entry says they were deleted.

| Rollback point | Commit | State |
| --- | --- | --- |
| Before any work here | `c80becb` (`main`) | Owner alarm only; UCF 0/52 |
| Scene alarm v1 | `76d3ad8` | Code for the owner-free scene alarm |
| Scene alarm v1 + docs | `5058f88` | Results 7–13/52, 0 Normal false alerts |
| Timing + ensemble | `ee4addc` | Ensemble 11.2/52 (CV), 14/52 deployed, 0 Normal false alerts |
| 800 Normal videos | `71c9b03` | Ensemble 21.9/52 (CV), 23/52 deployed, 0.17–0.37 Normal FA/h (models in `runs\anomaly_n800`) |
| Re-alert 30 s (deployed) | `5ce834e` | Ensemble 19.2/52 (CV), 21/52 deployed, 0.499 Normal FA/h; model `runs\anomaly_n800\ensemble_realert30` |
| Round 1+2 code | `296d36a` | Longer memory, person-crop and motion features, resumable plan (results pending) |
| **Person crops default (current)** | `421a6c4` | 20.3/52 (CV), 23/52 deployed, 0.33 Normal FA/h; model `runs\exp\person\ensemble_realert30` |
| Round 3 code | `58b1c3f` | Spike path, balanced sampling, top-k, per-source norm (results pending) |
| Round 1+2 results (docs) | `1ffb757` | Person crops recommended: 20.3/52 (CV), 23/52 deployed, 0.333 Normal FA/h; default model unchanged |
| Round 3 results (docs) | `cbe3829` | Nothing beat person crops; spike path never chosen; Shoplifting ≤ 6/25; default model unchanged |

---

## 2026-11-30

### 1. Read the repository (≈21:55 local)
- Downloaded the repo as a zip (git was not available in that shell), read the README, the project context, ARCHITECTURE, SETUP, WORKLOG, issue 001 and the core code.
- Wrote `session.md` (outside the repo, in `Desktop\Watchdog\`) as a context summary.
- Undo: nothing to undo (read-only).

### 2. Environment on this laptop (19:10–19:21)
- RTX 5060 Laptop (8 GB). The installed Python 3.15 had no PyTorch build, so Python 3.12.10 was installed with winget (user scope).
- venv `C:\watchdog-data\venv`: torch cu128, project extras `[vision,eval,stlstm]`, open_clip_torch.
- Cloned the repo to `Desktop\Watchdog\WatchDog` and created branch `feature/ucf-theft-anomaly`.
- Check: 49/49 existing tests passed.
- Undo: delete `C:\watchdog-data\venv`; uninstall "Python 3.12" from Windows Apps.

### 3. UCF-Crime subset download (19:21–19:41)
- Decision (user): a theft-focused subset into `C:\watchdog-data`, outside OneDrive.
- `scripts/download_ucf_subset.py` uses HTTP range requests to pull individual files out of the remote 103 GB zip. It fetched 801 files (31.8 GB), all CRC-checked:
  - every Stealing, Shoplifting, Robbery and Burglary video
  - the 150 test Normal videos
  - 240 seeded-random training Normal videos
- `scripts/build_manifest.py` now works without the zip. Manifest `verify: 0 problems`.
- Files: `C:\watchdog-data\raw\ucf_crime\`, `splits.csv`, `annotations\ucf_crime_temporal.json`, log `docs/logs/2026-11-30_ucf_subset_download.log`.
- Undo: delete `C:\watchdog-data\raw\ucf_crime\UCF_Crimes`.

### 4. Owner-free scene alarm, code (19:25–19:40, commit `76d3ad8`)
- Decision (user): add a second alarm trained on UCF-Crime and keep the owner alarm.
- `src/watchdog_cctv/anomaly.py`:
  - CLIP ViT-B/16 features at 4 fps, averaged per second
  - causal temporal scorer
  - MIL loss for video-level labels
  - `SceneAlarm`: smoothed score ≥ threshold for 2 s while a person is present
  - `StreamingScene` for live video
- Scripts: `extract_ucf_features.py`, `train_anomaly.py`, `calibrate_anomaly.py`.
- `evaluate_ucf.py`: `--anomaly/--features/--alarms`, a per-second AUROC, and `--binding-threshold`.
- `watchdog video --anomaly <run>`.
- 13 new tests, including live == offline scores. 62/62 pass.
- Undo: `git revert 76d3ad8` (or reset to `c80becb`).

### 5. Features and tracks (19:45–22:10)
- CLIP features for 790 videos (40.3 h) in 25 min, written to `C:\watchdog-data\features\ucf_clip_b16\`.
- YOLO11m@640 + BoT-SORT tracks for the 194 test videos, written to `C:\watchdog-data\tracks\ucf_crime_yolo11m_640_botsort\`.

### 6. Training iterations (20:12–20:50)
- **Try 1:** 20% hold-out, lr 1e-3. The model overfit by epoch 3 and was overconfident; only 16/71 held-out theft videos alerted at ≤ 0.5 FA/h. Deleted.
- **Try 2:** stronger regularization and selection by recall at the target. Per-fold thresholds varied from 0.09 to 0.995. Overwritten.
- **Final:** stratified 5-fold CV, fixed 20 epochs, one threshold (0.921) calibrated on the pooled out-of-fold training Normal video (18.7 h, 0.43 FA/h).
  - Runs: `C:\watchdog-data\runs\anomaly\fold0..4`; calibration in `runs\anomaly\calibration.json`.
  - `model_fold_threshold.pt` keeps each fold's own threshold.

### 7. Test evaluation and docs (22:10–22:47, commits `d2114d7`, `5058f88`)
- **Owner + scene alarm:** 7–13 of 52 theft windows (mean 10); the owner alarm alone gets 0/52.
- **False alerts:** 0 in 6 h of Normal video on every fold.
- **Per-second AUROC:** 0.92.
- **Live check:** `watchdog video --anomaly` alerted at the same second as offline.
- Docs updated: WORKLOG Part 3, issue 001, SETUP 10b, ARCHITECTURE, README. Reports are in `docs/logs/ucf_v2_*`.
- Undo: `git revert d2114d7 5058f88`.

## 2026-12-01

### 8. Options to raise theft detection (discussion)
- Listed 10 options. The user chose (1) re-tuning the alarm timing and (2) a 5-fold model ensemble, plus keeping this log file.

### 9. Alarm timing and ensemble, code (start ≈00:10)
- `anomaly.py`:
  - `AlarmPolicy.realert_s` (default 0, which keeps the old behaviour): a long episode alerts again every N s.
  - `smooth()` and `fast_alert_times()`: a vectorized replay of `SceneAlarm` used for tuning. A test checks it gives identical alert times on 300 random cases.
  - `SceneScorer` loads an ensemble folder (`ensemble.json` lists the member runs; scores are the mean of member probabilities).
- `train_anomaly.py --exclude-fold J`: trains an "inner" model without folds k and J. The 20 inner models (`C:\watchdog-data\runs\anomaly\inner\k{k}_x{j}`) give ensemble scores on each training video from models that never saw it, so the ensemble threshold is calibrated without the test set.
- `scripts/tune_scene_alarm.py`: thresholds come from training Normal video only. The timing settings (persistence 1/2 s, reset 1/2/5 s, smoothing 1/3 s, re-alert off/10/30 s) are chosen by nested 2-fold cross-validation over test videos with 10 repeats, so the reported numbers are never from settings chosen on the same videos.
- Tests: 65/65 pass.
- Undo: the code changes are in the commit after `5058f88`; the old fold runs in `runs\anomaly\fold0..4` are not modified.
- Speed fix: `train_anomaly.py` calibration now uses `fast_alert_times`, which gives identical results to the old loop. Inner model k0_x1 was trained with the old loop (≈5 min); the rest use the new one.

### 10. Download the remaining training Normal videos (user request, started ≈00:20)
- `download_ucf_subset.py --train-normal 800` selects all 800 training Normal videos (1,361 files, 89.6 GB in total) and skips the 801 files already present. About 58 GB is new.
- Log: `C:\watchdog-data\download_ucf_normals.log`; file list: `raw\ucf_crime\subset_files_800normal.txt`.
- Plan: finish steps 9 and 10 on the current data first, so the gain from timing and ensembling is measured on its own. Then extract features for the new videos and retrain the folds with 800 Normal videos as a separate, comparable step.
- Undo: the original 240 training Normal videos are the ones with a `.npy` in `features\ucf_clip_b16`; delete any other `Training_Normal_Videos_Anomaly` files. (`subset_files.txt` now lists all 800.)

### 11. Results of steps 9 (timing) and 2 (ensemble) (≈00:45)
- 20 inner models trained (`runs\anomaly\inner`); policy search in `runs\anomaly\tuning\tuning.json`, copied to `docs/logs/anomaly_tuning_nested_cv.json`.
- **Honest (nested CV) estimate:** the ensemble with tuned timing finds 11.2 ± 0.8 of 52 thefts (before: 10.0), with 0 Normal false alerts and 16.4 stray alerts in theft videos (before: 13.6). Tuned single models: 11.9 ± 0.5, but 26.1 stray alerts.
- **Deployed:** `runs\anomaly\ensemble\ensemble.json` (mean of fold0..4; threshold 0.921, persistence 1 s, reset 2 s, smoothing 3 s, re-alert 10 s). On all test videos (optimistic, because the timing was chosen on them): 14/52, 0 Normal false alerts. Report: `docs/logs/ucf_v3_both_ensemble.json`.
- **Live check:** `watchdog video --anomaly runs\anomaly\ensemble` on Robbery048 alerted at 22.0 s, the same as offline.
- **Conclusion:** a small real gain. The per-second scores are now the bottleneck, which points to more Normal data (step 10, downloading) and person-centred features.
- Undo: to get the old behaviour, point `--anomaly` at `runs\anomaly\fold0` (the fold models are unchanged); the code is in the next commit.
- Download finished at 14:59: 1,361/1,361 files, 89.6 GB, `DOWNLOAD_OK` (all CRCs verified). All 800 training Normal videos are now on disk.

### 12. Retrain with 800 training Normal videos (started 14:59)
- `C:\watchdog-data\pipeline_n800.sh` runs: manifest → features for the new videos → 5 folds plus pooled calibration → 20 inner models → timing search.
- Everything is written to `C:\watchdog-data\runs\anomaly_n800\`; the 240-Normal models in `runs\anomaly\` are left as they are. Log: `C:\watchdog-data\pipeline_n800.log`.
- Pipeline stages:
  - features: 560 videos, 69.1 h of video, 28.6 min (15:27)
  - 5 folds plus calibration: 87.8 h pooled out-of-fold Normal, threshold 0.875 (15:31)
  - 20 inner models (15:42)
  - timing search (15:42)
- **Results** (copied to `docs/logs/anomaly_n800_*`, `ucf_v4_both_ensemble_n800.json`):
  - **Honest (nested CV):** the ensemble with tuned timing finds 21.9 ± 1.3 of 52 thefts (step 11: 11.2), with 2.2 Normal false alerts in 6 h (0.37/h, within target) and 78.5 stray alerts in theft videos (step 11: 16.4).
  - **Deployed** `runs\anomaly_n800\ensemble`: 23/52 and 1 Normal false alert. Stealing 6/7, Shoplifting 7/25, Burglary 9/15, Robbery 1/5.
- **Open decision for the user:** how often to re-alert. Every 10 s → 23 thefts, 79 stray alerts in theft videos; every 30 s → 21, 44; off → 15, ≈30.
- Undo: point `--anomaly` back at `runs\anomaly\ensemble` (240-Normal, step 11). Nothing in `runs\anomaly` was changed.

### 13. Re-alert every 30 s (user decision)
- `tune_scene_alarm.py` now takes `--fix NAME=VALUE` (pins a timing setting; the rest are still searched) and `--ensemble-dir`.
- Re-tuned with `--fix realert_s=30`:
  - **Honest (nested CV):** 19.2 ± 1.5 of 52 thefts, 3.1 Normal false alerts in 6 h (0.52/h), 44.5 stray alerts in theft videos.
  - **Deployed** `runs\anomaly_n800\ensemble_realert30` (threshold 0.818, persistence 2 s, reset 2 s, smoothing 3 s, re-alert 30 s): 21/52, 3 Normal false alerts (0.499/h, at the target), 45 stray, median lead 13.7 s. Stealing 5/7, Shoplifting 5/25, Robbery 2/5, Burglary 9/15.
  - Live check: `watchdog video` on Robbery048 alerted at 23.0 s, the same as offline.
- **This is now the recommended model:** `--anomaly C:\watchdog-data\runs\anomaly_n800\ensemble_realert30`.
- Undo: use `runs\anomaly_n800\ensemble` (re-alert 10 s, 23/52, 79 stray); it is left as it was.
- Note: the Normal false-alert rate is at the 0.5/h target with no margin, so re-check it on any new camera.

### 14. Comparison: 240-Normal ("anomaly") vs 800-Normal ("anomaly_n800") ensembles
- So all four are compared on equal terms, the 240-Normal ensemble was also tuned with `--fix realert_s=30`, written to `runs\anomaly\ensemble_realert30` and `docs/logs/anomaly_realert30_tuning_nested_cv.json`. All four were evaluated end to end with both alarms: `C:\watchdog-data\eval\cmp_*.json`.

| Version | Thefts (CV, honest) | Thefts (deployed) | Theft videos with a hit (of 44) | Normal FA (6 h) | Stray alerts in theft videos | Median lead |
| --- | --- | --- | --- | --- | --- | --- |
| anomaly (240), 10 s | 11.2 | 14 | 12 | 0 | 20 | 12.8 s |
| anomaly (240), 30 s | 11.8 | 13 | 11 | 0 | 14 | 14.0 s |
| anomaly_n800, 10 s | 21.9 | 23 | 20 | 1 | 79 | 9.0 s |
| **anomaly_n800, 30 s (current)** | **19.2** | **21** | **19** | **3 (0.499/h)** | **45** | **13.7 s** |

- At 30 s, the 800-Normal model finds 12 of the same thefts as the 240 model plus 9 more. The 240 model finds 1 theft the 800 model misses (Stealing019, first window).
- Trade-off: the 800-Normal model catches about 1.6× as many thefts, but its Normal false-alert rate is at the 0.5/h limit (240-Normal: 0) and it has about 3× the stray alerts in theft videos.
- Cost: both use the same features and models at run time. The 800 version needed 58 GB more raw video for training only, and the training data can be deleted after training.

### 15. Decision: keep anomaly_n800 at 30 s as the default (user)
- The default model stays `C:\watchdog-data\runs\anomaly_n800\ensemble_realert30`. The README example now points to it.
- Alternatives stay on disk for rollback or special cases:
  - `runs\anomaly\ensemble_realert30`: zero Normal false alerts, 13/52.
  - `runs\anomaly_n800\ensemble`: re-alert 10 s, 23/52, 79 stray alerts.
- Offered but not started: a stricter threshold on the n800 model to regain margin under the 0.5/h false-alert target.

### 16. Rounds 1 and 2 to catch more thefts in every category (user request, started 16:50)
- **Round 1:**
  - **(a) Longer memory:** 13 s (current), 61 s and 125 s causal context.
  - **(b) Person crops:** CLIP on enlarged crops around YOLO11n person boxes, mainly for shoplifting.
- **Round 2:** motion features, S3D (Kinetics-400) on the last 2 s, alone and together with person crops.
- **Protocol (same as before, for every variant):**
  - 5 folds on the train split with all 800 Normal videos
  - pooled out-of-fold calibration, ≤ 0.5 false alerts/h
  - 20 inner models
  - timing search with re-alert fixed at 30 s (nested CV over test videos)
  - end-to-end evaluation of the ensemble
  - **Selection** between variants uses only training data (held-out training theft videos that alert). Test numbers are reported for every variant but not used to choose.
- **Code:** commit `296d36a` (`features.py`, `--dilations`, multi-folder `--features`, `extract_ucf_features.py --kind`, `scripts/run_improvement_plan.py`). 69/69 tests pass.
- **Baseline reuse:** the 13 s variant is the deployed recipe, so its runs were copied from `runs\anomaly_n800` into `runs\exp\mem13` rather than retrained.
- **Outputs:**
  - experiments: `C:\watchdog-data\runs\exp\<name>`
  - new features: `features\ucf_person_b16`, `features\ucf_motion_s3d`
  - reports: `eval\exp_<name>_both.json`
  - summary: `runs\exp\summary.json`

#### RESUME INSTRUCTIONS (for any new session or after a restart)
1. Read `C:\watchdog-data\runs\exp\status.json` and the tail of `runs\exp\plan.log`.
2. If `state` is `running`, check that the `pid` is alive (`Get-Process -Id <pid>`). If it is, just wait.
3. If the process is gone and `state` is not `done`, restart it with:
   `powershell -NoProfile -ExecutionPolicy Bypass -File C:\watchdog-data\start_plan.ps1`
   Finished stages are skipped automatically.
4. If `state` starts with `failed`, read the stage log in `runs\exp\logs\` and fix the cause before restarting.
5. When `state` is `done`, write up `runs\exp\summary.json` here and in WORKLOG, then ask the user whether to make the recommended ensemble the default. The README still points at `runs\anomaly_n800\ensemble_realert30` until they agree.
- **Auto-resume:** an hourly scheduled task, "WatchDog: resume scene-alarm improvement plan" (id `watchdog-improvement-plan-resume`, at :21 past each hour; saved in Auto mode), follows the resume instructions above. It restarts the job if it stopped, and once everything finishes it writes up the results (step 17), commits locally without pushing, and leaves the default model unchanged. It runs while the Claude app is open; if the app was closed, it runs when the app next opens.
- Started 16:50. Person-crop extraction runs at about 100× real time (1,350 videos), alongside the 61 s and 125 s memory training. Motion extraction follows. Estimated total: 4–6 h.

### 16a. Failure, fix and pause (17:03–17:10)
- At 16:52 the first 61 s-memory fold failed while saving `metrics.json`: the multi-folder `--features` list holds Windows paths, which the JSON writer could not save. The model trained fine; only the report write failed.
- A second bug: after that failure the orchestrator released its lock while person-crop extraction kept running inside it.
- Fixed:
  - `anomaly._default` now writes paths as strings, with a test.
  - `run_improvement_plan.py` waits for extraction to finish before releasing the lock.
  - Tests: 70/70 pass.
- Stopped the job: 194 of 1,350 person-crop feature files were done, with no partial files.
- **Paused at the user's request (17:10):** nothing is running.
  - `runs\exp\status.json` has `"state": "paused"`.
  - The hourly scheduled task `watchdog-improvement-plan-resume` is **disabled**.
- **To resume later:**
  1. Run `powershell -NoProfile -ExecutionPolicy Bypass -File C:\watchdog-data\start_plan.ps1`. It continues from the 194 saved files and retrains mem61 fold0, whose report write had failed.
  2. Re-enable the scheduled task from the app's Scheduled section, or ask Claude to.

### 16b. Resumed (user request, 22:01)
- Restarted `C:\watchdog-data\start_plan.ps1` as process 8796. Person-crop extraction continued from the 194 saved files (1,156 left, about 55× real time).
- The 61 s memory variant restarted at fold 0. Fold 0 finished at 22:02, so the JSON path fix is confirmed.
- The hourly task `watchdog-improvement-plan-resume` is re-enabled. Its prompt now leaves a job with `"state": "paused"` alone.
- Expected order, all automatic: mem61 → mem125 → choose memory length (training-only metric) → person-crop experiment → motion extraction → motion and person+motion experiments → summary. Estimated total: about 6–7 h.

### 16c. Round 1a result: longer memory does not help (finished ≈23:43)

| Memory | Held-out training thefts alerted (selection metric) | Thefts, nested CV (of 52) | Normal FA per 6 h (CV) | Deployed thefts | Deployed Normal FA |
| --- | --- | --- | --- | --- | --- |
| **13 s (current)** | **240/356** | **19.2 ± 1.5** | 3.1 | **21** | 3 |
| 61 s | 234/356 | 17.6 ± 1.2 | 4.2 | 20 | 3 |
| 125 s | 222/356 | 17.7 ± 1.0 | 4.2 | 18 | 2 |

- The training-only metric picked 13 s; the test numbers point the same way.
- Longer context adds noise rather than signal at this data size, so the person and motion experiments use 13 s memory.
- Person-crop features finished (`FEATURES_OK`).
- At 01:09:
  - the person-crop experiment was on its last inner model
  - motion extraction was at 840 of 1,350 videos (46× real time)
- Note: `status.json` shows a stale `paused_note` key, re-written from the job's in-memory copy. It is harmless: the auto-resume check only reads `state`, which is `running`.

### 16d. Round 1b (person crops) and round 2 (motion) results (01:11 and 01:56)

| Variant | Held-out training thefts alerted (selection metric) | Thefts, nested CV (of 52) | Normal FA per 6 h (CV) | Deployed thefts | Deployed Normal FA/h | Stray in theft videos | Stealing / Shoplifting / Robbery / Burglary |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline: global CLIP, 13 s | 240/356 | 19.2 ± 1.5 | 3.1 | 21 | 0.499 | 45 | 5/7 · 5/25 · 2/5 · 9/15 |
| **+ person crops** | **263/356** | **20.3 ± 1.1** | **0.7** | **23** | **0.333** | 38 | 6/7 · 6/25 · 3/5 · 8/15 |
| + motion (S3D) | 153/356 | 8.8 ± 0.6 | 0 | 10 | 0 | 23 | 2/7 · 2/25 · 1/5 · 5/15 |

- **Person crops help on every measure that counts:**
  - more held-out training thefts (+23)
  - more test thefts (+1.1 CV, +2 deployed)
  - far fewer Normal false alerts (CV 0.7 vs 3.1 per 6 h, so the alarm is now well inside the 0.5/h target)
  - fewer stray alerts
- **Motion features, as configured, hurt badly.** A likely cause is scale: the S3D vectors are 1,024-D and unnormalized (norm ≈ 15), while the CLIP features are unit length, so they dominate the small scorer. This is a reasonable next fix (normalize or reduce them), not yet tried.
- The person+motion experiment is running (started 01:56); the final summary follows.

### 17. Results of rounds 1 and 2 (plan finished 2026-12-02 03:13; written up 03:23 by the scheduled task)

Round 1a memory choice (training-only metric): `mem13`. Test split: 52 labelled theft windows, 150 Normal videos (6.0 h).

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
- Full numbers: `docs\logs\exp_summary_rounds1_2.json` (copy of `C:\watchdog-data\runs\exp\summary.json`). Models: `C:\watchdog-data\runs\exp\<experiment>\`.
- Undo: revert this docs commit; no code, data or default model was changed.
- 04:06: checked the step 17 write-up against the raw reports; every number matches. The hourly task `watchdog-improvement-plan-resume` is disabled now that the plan is finished. The default-model decision is still open.

### 18. Person zoom-ins become the default model (user decision, 2 Dec ≈04:20)
- **Live checks:** `watchdog video --anomaly C:\watchdog-data\runs\exp\person\ensemble_realert30` matches offline exactly.
  - Robbery048: one alert at 21.0 s, evidence clip ready.
  - Burglary021: alerts at 31.0 s and 42.0 s.
  - Speed: about 38 s of processing for a 47 s clip on the laptop GPU, including YOLO11m tracking and the person detector.
- **Default updated:** README (path and numbers), SETUP (extract → plan → live command), the WORKLOG decision table, and issue 001.
- **New default:** `C:\watchdog-data\runs\exp\person\ensemble_realert30`. Policy: threshold 0.891, persistence 2 s, reset 5 s, smoothing 3 s, re-alert 30 s. Live use needs `yolo11n.pt` in the working folder; Ultralytics downloads it if missing.
- **Rollback:** point `--anomaly` back at `C:\watchdog-data\runs\anomaly_n800\ensemble_realert30`, or revert this commit. Nothing on disk was removed.
- **Why the new default still misses (29 missed windows):**

  | Category | Caught | Never scored high | Near miss (≥ 60% of threshold) | Alert in the 60 s before the window |
  | --- | --- | --- | --- | --- |
  | Shoplifting | 6/25 | 15 | 1 | 3 |
  | Burglary | 8/15 | 2 | 4 | 1 |
  | Robbery | 3/5 | 2 | 0 | 0 |
  | Stealing | 6/7 | 0 | 0 | 1 |

  - Missed shoplifting windows are very short: 2–15 s, 12 of 19 are ≤ 7 s.
  - People were detected in almost all of them (only 1 Shoplifting and 1 Burglary window had nearly no people).
  - Shoplifting has only 29 training videos, against 145 Robbery, 95 Stealing and 87 Burglary.

### 19. Round 3: shoplifting and short thefts (user go-ahead, started 04:15)
- **Changes (commit `58b1c3f`, all tests pass):**
  1. **Category-balanced theft sampling** (`--balance-categories`): Shoplifting has only 29 training videos.
  2. **Sharper MIL focus** (`--topk-fraction 0.03125`): missed shoplifting acts are mostly ≤ 7 s.
  3. **Spike alarm path** (`AlarmPolicy.spike_threshold`; searched with `tune_scene_alarm.py --spike`): one raw second far above the threshold alerts at once. Its threshold is tied to the main threshold and calibrated with it on training Normal video only. Aimed at short acts and the burglary near-misses.
  4. **Motion retried with a LayerNorm per feature source** (`--per-source-norm`), so the S3D vectors (norm ≈ 15) no longer drown out CLIP.
- **Experiments** (in `C:\watchdog-data\runs\exp3\`; `person_spike` reuses the current default's models):
  - `person_spike`
  - `bal`
  - `topk32`
  - `bal_topk32`
  - `pm_norm`: motion, with the best sampling/top-k setting by training-only metric
- **Protocol:** unchanged (folds, pooled calibration ≤ 0.5 FA/h, inner models, re-alert 30 s, nested CV, end-to-end evaluation; models chosen by training data only).
- **Start script:** `C:\watchdog-data\start_round3.ps1`. Status: `runs\exp3\status.json`; log: `runs\exp3\plan.log`.
- **Hourly task** `watchdog-improvement-plan-resume` re-enabled and retitled "WatchDog: resume scene-alarm round 3". It follows the same rules as before: restart unless paused, and write up the results as step 20 without changing the default model.
- **Resume by hand:** `powershell -NoProfile -ExecutionPolicy Bypass -File C:\watchdog-data\start_round3.ps1`.
- **Estimated time:** about 2–3 h.
- Note: the first launch used a start script with wrong log paths, so its console output went to `runs\exp\plan_stdout.log`. The script is fixed; the job itself was unaffected.

### 20. Results of round 3 (plan finished 2026-12-02 05:40; written up by the scheduled task)

Test split: 52 labelled theft windows, 150 Normal videos (6.0 h). All variants use global CLIP + person crops, 13 s memory, re-alert 30 s; the timing search included the spike path.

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
- Undo: revert this docs commit; no code, data or default model was changed.

## Step 21 - Decision after round 3 (2026-12-02)

- The user chose to **keep the current default** (person crops, `runs\exp\person\ensemble_realert30`). No code, model or data changed.
- The hourly scheduled task `watchdog-improvement-plan-resume` is turned off, since round 3 is finished.
- Undo: nothing to undo; to switch later, point the README default at another `ensemble_spike` from `docs\logs\exp3_summary_round3.json`.

## Step 22 - Round 4: extra shoplifting footage (2026-12-02)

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
- Code: commits `444fa03` (prepare, overlap check, `--extra-train`, resumable `run_shoplift_plan.py`), `4f06283` (summary fix). Resume: `C:\watchdog-data\start_shoplift.ps1`; Windows logon task `WatchDog-resume-round4`.
- Undo: revert those commits and this docs commit; delete `C:\watchdog-data\runs\exp4`, the `zen_*` files in the feature folders and `C:\watchdog-data\raw\zenodo_shoplifting*`. No default model change to undo.
- **Decision (2026-12-02):** after round 4 the user chose to keep the current person-crop model as the default (`C:\watchdog-data\runs\exp\person\ensemble_realert30`); `ext_bal` is not used.

## Step 23 - Round 5: CamNuvem robbery footage (finished 2026-12-03 02:02)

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

## Step 24 - Round 6: remaining ideas 3, 6, 7, 9, 10 (finished 2026-12-03 17:53)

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
- **The default model has NOT been changed** (README and configs untouched); switching to l14_frame or anything else is the user's decision.
- Files: per-idea results `C:\watchdog-data\runs\exp6\results_idea<N>.md`, all together in `results_all.md`, state in `status.json`, run log `plan.log`, step logs `runs\exp6\logs`. Copies in the repo: `docs\logs\exp6_status_round6.json`, `docs\logs\exp6_results_round6.md`. New features: `C:\watchdog-data\features\ucf_clip_l14`, `ucf_track`, other-category features in `ucf_clip_b16` / `ucf_person_b16`; other-category split files `C:\watchdog-data\ucf_other_splits.csv`, `ucf_other_human_splits.csv`; test halves `runs\exp6\test_half0.json`, `test_half1.json`.
- Code: commits `cc3d99e` (round 6 features, options and plan), `868d698` (3 trainings at once, track features during idea 6, L/14 person crops only if the whole-frame model wins). No code fixes were needed overnight after that.
- Laptop sleep on AC restored to 5 min (`powercfg /change standby-timeout-ac 5`); the hourly Claude task for round 6 is disabled.
- Undo: revert those commits and this docs commit; delete `C:\watchdog-data\runs\exp6`, `C:\watchdog-data\features\ucf_clip_l14`, `ucf_track`, the other-category files in `ucf_clip_b16` / `ucf_person_b16`, the two `ucf_other*_splits.csv` and the downloaded other-category videos (list in `raw\ucf_crime\other_category_files.txt`). No default model change to undo.

## Step 25 - Default model switched to l14_frame (2026-12-03 19:09)

- **User's choice** after round 6: "Switch to l14_frame". The default scene model is now `runs/exp6/l14_frame/ensemble_spike`: whole-frame CLIP ViT-L/14 + ViT-B/16 person crops, 5-fold ensemble, threshold 0.8389 (from training Normal video), persistence 2 s, clear 2 s, smoothing 3 s, re-alert 30 s.
- This overrides the training-only rule: l14_frame's held-out training recall is slightly lower (0.730 vs 0.739), and it was picked with the UCF test results in view, so its test numbers are optimistic. The README says so.
- **Test re-run on the new default** (`C:\watchdog-data\eval\default_l14_frame_recheck.json`, identical to round 6's report): 26 of 52 theft windows (31 with 30 s early warning), Stealing 6/7, Shoplifting 7/25, Robbery 2/5, Burglary 11/15; 0 false alerts in 6.0 h of Normal test video (150 videos); 55 stray alerts in theft videos (45 counting early warnings); per-second AUC 0.925.
- **Live check:** `StreamingScene` (the `watchdog video` path) on the first 60 s of Shoplifting005 gives the same per-second scores as the offline features (max difference 0.013, correlation 1.000). It loads ViT-L/14 for the frame and ViT-B/16 for the person crops from the model's feature specs. 77 unit tests pass.
- Changed: README (command, description, previous model kept as an option), docs/SETUP.md section 10b (how to build it), WORKLOG decisions table.
- Undo: revert this commit; the previous default `runs/exp/person/ensemble_realert30` is untouched.

## Step 26 - 30 s early warning set on the default model (2026-12-03 19:15)

- **User's request:** "set the 30s early warning so that it can catch more theft and test it again". Early warning was only a way of counting until now; it is now a setting.
- Code: `evaluation.score_alerts(..., early=)`; `--early-warning SECONDS` in `scripts/evaluate_ucf.py` and `scripts/tune_scene_alarm.py` (default 0 = old behaviour). An alert up to that many seconds before a theft window's labelled start counts as catching it, and is not a stray alert. New unit test; 78 tests pass.
- Re-tuned l14_frame's timing with `--early-warning 30` (same protocol: threshold from out-of-fold training Normal video at <= 0.5 FA/h, re-alert 30 s, timing by nested CV over test videos). Chosen: persistence 1 s, smoothing 1 s, clear 5 s, threshold 0.8249 (0.489 FA/h on training Normal). Default is now `runs/exp6/l14_frame/ensemble_early30`.

| l14_frame timing | Counting | Windows (of 52) | Stealing | Shoplifting | Robbery | Burglary | Normal FA (6 h) | Stray in theft videos | Nested CV |
|---|---|---|---|---|---|---|---|---|---|
| ensemble_spike (before) | strict | 26 | 6/7 | 7/25 | 2/5 | 11/15 | 0 | 55 | 24.3 |
| ensemble_spike (before) | 30 s early | 31 | 7/7 | 9/25 | 3/5 | 12/15 | 0 | 45 | - |
| **ensemble_early30 (new default)** | **30 s early** | **34** | 7/7 | 10/25 | 4/5 | 13/15 | 0 | 41 | 33.6 |
| ensemble_early30 | strict | 23 | 5/7 | 5/25 | 3/5 | 10/15 | 0 | 55 | - |

- Reports: `C:\watchdog-data\eval\l14_frame_spike_early30.json`, `l14_frame_early30_early30.json`, `l14_frame_early30_standard.json`; tuning `runs\exp6\l14_frame\tuning_early30\tuning.json`; logs `runs\exp6\logs\l14_frame_*early30*.log`.
- Caveat: an early warning is an alert before the labelled theft start; some are the build-up, some coincidence. The strict count drops from 26 to 23, so the extra catches are early ones.
- Undo: revert this commit and point `--anomaly` back at `runs/exp6/l14_frame/ensemble_spike`.
