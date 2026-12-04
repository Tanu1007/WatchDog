# UCF-Crime: the alert rule misses real thefts, and ST-LSTM binding adds false alarms there

**Status:** fix implemented on branch `feature/ucf-theft-anomaly` (30 Nov 2026), see "Fix" below; still open as a research problem (Shoplifting recall is low), [GitHub issue #1](https://github.com/Tanu1007/WatchDog/issues/1). Found on 25 Nov 2026 in the UCF-Crime test evaluation.

## What happens

On the UCF-Crime test split (52 labelled theft events in 44 videos, plus 6 hours of normal footage), WatchDog almost never raises an alert for a real theft:

| Binding mode | Thefts detected | False alarms on 6 h of normal video |
| --- | --- | --- |
| Rules | 0 of 52 | 0 |
| Hybrid ST-LSTM (5 seeds) | 0–1 of 52 | 2–6 |

On VIRAT the same system works well (owners found for 12 of 13 items, no false alarms), so the problem is specific to the kind of theft UCF-Crime shows.

## Why it fails, in plain language

WatchDog raises an alert for one specific story:

1. A person carries an item, so the system learns **"this bag belongs to this person"**.
2. The owner puts the item down and walks away.
3. **Someone else** stays at the item for more than about a second.

If the video doesn't show step 1, the system never knows who owns the item, so step 3 never looks suspicious.

### Scenario A: what WatchDog catches (the campus case)

> A student walks into the library carrying a backpack and puts it on a chair, then goes to the printer. A stranger walks up and picks up the backpack.

WatchDog sees the student carry the backpack (owner = the student), sees it put down while the student walks away, then sees a different person handling it. **Alert.**

### Scenario B: shoplifting, which WatchDog misses

> In a convenience store, a man takes a bottle off the shelf, slips it into his jacket and walks out without paying.

Nobody carried the bottle into the scene. It has been on the shelf the whole time, so WatchDog never assigns it an owner. The man is the *first* person to touch it, which looks exactly like an ordinary customer picking something up. **No alert.** The same applies to burglary: the TV in an empty house has no owner visible on camera.

### Scenario C: the item is never seen

> A grainy 320×240 camera shows someone grabbing a phone from a counter.

At this resolution the phone is a few pixels wide and is not one of the detector's item classes (it was trained on backpacks, handbags, suitcases and VIRAT's bags, boxes and carts). Items were detected in only 106 of the 194 UCF videos. No item, no owner, no alert.

### Scenario D: a false alarm from hybrid binding

> In a normal video, two friends stand next to a bag on a bench and talk. One of them leans over it for a couple of seconds.

The ST-LSTM was trained on clear, high-resolution VIRAT footage. On UCF's noisy video it is more willing to decide "the bag belongs to friend 1" just because friend 1 stood next to it. When friend 2 leans over the bag, the alert rule sees "a non-owner at the owner's item" and fires. The rules alone don't bind here, so they stay silent.

## Why it matters

The system as built is an **owner-protection** alarm (someone takes *your* bag). Most UCF-Crime thefts are **property thefts** with no owner on screen. We can't claim theft detection on UCF-Crime yet, and hybrid binding should not be used on unfamiliar, low-resolution cameras without tuning.

## Possible fixes

- [x] A theft cue that doesn't need a visible owner. Implemented as a **scene alarm** trained on UCF-Crime itself, instead of the track-based cue, because UCF items are rarely detected (see "Fix").
- [~] A stricter hybrid binding threshold on unfamiliar cameras: `--binding-threshold` was added to `evaluate_ucf.py` and `engine_options`. It is **not yet measured**: the VIRAT-trained ST-LSTM runs live on the other machine. Until then, use rules binding on UCF-like cameras.
- [x] UCF-Crime training, as planned in the project deck (weakly supervised on the train split).
- [ ] Labelled campus clips (currently out of scope) to evaluate the real deployment case.

## Evidence

- Results and analysis: `docs/WORKLOG.md`, section "UCF-Crime alert results".
- Reports: `docs/logs/ucf_rules_default.json`, `docs/logs/ucf_rules_moderate.json`, `docs/logs/ucf_hybrid_moderate_seed{0..4}.json`.
- Reproduce: `docs/SETUP.md`, section 8 (`scripts/evaluate_ucf.py`, with `--binding hybrid --stlstm ...` for the ST-LSTM).

## Fix (30 Nov 2026): owner-free scene alarm trained on UCF-Crime

**Idea.** Keep the owner alarm and add a second, independent alarm that needs no owner.

1. **Per-second features.** A frozen CLIP ViT-B/16 encoder embeds frames sampled at 4 fps; the embeddings are averaged into one feature per second.
2. **Scoring.** A small causal temporal model scores every second for theft-like activity. It only looks backwards, so a live camera gets the same score.
3. **Alarm.** It alerts once when the smoothed score stays above a threshold for 2 s while YOLO sees a person.

UCF-Crime only says *whether* a training video contains a theft, not *when*. So training uses multiple-instance learning: the most suspicious seconds of a theft video should score high, and every second of a Normal video should score low.

**Protocol, with no test-set tuning.**
- **Training data:** the official UCF-Crime *train* split, 356 theft-category videos (Stealing, Shoplifting, Robbery, Burglary) and 240 Normal videos.
- **Folds:** 5-fold cross-validation with a fixed recipe (20 epochs). Each training video is held out exactly once.
- **Threshold:** one value, 0.921, set so that the pooled out-of-fold Normal training video (240 videos, 18.7 h) gets ≤ 0.5 false alerts/h; it measured 0.43/h.
- **Testing:** the frozen models were evaluated once on the same 194 test videos and the same ±2 s matching rule as above.

**Results on the UCF-Crime test split (YOLO11m@640 + BoT-SORT tracks; mean of 5 fold models, range in brackets):**

| Alarms | Theft windows detected (of 52) | False alerts, 6.0 h Normal | Alerts outside windows in theft videos (1.67 h) | Per-second AUROC |
| --- | --- | --- | --- | --- |
| Owner alarm only (moderate rules), as before | 0 | 0 | 1 | n/a |
| **Owner + scene alarm** | **10.0 (7–13)** | **0 (all folds)** | 15 (9–20) | **0.922 (0.918–0.928)** |

By category (both alarms): Stealing 2–4 of 7, Burglary 3–5 of 15, Robbery 0–2 of 5, Shoplifting 0–3 of 25. Median lead time (window end minus alert) is 3–23 s.

**What this means.**
- WatchDog now detects real UCF-Crime thefts without a visible owner, about 1 in 5 labelled windows, while staying within the deck's false-alarm target on Normal video (0 vs ≤ 0.5/h).
- The per-second AUROC of 0.92 shows the scorer ranks theft moments well. Most misses come from the conservative operating point.
- Of the alerts outside the windows in theft videos, most fire *before* the labelled window (4–330 s early). Some of these are plausibly early cues such as casing, but the ±2 s rule counts them as false.
- **Shoplifting is still the weak spot** (concealment is subtle at 320×240).
- **Hybrid ST-LSTM binding:** the stricter-threshold option exists but is unmeasured here.
- Reports: `docs/logs/ucf_v2_*.json`, `docs/logs/anomaly_*`. Reproduce: `docs/SETUP.md` section 10b.

## Update (1 Dec 2026): alarm timing, ensemble, all 800 training Normal videos

The honest (nested cross-validation) estimate is now **21.9 ± 1.3 of 52** theft windows, up from 10.0, with 2.2 false alerts in 6 h of Normal video (0.37/h, within target).

The deployed ensemble gets 23/52 with 1 Normal false alert. By category: Stealing 6/7, Shoplifting 7/25, Burglary 9/15, Robbery 1/5.

Trade-off: re-alerting every 10 s adds many repeat alerts inside theft videos (79 in 1.67 h). Re-alerting every 30 s gives 21/52 with 44. See WORKLOG Parts 4–5.

**Deployed setting (user choice): re-alert every 30 s.** Honest estimate 19.2 ± 1.5 of 52. The deployed ensemble gets 21/52, with 3 Normal false alerts in 6 h (0.499/h, at the target) and 45 repeat alerts inside theft videos. By category: Stealing 5/7, Shoplifting 5/25, Robbery 2/5, Burglary 9/15.

**Update (2 Dec 2026): person-crop features are now the default.** The scene model adds CLIP features of enlarged crops around detected people. Honest estimate 20.3 ± 1.1 of 52. The deployed ensemble gets 23/52 with 0.33 Normal false alerts per hour and 38 stray alerts in theft videos. By category: Stealing 6/7, Shoplifting 6/25, Robbery 3/5, Burglary 8/15. Longer memory and S3D motion features, as configured, did not help (SESSION_LOG step 17).
