## Idea 3: early-warning score

| Model | Features | Options | Train thefts alerted | Train Shoplifting | Nested CV windows (of 52) | Test windows (of 52) | Test with 30 s early warning | Shoplifting test (standard / early) | Normal FA/h | Stray alerts (standard / early) |
|---|---|---|---|---|---|---|---|---|---|---|
| current (person) (carried in) **(kept)** | ucf_clip_b16, ucf_person_b16 | - | 0.739 | 13/29 | 20.2 ± 0.98 | 23 | 28 | 6/25 / 9 | 0.333 | 38 / 29 |

Carried forward (training-only choice): **current (person)**.
Scoring only, no new model: with alerts up to 30 s before a window counted, the current model catches 28/52 instead of 23/52, and stray alerts in theft videos fall from 38 to 29. Normal-video false alerts are unchanged. Reported for every model from here on.


## Idea 6: bigger CLIP (ViT-L/14)

| Model | Features | Options | Train thefts alerted | Train Shoplifting | Nested CV windows (of 52) | Test windows (of 52) | Test with 30 s early warning | Shoplifting test (standard / early) | Normal FA/h | Stray alerts (standard / early) |
|---|---|---|---|---|---|---|---|---|---|---|
| current (person) (carried in) **(kept)** | ucf_clip_b16, ucf_person_b16 | - | 0.739 | 13/29 | 20.2 ± 0.98 | 23 | 28 | 6/25 / 9 | 0.333 | 38 / 29 |
| l14_frame | ucf_clip_l14, ucf_person_b16 | - | 0.730 | 16/29 | 24.3 ± 0.78 | 26 | 31 | 7/25 / 9 | 0.0 | 55 / 45 |

Carried forward (training-only choice): **current (person)**.
l14_frame_person was skipped: ViT-L/14 on the whole frame did not beat the carried-in model on training data, so the ViT-L/14 person crops (about 5 h) were not extracted.


## Idea 7: tracking signals

| Model | Features | Options | Train thefts alerted | Train Shoplifting | Nested CV windows (of 52) | Test windows (of 52) | Test with 30 s early warning | Shoplifting test (standard / early) | Normal FA/h | Stray alerts (standard / early) |
|---|---|---|---|---|---|---|---|---|---|---|
| current (person) (carried in) **(kept)** | ucf_clip_b16, ucf_person_b16 | - | 0.739 | 13/29 | 20.2 ± 0.98 | 23 | 28 | 6/25 / 9 | 0.333 | 38 / 29 |
| track | ucf_clip_b16, ucf_person_b16, ucf_track | - | 0.722 | 13/29 | 19.9 ± 0.54 | 22 | 29 | 5/25 / 8 | 0.333 | 44 / 35 |
| track_norm | ucf_clip_b16, ucf_person_b16, ucf_track | --per-source-norm | 0.691 | 15/29 | 19.4 ± 1.02 | 22 | 28 | 4/25 / 8 | 0.0 | 48 / 38 |

Carried forward (training-only choice): **current (person)**.



## Idea 9: other crime categories as non-theft

| Model | Features | Options | Train thefts alerted | Train Shoplifting | Nested CV windows (of 52) | Test windows (of 52) | Test with 30 s early warning | Shoplifting test (standard / early) | Normal FA/h | Stray alerts (standard / early) |
|---|---|---|---|---|---|---|---|---|---|---|
| current (person) (carried in) **(kept)** | ucf_clip_b16, ucf_person_b16 | - | 0.739 | 13/29 | 20.2 ± 0.98 | 23 | 28 | 6/25 / 9 | 0.333 | 38 / 29 |
| other_all | ucf_clip_b16, ucf_person_b16 | --extra-negative ucf_other_splits.csv | 0.292 | 8/29 | 7.7 ± 0.64 | 10 | 12 | 4/25 / 5 | 0.499 | 27 / 21 |
| other_human | ucf_clip_b16, ucf_person_b16 | --extra-negative ucf_other_human_splits.csv | 0.337 | 10/29 | 7.5 ± 1.02 | 9 | 12 | 3/25 / 5 | 0.333 | 23 / 16 |

Carried forward (training-only choice): **current (person)**.



## Idea 10: per-second labels (test halves)

| Model | Features | Options | Train thefts alerted | Train Shoplifting | Nested CV windows (of 52) | Test windows (of 52) | Test with 30 s early warning | Shoplifting test (standard / early) | Normal FA/h | Stray alerts (standard / early) |
|---|---|---|---|---|---|---|---|---|---|---|
| current (person) (carried in) **(kept)** | ucf_clip_b16, ucf_person_b16 | - | 0.739 | 13/29 | 20.2 ± 0.98 | 23 | 28 | 6/25 / 9 | 0.333 | 38 / 29 |
| frame | ucf_clip_b16, ucf_person_b16 | --frame-clips <other half> | 0.652 | 12/29 | 18.8 ± 1.41 | 22 | 26 | 5/25 / 7 | 0.0 | 39 / 32 |

Carried forward (training-only choice): **current (person)**.
Each half of the test videos was scored by the model trained on the other half's per-second labels; the table merges both halves (52 windows). Its training recall is the mean of the two models. A model trained on all test labels would leave no untouched test set, so it is not built.


