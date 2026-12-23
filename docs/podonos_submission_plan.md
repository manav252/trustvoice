# Podonos submission: how the model and threshold are chosen

Written on 16 December 2026, **before** any v2 result exists. The git history of this file is the
record that the rule came first and was not adjusted after seeing scores.

## What can and cannot be known before submitting

- The Podonos labels are private. Only Podonos can measure our accuracy; every number we quote
  before their reply is an estimate and is labelled as one.
- Estimates for v1 (`experiments/ssl_cm/v1/`): about 94 % studio, about 95 % narrowband 8 kHz,
  about 89 % (at most 93.8 %) wideband 16 kHz. They combine the real-half proxy
  (`podonos_real_proxy*/summary.json`: public LJ Speech, VCTK and LibriTTS clips called real at
  the threshold) with the share of Podonos clips we call fake. They assume the Podonos real
  clips behave like those public originals after our channel simulation, which lacks AMR-NB,
  G.729, EVS and AMR-WB.

## Rules that protect the result

1. No Podonos clip, and no clip of VCTK, LJ Speech or LibriTTS, is used to train a model or to
   choose a threshold. The public corpora are used only to measure (the real-half proxy).
2. The threshold of a model is chosen by one fixed rule: the logit that minimises the mean of
   the balanced error on In-the-Wild and on the Indian test (both held out). v1: 6.25
   (`experiments/ssl_cm/v1/threshold.json`, committed before Podonos scoring).
3. Statistics of the unlabelled Podonos clips (for example the share called fake) are not used
   to choose between models or thresholds.

## Choosing between v1 and v2

v2 is submitted instead of v1 only if, with each model at its own threshold from rule 2, all
three hold; otherwise v1 is submitted:

1. In-the-Wild balanced error of v2 is lower than v1's (v1: 3.78 %).
2. Indian-test balanced error of v2 is at most 0.5 points above v1's (v1: 1.78 %).
3. On the real-half proxy, v2 calls at least as many real clips real as v1, pooled over the
   studio, 8 kHz and 16 kHz versions (v1: 94.6 %, 94.3 %, 94.7 %).

## Before sending

- One `predictions.csv` per track (`dataset`, `dataset_8k_nb`, `dataset_16k_wb`): 4,524 rows,
  columns `filename,label,latency_ms,audio_duration_sec`, labels `real`/`fake` from
  logit > threshold, every file of the track present once.
- Email to dfd-submission@podonos.com by 20 December 2026, sent by Manav Doshi.

## January 2027 round: v3

Added on 22 December 2026, **before** v3 is trained and before any model is scored on the new
clean-English set. The December rules above and their results stay as they are.

Why it changes: v2 missed condition 3. It called real 84.0 % of the real-half proxy, pooled (v1:
94.5 %). The December threshold rule only saw In-the-Wild and the Indian test, neither of which
is clean studio-like English, so nothing in it penalised false alarms there.

**Threshold.** The logit, on the same 0.25 grid, that minimises the mean of three terms:

1. balanced error on In-the-Wild;
2. balanced error on the Indian test;
3. balanced error on clean English: false alarms on real Hi-Fi TTS clips (dev and test, up to 40
   per reader, 9 readers) averaged with the misses on the In-the-Wild fakes.

Hi-Fi TTS is audiobook speech from LibriVox, like LibriTTS, but none of its 10 readers is in
LibriTTS train-clean-360 (the Podonos source), test-clean or test-other (our proxy); checked by
reader id. Reader 92 is left out because a Piper voice made from them is a v3 training fake.
Hi-Fi TTS is not used for training. Rule 1 holds: no VCTK, LJ Speech or LibriTTS clip and no
Podonos clip is used to train or to choose a threshold.

**v3 or v1.** Both models get a threshold from this January rule. v3 is submitted only if the
same three conditions hold (In-the-Wild balanced error lower than v1's; Indian at most 0.5
points above v1's; real-half proxy, pooled over the three versions, at least v1's). Otherwise v1
stays the submitted model.

    python scripts/ssl_cm_decide.py threshold --rule jan --run v3
    python scripts/ssl_cm_decide.py compare --rule jan --old v1 --new v3

**Known limits.** The proxy still lacks AMR, G.729 and EVS. v3 trains with AMR-NB, AMR-WB and
G.729, but not EVS, for which there is no packaged encoder.

**Result (22 December 2026): v1 stays.** Both at their January thresholds:

| | v1 (7.75) | v3 (2.0) | v3 passes |
|---|---|---|---|
| In-the-Wild balanced error | 3.51 % | 6.79 % | no |
| Indian balanced error | 3.42 % | 0.16 % | yes |
| Real-half proxy called real, pooled | 97.79 % | 77.01 % | no |

v3 is better on the Indian test but calls clean real English fake: at its threshold only 47.5 %
of the Hi-Fi TTS clips are called real (v1: 84.2 %). In-the-Wild EER: v1 3.12 %, v3 6.67 %.
The cause is not established. Files: `experiments/ssl_cm/decision_v1_vs_v3_jan.json`.

### v4 (fixed on 22-23 December 2026, before v4 is trained)

**What the v3 errors showed** (`experiments/ssl_cm/short_clip_test/`): short real clips are called
fake far more often than long ones, by v1 too. Cutting the same recordings from 4 s to 1.2 s and
repeating them to 4 s, as we score short clips, raised false alarms from 0 to 40 % (v1) and from 20
to 90 % (v3). Training clips were all at least 1.5 s. Half of the Podonos clips are 4 s or shorter.
v3 also calls some long clean clips fake; silent pauses may add to it (24 clips: 12 to 33 %).

**Changes in v4** (`research/training/ssl_cm.py`; everything else as v3):

1. half of the training clips, real and fake alike, are cut to 0.8-4 s and repeated to 4 s;
2. a tenth of them, real and fake alike, get digitally silent pauses;
3. clean studio English is added, real only: EARS (107 speakers, CC BY-NC 4.0), Expresso (CC BY-NC
   4.0) and Jenny (free with attribution). None is a Podonos source or in one of our tests.

**v4 or v1.** The January threshold rule and its three conditions, unchanged, plus a fourth:

4. on clips of at most 2 s (`experiments/ssl_cm/short_clips.tsv`: 134 real clean-English and 181
   fake In-the-Wild clips), v4's balanced error is lower than v1's (27.15 % at its January
   threshold; v3: 50.20 %).

v4 is submitted only if all four hold; otherwise v1 stays.

    python scripts/ssl_cm_decide.py threshold --rule jan --run v4
    python scripts/ssl_cm_decide.py compare --rule jan --short --old v1 --new v4

**Known limit.** These test sets have now guided the design of v4, so its numbers on them will be
somewhat optimistic. The Podonos labels stay hidden and unused.

**Result (23 December 2026): v1 stays.** v4 fails three of the four conditions. Both at their
January thresholds:

| | v1 (7.75) | v4 (1.0) | v4 passes |
|---|---|---|---|
| In-the-Wild balanced error | 3.51 % | 4.48 % | no |
| Indian balanced error | 3.42 % | 0.13 % | yes |
| Real-half proxy called real, pooled | 97.79 % | 97.16 % | no |
| Short clips, balanced error | 27.15 % | 31.85 % | no |

v4 repairs most of what went wrong in v3 (clean English called real 81.1 %, v3 47.5 %, v1 84.2 %)
but does not beat v1. Without a threshold, In-the-Wild EER is 2.71 % (v1 3.12 %) and short-clip EER
30.49 % (v1 23.82 %). The In-the-Wild gap is within noise: v4 minus v1 is -0.5 to +3.3 points (95 %
bootstrap over speakers). On short clips v4 calls as many real clips fake as v1 (41.0 %) and misses
more fakes (22.7 % against 13.3 %), so training on short pieces did not fix them.

The Indian set no longer separates good models: v1 and v4 both have 0 % EER on it. Its real clips are
all FLEURS and its fakes all MLAAD, and training used other parts of both, so recording differences
may help the models there. It should not be quoted as accuracy on Indian calls.

Exploratory, not part of the rule: averaging v1 and v4 (each logit divided by its standard deviation)
gives In-the-Wild balanced error 2.96 %, but short clips 29.76 % and the proxy 97.3 %, both worse than
v1, so it is not adopted. Files: `experiments/ssl_cm/decision_v1_vs_v4_jan.json`.
