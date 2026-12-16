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
