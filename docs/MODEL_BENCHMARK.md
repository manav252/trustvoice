# Model Benchmark

One table per test set. **Our results** were measured in this repository; each row names the
committed results file. **Published results** are the authors' own numbers, quoted for context,
never mixed into our tables. Detector names:

- `aasist5`: AASIST, the ASVspoof 5 organisers' baseline (trained on ASVspoof 5 train). Deployed.
- `w2v2_aasist`: wav2vec 2.0 XLS-R 300M + AASIST (Tak et al., Odyssey 2022), trained on
  ASVspoof 2019 LA; run from an ONNX FP32 export (`research/models/antispoofing/w2v2_aasist.py`).

Both: one crop, the first 64,600 samples at 16 kHz (tiled if shorter). Calibration (logistic,
prior 0.5) and the three-way verdict band (5 % rule) are fitted on ASVspoof 5 `dev_calibration`
speakers and frozen for every other set. Intervals: speaker-level bootstrap, 1,000 resamples,
95 %. minDCF and EER: lower is better.

## Our results

### ASVspoof 5 dev, `dev_report` speakers (seeded 10 % subset)

Source: `experiments/baseline/experiment_a/results.json` (`asvspoof5_dev`). 1,546 bona fide,
5,626 spoof, 370 speakers. Unseen by `w2v2_aasist`; in-domain for `aasist5`'s training corpus
(different speakers).

| Detector | minDCF [95 % CI] | EER % [95 % CI] | ROC-AUC | min Cllr | Spoofs "likely synthetic" % | Bona fide "likely synthetic" % |
|---|---|---|---|---|---|---|
| aasist5 | 0.306 [0.278, 0.333] | 15.58 [14.66, 16.55] | 0.879 | 0.481 | 75.7 | 3.8 |
| w2v2_aasist | **0.147** [0.123, 0.174] | **6.72** [5.88, 7.46] | 0.974 | 0.246 | 93.7 | 7.6 |
| difference (w2v2 − aasist5) | −0.159 [−0.198, −0.118] | −8.86 [−10.09, −7.68] | | | | |

Per-attack EER % (aasist5 / w2v2_aasist): A09 4.07 / 2.63, A10 4.41 / 2.14, A11 3.09 / 13.90,
A12 72.48 / 1.93, A13 9.84 / 1.82, A14 0.57 / 0.14, A15 10.66 / 17.79, A16 12.41 / 3.89.
`w2v2_aasist` is worse on A11 and A15.

### In-the-Wild (seeded 10 % subset)

Source: `experiments/baseline/experiment_a/results.json` (`in_the_wild`). 1,996 bona fide,
1,182 spoof, 54 speakers. Unseen by both. Calibration and band frozen from ASVspoof 5.

| Detector | minDCF [95 % CI] | EER % [95 % CI] | ROC-AUC | Spoofs "likely synthetic" % | Bona fide "likely synthetic" % |
|---|---|---|---|---|---|
| aasist5 | 0.746 [0.553, 0.887] | 26.81 [20.14, 32.67] | 0.809 | 95.6 | **59.1** |
| w2v2_aasist | **0.262** [0.173, 0.364] | **11.35** [7.48, 16.23] | 0.958 | 83.2 | 5.8 |
| difference | −0.484 [−0.650, −0.278] | −15.46 [−23.33, −6.66] | | | |

Load check: our ONNX scores against the mirror's published PyTorch scores on the same 3,178
clips: Spearman 0.9998, median absolute difference 0.005.

### IndicSynth Hindi pilot (spoof only)

Source: `experiments/baseline/experiment_a/results.json` (`indicsynth_hindi_spoof_only`). 400
generated Hindi clips, resampled 24 → 16 kHz; no real Hindi speech, so no EER.

| Detector | Spoofs "likely synthetic" % [95 % CI] |
|---|---|
| aasist5 | 19.3 [10.0, 30.3] |
| w2v2_aasist | 25.0 [7.1, 36.6] |
| difference | +5.8 [−14.8, +22.0], not significant |

Both detectors miss most Hindi fakes.

### TrustVoice SSL detector v1 on In-the-Wild (held out)

Source: `experiments/ssl_cm/v1/itw/` (`scripts/eval_ssl_cm.py`, 2026-12-15). Model: XLS-R 300M +
layer mix + attentive pooling, trained on Kaggle (`research/training/ssl_cm.py`, 20,000 steps)
on FLEURS (32 languages), ASVspoof 5 train (part aa) and MLAAD v12 (703 non-Indian models).
In-the-Wild was never used in training. Same seeded 10 % subset as the rows above (1,996 real,
1,182 fake); 95 % bootstrap over speakers.

| Detector | EER % [95 % CI] |
|---|---|
| aasist5 (app today) | 26.81 [20.14, 32.67] |
| w2v2_aasist | 11.35 [7.48, 16.23] |
| **TrustVoice SSL v1** | **3.12** [1.29, 5.58] |

At the training threshold (logit 0) it calls 61 % of real clips fake (accuracy 61.4 %): the
scores are shifted on real-world audio. Accuracy by threshold, *chosen on this same set, so
in-sample*: logit 5 91.1 %, 6 95.2 %, 7 97.1 % (false alarms 2.3 %, misses 4.0 %), 8 96.7 %.
The threshold for any other test must be fixed before seeing that test's results.

### MLAAD v12 Indian languages (spoof only, evaluation only)

Source: `experiments/hindi/mlaad_indian_pilot/results.json` (`scripts/mlaad_indian_pilot.py`, run
2026-12-13). 760 synthetic clips: 20 per model (seed 1234), 38 TTS models in 11 Indian languages,
all 22.05 kHz clean audio, through the app path (aasist5). MLAAD has no genuine speech, so there is
no false-alarm rate and no EER. CC BY-NC 4.0, research use; never used for training.

| Set | Models | "Likely synthetic" % | "Likely genuine" % |
|---|---|---|---|
| All 11 languages | 38 | **73.7** [66.6, 80.3] (bootstrap over models) | 0.7 |
| Hindi | 11 | 65.5 | 0.0 |
| Tamil | 6 | 59.2 | 4.2 |
| Bengali | 4 | 93.8 | 0.0 |
| Marathi / Gujarati / Kannada / Malayalam | 3 each | 66.7 / 83.3 / 86.7 / 95.0 | 0.0 |
| Urdu | 2 | 70.0 | 0.0 |
| Punjabi / Odia / Nepali | 1 each | 65.0 / 85.0 / 65.0 | 0.0 |

The rest are "inconclusive". Weakest models (20 clips each, so each figure is about ±20 points):
Tamil HeyGen-Voice-1 0 %, Hindi Ringg Squirrel TTS v1.0 25 %, Hindi Voxtral 30 %, Marathi drama-3
45 %, Hindi XTTS v2 50 %. Fakes are rarely called genuine, but about a quarter are left undecided.

### T7 pilot1: one consenting speaker against Qwen3-TTS clones of their voice

Sources: `experiments/realworld/pilot1/clips.tsv` (aasist5, through the app path) and
`experiments/realworld/pilot1/w2v2_aasist_raw_scores.tsv` (raw scores). 10 real laptop-mic
clips, 10 clones of the same sentences (Qwen3-TTS-12Hz-0.6B-Base, 2025). One speaker, one
microphone, one generator: an illustration, not an error rate.

| Detector | Pairwise ordering (real above clone), % of 100 pairs | Verdicts |
|---|---|---|
| aasist5 | 96 | clones: 10/10 "likely synthetic"; real: 7 inconclusive, 3 "likely synthetic" |
| w2v2_aasist | **26** (worse than chance) | not computed |

Possible confound: the real clips carry room noise and microphone colouring; the clones are
clean. A replayed-and-re-recorded version of the clones would remove it.

### Scenario test bench (SIMULATED everyday conditions)

Source: `experiments/robustness/scenarios/results.json`; per-trial scores in the same folder;
scenario code in `research/preprocessing/scenarios.py`; runner `scripts/scenario_eval.py`.
All conditions are **simulations** (ffmpeg codecs, synthetic pink/white noise, babble made from
`dev_calibration` speakers, synthetic room responses; pink noise high-passed at 50 Hz), not real recordings. Trials: 200 bona
fide + 200 spoof from ASVspoof 5 `dev_report` (seed 1234, 215 speakers), plus the 20 pilot1
clips. Calibration frozen as above (aasist5 routed wideband / narrowband as in the app;
w2v2_aasist wideband only). The `clean` row is a smaller sample than the `dev_report` table
above, so its numbers differ slightly.

"Fakes caught" = spoofs called likely synthetic; "real flagged" = bona fide called likely
synthetic (false alarm).

| Scenario | Covers | aasist5 minDCF [95 % CI] | aasist5 fakes caught % | aasist5 real flagged % | w2v2_aasist minDCF [95 % CI] | w2v2 fakes caught % | w2v2 real flagged % |
|---|---|---|---|---|---|---|---|
| `clean` | A1 | 0.232 [0.154, 0.289] | 82.5 | 3.5 | 0.153 [0.080, 0.210] | 95.0 | 8.5 |
| `gsm_fr` | C2 | 0.549 [0.445, 0.649] | 51.0 | 5.0 | 0.227 [0.139, 0.290] | 99.0 | 55.0 |
| `gsm_fr_loss5` | C2 | 0.768 [0.642, 0.855] | 11.0 | 1.0 | 0.276 [0.184, 0.335] | 99.0 | 54.0 |
| `opus_nb12` | C4 | 0.486 [0.388, 0.578] | 40.5 | 2.5 | 0.196 [0.114, 0.244] | 98.5 | 30.5 |
| `opus_wb24` | C4 | 0.259 [0.184, 0.316] | 80.5 | 4.0 | 0.126 [0.059, 0.181] | 96.5 | 14.0 |
| `opus_wb24_x3` | C5 | 0.342 [0.246, 0.416] | 47.5 | 0.5 | 0.125 [0.062, 0.167] | 98.5 | 19.5 |
| `msbc` | C8, D4 | 0.241 [0.168, 0.312] | 82.5 | 4.0 | 0.165 [0.088, 0.223] | 94.5 | 9.0 |
| `aac64` | C9 | 0.237 [0.160, 0.291] | 82.5 | 3.5 | 0.137 [0.069, 0.187] | 96.0 | 9.5 |
| `mp3_64` | C9 | 0.216 [0.146, 0.287] | 85.0 | 4.0 | 0.156 [0.080, 0.223] | 95.5 | 10.5 |
| `babble_snr10` | A2 | 0.641 [0.523, 0.710] | 21.5 | 1.5 | 0.488 [0.382, 0.579] | 67.5 | 11.0 |
| `babble_snr5` | A2 | 0.798 [0.683, 0.852] | 15.5 | 0.5 | 0.756 [0.639, 0.808] | 71.0 | 37.5 |
| `pink_snr10` | A2, A3 | 0.944 [0.851, 0.988] | 100.0 | 99.0 | 0.507 [0.386, 0.591] | 47.0 | 4.0 |
| `white_snr20` | A2 | 0.688 [0.575, 0.779] | 97.0 | 92.0 | 0.298 [0.210, 0.361] | 81.0 | 6.0 |
| `reverb_rt03` | A5 | 0.279 [0.192, 0.358] | 78.0 | 4.5 | 0.205 [0.122, 0.270] | 93.0 | 9.0 |
| `reverb_rt08` | A5 | 0.385 [0.286, 0.464] | 72.5 | 7.5 | 0.271 [0.193, 0.343] | 81.0 | 5.5 |
| `clipped` | A7 | 0.586 [0.447, 0.673] | 57.0 | 9.5 | 0.292 [0.197, 0.383] | 98.0 | 62.5 |
| `quiet` | A7 | 0.549 [0.433, 0.617] | 75.0 | 19.0 | 0.747 [0.623, 0.801] | 30.5 | 4.5 |
| `short_2s` | S1 | 0.320 [0.236, 0.401] | 82.5 | 11.0 | 0.226 [0.137, 0.287] | 96.0 | 24.5 |
| `short_1s` | S1 | 0.545 [0.433, 0.632] | 78.0 | 34.5 | 0.404 [0.297, 0.495] | 95.5 | 53.5 |
| `street_call` | U1, A2 + C2 | 0.799 [0.707, 0.889] | 32.0 | 7.5 | 0.764 [0.673, 0.840] | 97.5 | 81.5 |
| `car_bluetooth` | A3 + C8 | 0.940 [0.857, 1.000] | 100.0 | 99.0 | 0.522 [0.419, 0.603] | 60.5 | 7.0 |

Pilot1 (one speaker, 10 real / 10 Qwen3-TTS clones) under the same scenarios:

| Scenario | aasist5 pairs ordered % | aasist5 clones flagged | aasist5 real flagged | w2v2 pairs ordered % | w2v2 clones flagged |
|---|---|---|---|---|---|
| `clean` | 94 | 10/10 | 3/10 | 26 | 0/10 |
| `gsm_fr` | 87 | 10/10 | 9/10 | 12 | 0/10 |
| `gsm_fr_loss5` | 76 | 10/10 | 8/10 | 23 | 0/10 |
| `opus_nb12` | 94 | 10/10 | 6/10 | 17 | 0/10 |
| `opus_wb24` | 92 | 10/10 | 3/10 | 24 | 0/10 |
| `opus_wb24_x3` | 86 | 6/10 | 2/10 | 15 | 0/10 |
| `msbc` | 94 | 10/10 | 3/10 | 26 | 0/10 |
| `aac64` | 94 | 10/10 | 2/10 | 25 | 0/10 |
| `mp3_64` | 95 | 10/10 | 3/10 | 26 | 0/10 |
| `babble_snr10` | 53 | 2/10 | 3/10 | 22 | 0/10 |
| `babble_snr5` | 57 | 2/10 | 2/10 | 44 | 0/10 |
| `pink_snr10` | 99 | 10/10 | 10/10 | 24 | 0/10 |
| `white_snr20` | 98 | 10/10 | 10/10 | 20 | 0/10 |
| `reverb_rt03` | 92 | 10/10 | 7/10 | 25 | 0/10 |
| `reverb_rt08` | 85 | 9/10 | 6/10 | 18 | 0/10 |
| `clipped` | 39 | 1/10 | 1/10 | 27 | 0/10 |
| `quiet` | 8 | 0/10 | 1/10 | 95 | 0/10 |
| `short_2s` | 96 | 10/10 | 4/10 | 22 | 0/10 |
| `short_1s` | 87 | 9/10 | 4/10 | 34 | 0/10 |
| `street_call` | 62 | 10/10 | 10/10 | 8 | 0/10 |
| `car_bluetooth` | 100 | 10/10 | 10/10 | 17 | 0/10 |

App-path check (`experiments/robustness/scenarios/app_parity/results.json`,
`scripts/scenario_app_parity.py`): the bench scores the first 4 s of each clip; the app takes the
median over 4 s windows (2 s hop). On 6 scenarios × the same 400 ASVspoof 5 trials, aasist5 gives
the same verdict in 89.8–99.5 % of clips, and the "fakes caught" / "real flagged" shares move by
at most 4.5 points (GSM fakes caught 51.0 % → 47.0 %, street call 32.0 % → 27.5 %). Pilot1
verdicts are identical in 5 of 6 scenarios (babble: 16 of 20). The bench conclusions hold for
the app path.

### CPU latency per 4 s window (batch 1, this container: 4 vCPU)

Source: `experiments/baseline/experiment_a/results.json` (`latency_cpu_batch1`), 100 runs.

| Detector | Threads | p50 ms | p95 ms | Real-time factor (p50) | Peak RSS MB |
|---|---|---|---|---|---|
| aasist5 | 4 | 328 | 388 | 0.081 | 799 |
| aasist5 | 1 | 832 | 974 | 0.206 | 827 |
| w2v2_aasist | 4 | 541 | 1,097 | 0.134 | 3,117 |
| w2v2_aasist | 1 | 1,575 | 1,866 | 0.390 | 3,117 |

## Published results (authors' numbers, not reproduced here)

| System | Test set | EER % | Source |
|---|---|---|---|
| XLS-R + AASIST | ASVspoof 2021 LA eval | 0.82 | Tak et al., Odyssey 2022 |
| XLS-R + AASIST | ASVspoof 2021 DF eval | 2.85 | Tak et al., Odyssey 2022 |

More published context, including Müller et al. 2022 on In-the-Wild, is in
`docs/VOICE_CLONING_RESEARCH.md` §2 and its source list.
