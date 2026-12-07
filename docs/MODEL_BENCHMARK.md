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
