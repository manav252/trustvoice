# Fusion Architecture Specification (v0.1, end of Week 1)

> **Update after the Day 7 probe** (`experiments/fusion/asvspoof5_dev_probe/results.json`, details in
> `docs/weekly_progress.md`):
> - S branch: the organisers' AASIST-ASVspoof5 is the starting point. Calibrated, it gives minDCF 0.306
>   on `dev_report`.
> - F1 with the 2019-trained detectors does not help (minDCF 0.313 / 0.374), so F2/F3 need a second
>   ASVspoof 5-trained branch.
> - C1 a-DCF 0.290 vs ASV-only 0.353 (C0 0.310), but neither difference is significant
>   (speaker bootstrap, 57 speakers): hypothesis C is still open.
> - The default a-DCF costs accept 18–19 % of spoofs, so the product cost setting is an open decision (§8).

Status: **specification, not results.** Every design choice below is tied to a measurement we
already have (cited by file) or marked as a hypothesis to test. Nothing here is implemented yet
except the branches' pretrained baselines, the metrics, the calibration code and the splits.

## 1. What Week 1 showed (the constraints this design must answer)

| Finding | Evidence | Design consequence |
|---|---|---|
| A detector trained on one dataset collapses on newer attacks: AASIST 0.83 % EER on 2019 LA, 38.4 % on ASVspoof 5 dev; RawNet2 4.6 % -> 34.5 % | `experiments/baseline/{aasist,rawnet2}_pretrained/*/results.json` | The spoof branch must be (re)trained on ASVspoof 5 train with augmentation; 2019-trained weights are not a product baseline. |
| Speaker verification works on real speakers (SV-EER 2.2 %) but accepts 53.8 % of spoofs as the claimed speaker | `experiments/baseline/ecapa_pretrained/asvspoof5_dev_sasv_subset/results.json` | Identity evidence can never count as evidence of a human voice (already a rule in `architecture.md` §5); it must be combined with spoof evidence. |
| Detectors and the speaker model fail on *different* attacks (A12: AASIST 11.7 % EER, ECAPA accepts 97.7 %; A11: AASIST 54.5 %, ECAPA accepts 4.3 %) | same files, per attack | Fusion has complementary errors to exploit (hypotheses A, C). |
| Simulated 8 kHz mu-law barely moves AASIST's EER (0.95 -> 1.08 %) but shifts all scores by about -0.84 | `.../asvspoof2019_la_eval_mulaw_subset10/results.json` | Ranking survives the channel, calibration does not: calibration must be conditioned on channel quality (hypothesis D). |
| Raw scores are badly calibrated (e.g. RawNet2 on ASVspoof 5: Cllr 5.57 bits vs min Cllr 0.88) | Day 6 table in `weekly_progress.md` | Every branch output is mapped to an LLR on `dev_calibration` before fusion. |
| CPU cost per 4.04 s window, 4 threads: AASIST 248 ms p50, RawNet2 66 ms; ECAPA ~2.4 s per 15 s clip | `cpu_latency.json`, Day 5 notes | A 2 s hop leaves room for one spoof model + ECAPA on a 4-core CPU; heavy self-supervised front-ends (hundreds of M parameters) are out of budget for v1 CPU serving. |

## 2. Overview

```
16 kHz mono stream
  -> StreamingWindower (4.04 s window, 2 s hop; identical to offline)            [built]
  -> per window, in parallel:
       S  spoof branch      AASIST (ASVspoof 5-trained, augmented)  -> s_logit, h_s (160-d)
       I  identity branch   ECAPA-TDNN vs enrolled speaker model     -> cos_spk (only if a claim exists)
       Q  quality branch    research/preprocessing/quality.py        -> q (SNR est., bandwidth,
                                                                        clipping, silence ratio,
                                                                        level; later: codec id)
  -> per-branch calibration to LLRs (fitted on dev_calibration)       llr_s, llr_spk
  -> window fusion (candidates in §4)                                 llr_bona(t), llr_tar(t)
  -> temporal evidence aggregation over windows (§5)                  L_bona(T), L_tar(T)
  -> decision with abstention (§6)                                    outcome + reasons
```

Two outputs are kept separate on purpose: **is it a real human voice** (`llr_bona`) and **is it
the claimed person** (`llr_tar`). They are combined only at the decision step, so a perfect
clone cannot raise the "human" evidence by matching the target.

## 3. Branches

**S — spoof (countermeasure).**
- v1: AASIST architecture (297,866 parameters, CPU real-time), initialised from the ASVspoof 5
  organisers' checkpoint (`AASIST-ASVspoof5`), fine-tuned on ASVspoof 5 train with TrustVoice
  augmentation: simulated telephony (8 kHz mu-law, our ffmpeg-identical codec), resampling
  chains, additive noise, gain. Augmentations are our own and documented as such
  (ASVspoof 5 train/dev contain no codecs).
- Output: the bona fide logit and the 160-d last hidden layer (`model(x)` already returns both).
- Comparison branch (not served on CPU): RawNet2, to test whether two CMs fuse usefully.
- Shortcut controls: silence ratio and duration differ between classes (Day 3), so training
  uses fixed-length crops and is also evaluated on silence-trimmed copies of `dev_report`.

**I — identity.** Pretrained ECAPA-TDNN, frozen (no VoxCeleb fine-tuning planned). Speaker
model = mean of length-normalised enrollment embeddings (as in the Day 5 test). Per window:
cosine to the speaker model; per call: cosine of the accumulated audio. Masked when there is
no claimed identity.

**Q — quality.** Deterministic features from `quality.py` (no learning), standardised on
`dev_calibration`. Later: a small codec/channel classifier trained on our simulated channels.

**Integrity** (splices, edits; in the proposal's four branches) is **deferred** to after v1:
we have no labelled data for it yet. The fusion interface takes N branches, so adding it later
does not change the design.

## 4. Window fusion: candidates compared (hypotheses A and C)

All fitted on `dev_calibration` (speaker-disjoint from `dev_report`), branches frozen.

| ID | Method | Parameters | Role |
|---|---|---|---|
| F0 | best single branch, calibrated | 2 | baseline |
| F1 | logistic regression on calibrated branch LLRs (fixed weights) | ~4 | fixed-weight baseline |
| F2 | **quality-gated fusion**: weights `w = softmax(g(q))`, `llr = sum_k w_k * llr_k + b(q)` with a small MLP `g` | ~10^2–10^3 | hypothesis A |
| F3 | concat MLP on `[h_s, llr_s, q]` | ~10^4 | capacity control for F2 |
| C0 | SASV product rule `P(bona) * P(target)` from calibrated LLRs | 0 | SASV 2022 baseline style |
| C1 | joint decision on (`llr_bona`, `llr_tar`) with separate thresholds | 2 | hypothesis C |

Primary metrics: minDCF on `dev_report` for the human-vs-spoof output; min a-DCF on Track 2
trials for the joint output; actDCF and Cllr after calibration. F2 is kept only if it beats
F1 *and* F3 on `dev_report` and on simulated-degraded `dev_report`.

## 5. Temporal evidence aggregation (hypothesis B)

Calibrated window LLRs are summed with a forgetting factor:
`L(T) = lambda * L(T-1) + llr(T)`, a sequential-probability-ratio style accumulator. A decision
fires when `|L(T)|` crosses a threshold chosen on `dev_calibration` for a target error rate;
until then the output is *inconclusive*. Compared against: single window, moving average, EMA
of probabilities, and a small GRU/TCN over window LLRs. Reported: error at decision, **time to
decision** (p50/p95 seconds of audio), and flip rate (stability). Windows overlap (2 s hop), so
consecutive LLRs are correlated and lambda < 1 is needed to avoid over-confidence; this is
measured, not assumed.

**Results (2026-12-06, constructed streams, `scripts/temporal_streams.py` + `scripts/temporal_eval.py`, `experiments/temporal/asvspoof5_dev_streams/`).** 800 constructed 20 s streams of ASVspoof 5 dev clips (per split: 160 bona fide, 160 spoof balanced over A09–A16, 80 *switch* streams with 10 s of the speaker's real speech, then 10 s of an attack against them). Nine 4.04 s windows every 2 s, scored with aasist5 and mapped to LLRs with the app's calibration. Each method's three-way band (5 % calibration error rates, all windows pooled) and parameter were chosen on `dev_calibration` streams using pure streams only (share of correct decisive verdicts). Switch streams played no part in the choice. Reported on the 400 `dev_report` streams (95 % speaker-level intervals in `results.json`):

| Method | Real: synthetic at 20 s | Real: ever called synthetic | Spoof: detected at 20 s | Spoof: genuine at 20 s | Flips per real stream | Switch detected by 20 s |
|---|---|---|---|---|---|---|
| single window | 1.9 % | 20.6 % | 78.1 % | 6.9 % | 1.36 | 82.5 % [74.1, 90.1] |
| **cumulative median (the app)** | 3.1 % | 7.5 % | 83.1 % | 6.9 % | 0.46 | **18.8 % [10.8, 28.0]** |
| cumulative mean | 2.5 % | 8.1 % | 84.4 % | 6.9 % | 0.38 | 38.8 % [28.4, 50.0] |
| moving average, last 5 windows | 3.8 % | 8.8 % | 85.0 % | 8.1 % | 0.46 | **72.5 % [62.9, 82.1]** |
| EMA, a = 0.2 | 3.1 % | 6.3 % | 85.0 % | 7.5 % | 0.28 | 51.3 % [40.0, 62.8] |
| leaky sum, lambda = 0.9 | 3.1 % | 8.1 % | 85.0 % | 10.0 % | 0.51 | 58.8 % [47.2, 69.0] |

- Smoothing matters for false alarms over time: judging each window alone, 20.6 % of real streams are called "synthetic" at some point, against 6–9 % for every aggregate.
- On pure streams the aggregates are indistinguishable (final detection 83–85 %, real speech flagged 2.5–3.8 %, overlapping intervals).
- **They differ when a cloned voice takes over mid-call.** The app's cumulative median remembers the genuine first half and detects 18.8 % of switches. A moving average over the last 5 windows (about 12 s of audio) detects 72.5 %, with intervals that do not overlap, at the same pure-stream accuracy. Median latency after the switch is 8 s for both. k = 5 is the largest value in the grid, so a longer window was not tested.
- The forgetting-factor accumulator proposed above (leaky sum) is not better than a plain moving average here, and it makes more spoofs end "likely genuine" (10.0 %). The GRU/TCN candidates were not tried.
- Caveats: constructed streams (clip joins are audible discontinuities that real calls lack), one detector, ASVspoof 5 attacks only, and one switch time (10 s).
- **Adopted for live analysis (2026-12-06):** mean of the last 5 window scores, with the app's clip-calibrated band, not the band fitted per method above. Rechecked with that band on the same `dev_report` streams: switch detected 67.5 % (recent mean) vs 10.0 % (running median); real streams ever called synthetic 5.0 % vs 5.0 %; spoofs called genuine at 20 s 5.0 % vs 5.6 %.

## 6. Decision and abstention (hypothesis D)

| Outcome | Rule (thresholds from `dev_calibration`) |
|---|---|
| likely synthetic | `L_bona <= -tau_s` |
| likely human | `L_bona >= tau_h` (identity plays no part here) |
| speaker mismatch | claim present, `L_bona >= tau_h`, `L_tar <= -tau_t` |
| likely human, claimed speaker | claim present, `L_bona >= tau_h`, `L_tar >= tau_t` |
| inconclusive | otherwise, or audio fails validation, or quality outside the calibrated range |

Quality-conditioned calibration: `llr = a(q) * score + b(q)`, fitted on `dev_calibration` plus
its simulated-degraded copies (the official dev has no degraded audio, `dataset_protocol.md`
§3). Reported as coverage vs risk curves.

## 7. Training and compute plan

1. **Spoof branch** fine-tuning: GPU (Kaggle or Colab notebook from the repo, resumable
   checkpoints). ASVspoof 5 train is large, so the notebook downloads it there, not here.
2. **Calibration and fusion** (F1–F3, C0–C1, temporal models): small, trained on frozen branch
   outputs, so CPU is enough. Branch outputs for `dev_calibration` / `dev_report` are computed
   once and cached as score files (as for the baselines).
3. **Evaluation**: `dev_report` for development; ASVspoof 5 eval (A17–A32, codecs) once per
   frozen system, any subset grouped by `codec_seed`.

## 8. Open risks

- ASVspoof 5 is English-only as far as we know; Hindi spoof data is still missing.
- Our telephony augmentation is simulated; real call audio (Twilio, Week 5–6) may differ.
- The 10 % CPU subsets give per-attack rates on ~125–1,400 trials; final claims need full sets.
