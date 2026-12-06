# Experiment Protocol

These rules apply to every TrustVoice experiment. A result that breaks them is not reported.

## 1. General rules

1. **No fabricated or estimated results.** Every number in a report comes from a run whose config, code commit, data manifest and seed are recorded in `experiments/<area>/<run_id>/`.
2. **Data roles:**
   - train: fitting only.
   - dev: model selection, threshold tuning and calibration.
   - eval/test: final numbers only, touched once per frozen configuration.
3. **Leakage guards:**
   - Speaker- and generator-disjointness are checked programmatically (`research.datasets.schema.overlap_between_splits`) before training.
   - Any ASVspoof 5 eval subset groups utterances by `codec_seed`.
4. **Seeds:** Python, NumPy and PyTorch seeds are fixed and logged. Seeded subsets store their sample-id lists.
5. **Published comparisons:** a reproduced number is shown next to the published one, with the protocol used and an explanation of any gap.
6. **Simulations are labelled.** Codec and channel degradation produced by our code (e.g. G.711 μ-law) is reported as *simulated*, never as real call audio.
7. **Cross-dataset results are labelled** as such and kept separate from in-domain results.

## 2. Metrics

Implemented in `research/evaluation/` and computed by `scripts/evaluate_scores.py` for every run.

| Metric | Where | Implementation |
|---|---|---|
| EER (+ threshold), per attack | all CM runs | `metrics.compute_eer`; identical to the official AASIST and ASVspoof 5 functions (tested) |
| min t-DCF | ASVspoof 2019 LA | official AASIST `evaluation.calculate_tDCF_EER` with the LA ASV scores |
| **minDCF** (primary), actDCF, Cllr | ASVspoof 5 Track 1 | official ASVspoof 5 evaluation package, cost model Pspoof 0.05, Cmiss 1, Cfa 10 (`asvspoof5_metrics.track1`) |
| **min a-DCF** | ASVspoof 5 Track 2 (SASV) | official package, default cost model (`asvspoof5_metrics.min_a_dcf`) |
| min Cllr | all CM runs | PAV, our implementation (`calibration.min_cllr`); `Cllr - min Cllr` = calibration loss |
| SV-EER, SPF-EER, spoof acceptance | speaker verification | `scripts/speaker_similarity.py` |
| Latency | models | p50 / p95 per window over >= 100 timed runs after warm-up; hardware, threads, batch stated |

- EER, minDCF and min Cllr do not depend on calibration. **actDCF and Cllr treat scores as natural-log LLRs**, so on raw detector outputs they are reported as "raw scores" and mostly measure miscalibration.
- Calibration: `calibration.LogisticCalibrator` (prior-weighted logistic regression, scores -> LLR), fitted on `dev_calibration` only (§5). Replaces the earlier plan of temperature scaling + ECE/Brier, which suits multi-class probabilities rather than detection LLRs.

## 3. Day 4 baseline protocol (approved conditions)

### 3.1 AASIST on ASVspoof 2019 LA eval (in-domain reproduction)

- **Model:** the official `clovaai/aasist` code, pinned to a commit, using its released pretrained AASIST weights (trained on 2019 LA train).
- **Data:** ASVspoof 2019 LA eval: 71,237 trials per the official protocol (verified: 7,355 bona fide, 63,882 spoof).
- **Preprocessing:** follow the official evaluation loader exactly. Any deviation is listed.
- **Run safety:**
  - Time a small batch first and estimate the full runtime before launching.
  - The run is **resumable**: scores are appended per utterance to a file, and a restart skips ids already scored.
- **Report:** reproduced EER next to the published **0.83%**, plus min t-DCF if the ASV scores are available, with any gap explained (e.g. weights version, preprocessing, numeric differences on CPU).

### 3.2 AASIST on ASVspoof 5 dev (cross-dataset)

- Same frozen model, no fine-tuning, reported **separately** as a cross-dataset result.

### 3.3 CPU inference time per window

- Measured on the dev container: 4 vCPU, `torch.get_num_threads()` logged.
- Window lengths: the model's native input (about 4 s, 64,600 samples for AASIST) plus the streaming candidates (1 s and 2 s).
- Batch 1, warm-up excluded, p50 and p95 reported.

### 3.4 Clean vs 8 kHz μ-law round trip (simulation)

- **Same seeded subset** for both conditions, containing **both classes** (bona fide and spoof), with sample ids stored.
- **Degradation:** `research.preprocessing.degradation.mulaw_roundtrip`. It resamples to 8 kHz, applies G.711 μ-law encode/decode (byte-identical to ffmpeg `pcm_mulaw`), and resamples back to 16 kHz.
- **Report:** EER clean vs EER μ-law, plus the per-utterance score shift. Labelled "simulated telephony channel, not real call audio".

## 4. Planned comparisons (later weeks)

- Temporal aggregation: single window vs moving average vs EMA vs GRU vs TCN, with detection latency and prediction stability.
- Fusion: single branches vs fixed-weight fusion vs adaptive gated fusion, with ablations per branch.
- Robustness: unseen generators (ASVspoof 5 eval A17–A32), codec conditions C01–C11 and multilingual conditions.
- Calibration and abstention: coverage vs risk curves, and the rate of the *inconclusive* outcome.

## 5. Data splits and subsets

All splits are seeded and regenerated by `scripts/make_splits.py` (`--check` verifies the committed files byte for byte; tested).

| Split | Unit | Use |
|---|---|---|
| ASVspoof 5 train (A01–A08, 400 speakers) | official | fitting only |
| **`dev_calibration`** (392 speakers, 15,803 bona fide / 53,280 spoof) | speaker | calibration, thresholds, fusion weights, early stopping |
| **`dev_report`** (393 speakers, 15,531 / 56,336) | speaker | dev numbers we report |
| ASVspoof 5 eval (A17–A32, codecs C01–C11) | official | final numbers, once per frozen system; any subset grouped by `codec_seed` |
| ASVspoof 2019 LA eval | official | in-domain reproduction of 2019-trained baselines only |

- File: `datasets/splits/asvspoof5_dev_speaker_split_seed1234.json` (seed 1234, 50/50 by `speaker_id`, which for spoofs is the target identity).
- **Caveat:** both dev halves contain all dev attacks (A09–A16), so `dev_report` is speaker-unseen, *not* attack-unseen. Claims about unseen attacks need eval.
- The 10% stratified subsets used on CPU (`experiments/baseline/aasist_pretrained/*_subset10_seed1234.txt`) are stratified by label x attack, seed 1234 (`splits.stratified_subset`).
- Before this split existed (Days 4–5) thresholds were read off the same data they were reported on. Those numbers are labelled as such; from Day 6 on, operating points are chosen on `dev_calibration` and reported on `dev_report`.

## 6. Experiment configs

- Every reported run has a YAML config in `research/configs/`, copied into its output directory as `config.yaml`.
- `python scripts/run_experiment.py <config>` reproduces it (score in shards -> merge -> evaluate); scoring resumes, so a finished run only re-evaluates. `--all --dry-run` lists every command.
- Result files store repository-relative paths only.
- Exception: the calibration and fusion probe is not a scoring run. `scripts/run_probe.sh` reproduces `experiments/fusion/asvspoof5_dev_probe/results.json` from committed score files. The exact `calibrate_fuse.py` command is stored in the result, with absolute data paths shortened to `<abs>/`.

## 7. Calibration, fusion and thresholds

- Everything is fitted on `dev_calibration` speakers and reported on `dev_report` speakers only. Every reported threshold is the one fitted on the calibration half, never one tuned on the report half.
- Track 1: prior-weighted logistic calibration (prior 0.5) to LLR; F1 fusion is the same objective over several scores. Reported: official minDCF, EER, Cllr, actDCF, plus min Cllr.
- Track 2 (SASV): split by enrollment speaker. The CM calibration comes from Track 1 `dev_calibration` and the ASV calibration from SASV calibration-half target vs non-target trials. Reported: official min a-DCF and the actual a-DCF at operating points fitted on the calibration half (official default cost model).
- Prototype verdict band: "likely genuine" above the LLR exceeded by 5 % of calibration spoofs, "likely synthetic" below the LLR undercut by 5 % of calibration bona fide. The shares of each outcome are reported on `dev_report`.
- Uncertainty: speaker-level bootstrap (`research/evaluation/bootstrap.py`), 1,000 resamples of report-half speakers with calibration and thresholds fixed. Comparisons between systems are reported as paired differences with 95 % percentile intervals; a difference whose interval includes 0 is reported as not significant.

## 8. Held-out test protocol (Week 3 objective 6)

**Purpose.** Measure, on data never used for any choice, how often the deployed decision rule accepts a fake, rejects or flags a real voice, abstains, and how well its LLRs are calibrated.

**Frozen system.** Before a held-out set is scored, the system is frozen and its fingerprint recorded (`FileAnalyzer.fingerprint()`):
- detector weights (sha256);
- calibration and routing files (sha256);
- routing threshold;
- code commit, and whether the working tree was clean.

Each held-out set is scored **once per frozen system**, and the result is reported whatever it is. Changing anything (weights, calibration, thresholds, routing, windowing) makes a new system, which needs a new run. Results on a set are never used to tune the system that is reported on it.

**Test sets.** Status as of 2026-12-06 (evening).

| Id | Set | Role | Status |
|---|---|---|---|
| T1 | ASVspoof 5 dev, `dev_report` speakers | development test. Every number so far comes from here, and it informed design choices, so it is **not pristine** | in use |
| T2 | ASVspoof 5 eval (680,774 trials, attacks A17–A32, codecs C01–C11) | **primary pristine test**. Any subset is grouped by `codec_seed`, so coded copies stay together | not downloaded (needs ≥ 200 GB) |
| T3 | ASVspoof 2019 LA eval | cross-corpus | scored: EER, and verdict shares with frozen thresholds (`veto_crosscorpus.py`); full verdict report to add |
| T4 | In-the-Wild | real-world generalisation, evaluation only | seeded 10 % subset scored, including through the app path (`itw_app_path.py`) and a speaker-disjoint recalibration test; licence conflict still to resolve before any redistribution |
| T5 | Hindi: IndicSynth (spoof) + Kathbath (bona fide) | language shift | spoof pilot done (400 clips); Kathbath access pending |
| T6 | Simulated channels on `dev_report` (μ-law, GSM, Opus NB/WB, G.722) | channel robustness (simulation) | done (`codec_eval.py`) |
| T7 | Real phone recordings, consented | real channel | protocol and scorer ready (`docs/realworld_collection.md`, `score_realworld.py`); no recordings yet |

**Metrics** (`research/evaluation/verdict_metrics.py`, `verdict_report`):
- **False acceptance:** spoof → "likely genuine".
- **Detected:** spoof → "likely synthetic".
- **False alarm:** bona fide → "likely synthetic".
- **Not accepted:** bona fide → anything but "likely genuine". This is the false rejection rate in an authentication use.
- **Inconclusive:** share per class, and coverage (the decisive share overall).
- **Calibration:** Cllr and min Cllr in bits, official actDCF and minDCF, EER, and the class-balanced ECE of the posterior at prior 0.5.
- **Intervals:** 95 % cluster-bootstrap intervals over the unit trials are correlated within. That is speakers for ASVspoof, target speakers for IndicSynth, and celebrities for In-the-Wild.
- **Breakdowns:** per attack or generator, per channel, and per language where available.

**Minimum reporting.** For every set:
- the fingerprint;
- trial and cluster counts per class;
- all rates above with intervals;
- the calibration block, when both classes are present.

A set with only one class (e.g. IndicSynth before Kathbath) reports the rates that class allows and states which are missing.
