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

- EER: the ROC operating point where FAR = FRR, computed on raw scores without calibration.
- ROC-AUC.
- min t-DCF: ASVspoof 2019 for 2019 LA. ASVspoof 5 uses the min DCF / a-DCF defined in its evaluation plan. Implemented on Day 6.
- Calibration: ECE and Brier score after temperature scaling fitted on dev.
- Latency: wall-clock per window, reported as p50 and p95 over at least 100 timed runs after warm-up, with hardware, thread count and batch size stated.

## 3. Day 4 baseline protocol (approved conditions)

### 3.1 AASIST on ASVspoof 2019 LA eval (in-domain reproduction)

- **Model:** the official `clovaai/aasist` code, pinned to a commit, using its released pretrained AASIST weights (trained on 2019 LA train).
- **Data:** ASVspoof 2019 LA eval: 71,237 trials per the official protocol (count to be verified against the downloaded protocol).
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
