# Research Proposal (working draft)

**Working title:** Adaptive Real-Time Voice Authenticity and Impersonation Detection Framework Using Multi-Branch Feature Fusion and Temporal Evidence Aggregation.

**Status:** hypotheses only. No results yet. Novelty is not assumed: each contribution is tested against simpler baselines, and the claim is dropped if it does not hold.

## 1. Problem

Voice cloning and text-to-speech can now imitate a specific person well enough to fool listeners and speaker-verification systems. A deployable detector must work on streaming audio, with unseen generators, over degraded channels (codecs, telephony) and across languages. It must also say when the evidence is insufficient instead of guessing.

## 2. Research questions and hypotheses

| # | Question | Hypothesis | Compared against |
|---|---|---|---|
| A | Does learned, input-dependent fusion of four evidence branches (spoof, speaker identity, integrity, quality) help? | A gating network `w = softmax(g(h))` over projected branch embeddings beats fixed-weight fusion, especially under degradation | Best single branch; fixed-weight fusion; concatenation + MLP |
| B | How should per-window evidence be aggregated in a stream? | A small GRU or TCN over window scores reaches a decision earlier at equal error, and is more stable, than averaging | Single window; moving average; EMA |
| C | Can identity evidence be combined with spoof evidence without being fooled by good clones? | Joint modelling separates "matches the enrolled speaker **and** looks genuine" from "matches **but** synthetic", which identity alone cannot | ECAPA cosine alone; spoof CM alone; SASV score fusion |
| D | Can quality-aware calibration support a reliable *inconclusive* outcome? | Quality-conditioned thresholds and selective classification lower risk at a given coverage on degraded audio | Global threshold; temperature scaling alone |

## 3. Data (see `dataset_protocol.md`)

- **Primary:** ASVspoof 5. Its train/dev/eval splits are speaker- and attack-disjoint (verified), and its eval set adds 11 codec and channel conditions.
- **Reproduction anchor:** ASVspoof 2019 LA, needed for the pretrained AASIST.
- **Multilingual genuine speech:** IndicVoices. Genuine Hindi only.
- **Known gap:** no verified source of **Hindi synthetic speech**. Multilingual spoof evaluation needs a separately sourced or generated set, with its own licence and ethics review.

## 4. Evaluation (see `experiment_protocol.md`)

- **Metrics:** EER, min t-DCF / a-DCF, ROC-AUC, ECE, false acceptance and rejection rates, detection latency (p50 and p95), and coverage–risk curves for abstention.
- **Protocol:** thresholds and calibration on dev only. Eval/test used once per frozen configuration. Simulated degradations are labelled as simulations.

## 5. Risks

- **Shortcut learning:** silence or duration differences between bona fide and spoofed audio. Early Day 3 statistics show a silence-ratio difference worth controlling for.
- **Compute:** the current development machine is CPU-only, so full-scale training needs a GPU host.
- **Generalisation:** published detectors often degrade sharply across datasets. This motivates the cross-dataset reporting rule.

## 6. Ethics

- Consent-based enrollment only.
- No speaker is automatically labelled fraudulent.
- Dataset licences and the ASVspoof ethics terms are respected.
- Weaknesses found in verification systems are reported responsibly.
