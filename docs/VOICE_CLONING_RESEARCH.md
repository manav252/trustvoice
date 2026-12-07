# Voice Cloning Detection: Technical Research Assessment

**Status:** Phase 1 assessment, 2026-12-07. No new experiments have been run for this document.

**How to read the numbers:**
- **Ours:** measured in this repository. Each carries the path of its result file.
- **Published:** taken from a paper or an official README. Each carries its source.
- The two are never mixed in one table.

## 1. Where the project stands

The brief's phases were checked against the repository before planning anything new. Much of the work exists, so the plan below extends it rather than restarting.

| Brief phase | State in the repo | Where |
|---|---|---|
| 1. Literature and architecture | Hypotheses and layered architecture written | `research_proposal.md`, `architecture.md` |
| 2. Datasets and licences | Licences verified from official records; ASVspoof 5 dev, ASVspoof 2019 LA, In-the-Wild (10 % subset) and an IndicSynth Hindi sample on disk | `dataset_protocol.md` |
| 3. Preprocessing and signal analysis | Built and tested: decode, mono, 16 kHz resample, validation, windowing, quality measures, log-mel/LFCC/MFCC, simulated codecs. Audit of all 140,950 dev files | `research/preprocessing/`, `datasets/metadata/` |
| 4. Baseline benchmarking | AASIST (2019), AASIST (ASVspoof 5), RawNet2, ECAPA scored on seeded subsets with official metrics | `experiments/baseline/` |
| 5. Feature-level experiments | **Not started.** No F0, jitter, shimmer, HNR, CQCC or phase features yet | — |
| 6. Model comparison and fusion | Logistic calibration and score fusion, speaker-level bootstrap, three-way verdict band | `experiments/fusion/` |
| 7. Unseen-model generalisation | Cross-corpus (2019 LA, In-the-Wild, Hindi) scored; ASVspoof 5 eval (A17–A32) not downloaded | `experiments/fusion/`, `experiments/realworld/`, `experiments/hindi/` |
| 8. Real-time inference | Streaming windows, recent-mean aggregation, WebSocket API, test page | `research/inference/streaming.py`, `backend/` |

**Already satisfied constraints from the brief:**
- **Speaker-disjoint splits.** ASVspoof 5 train, dev and eval share no speakers or attacks (checked). Dev is split by speaker into `dev_calibration` and `dev_report`.
- **No training accuracy as evidence.** Thresholds are fitted on one half and reported on the other.
- **INCONCLUSIVE kept.** It is a first-class verdict.
- **Speaker verification kept separate.** It is never treated as evidence of authenticity (`architecture.md` §5).

## 2. What our own results already show

All from the files named. These shape the recommendation.

| Finding | Number (ours) | Source |
|---|---|---|
| AASIST reproduces its paper in-domain | 2019 LA eval EER 0.8295 % (paper 0.83 %) | `experiments/baseline/aasist_pretrained/` |
| A detector trained on one corpus collapses on another | 2019-trained AASIST on ASVspoof 5 dev: 38.4 % EER; ASVspoof 5-trained AASIST on 2019 LA eval: 33.7 % | `weekly_progress.md` Day 4, Day 7 |
| Real-world audio is far harder | ASVspoof 5 AASIST on In-the-Wild: 26.8 % EER; through the app, 53.7 % [37.7, 68.1] of real voices called "likely synthetic" | `experiments/realworld/in_the_wild_app_path/` |
| One attack defeats the deployed detector | A12: 73.6 % EER (ranked more genuine than real speech), on clean and μ-law audio alike | `experiments/fusion/asvspoof5_dev_a12/` |
| Speaker match is not authenticity | At the speaker-verification EER threshold, ECAPA accepts 53.8 % of spoofs as the claimed speaker (A09 97.8 %, A12 97.7 %) | `experiments/baseline/ecapa_pretrained/` |
| Language shift | IndicSynth Hindi fakes: 15.3 % [8.5, 22.6] detected, 84.5 % inconclusive | `experiments/hindi/indicsynth_pilot/` |
| Recalibration helps false alarms, not separation | Refitting the band on ~10 In-the-Wild clips cut real-called-synthetic from 58.6 % to ~5 %; EER unchanged | `experiments/realworld/in_the_wild_recalibration/` |
| Naive fine-tuning hurt | Kaggle run 1: clean EER 15.2 % → 19.7 %; not adopted | `experiments/finetuned/kaggle1/` |

**The core problem is generalisation to unseen generators and channels, not in-domain accuracy.** Speaker embeddings cannot solve it, because the clones that matter are exactly those that match the target (the brief's §1, confirmed by the ECAPA row).

## 3. Detection dimensions: assessment

What each family can contribute. None of these is treated as a definitive marker on its own (brief §8.7).

### A. Acoustic (F0, jitter, shimmer, HNR, glottal)

- **What cloning copies:** modern TTS and VC model F0 contours and speaker timbre explicitly. F0 *distributions* should overlap heavily for a good clone. Experiment 1 tests this rather than assuming it.
- **What may survive:** cycle-level perturbation (jitter, shimmer) and noise in the glottal source are not modelled explicitly by most vocoders. They are also very sensitive to recording conditions, codecs and noise.
- **Expectation:** weak alone, possibly useful as a complementary, interpretable branch. The risk is that they track the channel rather than the generator. Every result must be repeated under codecs.

### B. Spectral (MFCC, LFCC, CQCC, envelope, high band)

- LFCC and CQCC were the standard front-ends of the ASVspoof 2019 baselines. Linear and constant-Q scales keep the high-frequency detail where vocoder artefacts often sit. MFCC compresses exactly that region.
- **Published:** Müller et al. (Interspeech 2022) found that, all else equal, CQT and log spectrograms beat mel spectrograms by 37 % EER on average ([arXiv 2203.16263](https://arxiv.org/abs/2203.16263)).
- **Caveat from our audit:** telephone bandwidth removes everything above 3.4 kHz, so high-band cues vanish on calls. Our phone-band routing already exists for this reason.

### C. Temporal and phase

- Most systems use magnitude spectra and discard phase. Vocoders reconstruct phase approximately, so phase and group-delay features are a plausible cue. Phase is also easily disturbed by codecs.
- Raw-waveform models (RawNet2, AASIST) learn temporal structure directly, which partly covers this family already.
- Prosodic and transition cues work at the utterance scale (seconds). They suit the streaming aggregation layer, not the 4 s window.

### D. Deep representations

| Model | Input | Strength | Weakness for this task |
|---|---|---|---|
| RawNet2 | raw waveform, sinc filters | small, fast | ours: 34.3 % EER on ASVspoof 5 dev report half; adds nothing in fusion (bootstrap CI includes 0) |
| AASIST | raw waveform, graph attention over spectro-temporal nodes | strong in-domain; deployed now | ours: collapses across corpora; misses A12 |
| Wav2Vec2 / XLS-R | raw waveform, self-supervised on large unlabelled speech | representations learned from far more speech than any spoof set; XLS-R is multilingual (relevant to Hindi) | ~300 M parameters; heavier latency on CPU |
| WavLM | as above, trained with denoising | robust to noise and overlap by design | English-centric pretraining; less anti-spoofing evidence than XLS-R |

**Published evidence for SSL front-ends:** Tak et al. (Odyssey 2022) replaced AASIST's sinc front-end with a fine-tuned wav2vec 2.0 XLS-R. Trained on 2019 LA, it reached 0.82 % EER on ASVspoof 2021 LA and 2.85 % on 2021 DF ([arXiv 2202.12233](https://arxiv.org/abs/2202.12233); [code](https://github.com/TakHemlata/SSL_Anti-spoofing)).

The DF number matters most. That evaluation contains compression codecs and vocoders absent from training, which is the generalisation problem we have.

## 4. Recommended baseline architecture

**Recommendation: an SSL front-end (wav2vec 2.0 XLS-R) with an AASIST back-end, adapted from a pretrained checkpoint, not trained from scratch.** Keep AASIST (ASVspoof 5) as the incumbent until the new model beats it on unseen data.

**Why:**
1. **Our evidence.** The current AASIST variants fail on every unseen corpus we tried (§2), and fusing in RawNet2 or the 2019 AASIST did not help. A different representation is needed, not more of the same.
2. **Published evidence.** XLS-R + AASIST is the best-documented route to cross-condition generalisation (§3D).
3. **Multilingual pretraining.** XLS-R saw 128 languages, which is the only candidate that addresses the Hindi gap at the representation level.
4. **Low integration cost.** It keeps the AASIST back-end, so our calibration, verdict band, streaming and fusion code apply unchanged.

**Honest risks:**
- **Latency.** About 300 M parameters versus AASIST's ~0.3 M. Real-time CPU inference may need a smaller SSL model (e.g. XLS-R distilled, or WavLM Base) or a GPU. This is measured in Experiment A, not assumed.
- **Kaggle T4 memory.** Fine-tuning a 300 M model on a 16 GB T4 needs small batches and possibly a frozen lower stack.
- **Checkpoint licence and provenance: UNVERIFIED.** Confirm the licence of the pretrained XLS-R + AASIST weights and of the XLS-R base model before use.

## 5. Proposed first experiment

**Experiment A: zero-shot benchmark of a pretrained SSL detector on unseen data.**

**Question.** Does an available pretrained XLS-R + AASIST checkpoint generalise better than our deployed AASIST (ASVspoof 5) to generators and conditions neither has seen?

**Why first:**
- It needs no training, so it follows "benchmark pretrained models first".
- It reuses every scorer, split and metric we have.
- It decides whether fine-tuning the SSL model on Kaggle is worth the GPU time.

**Design:**

| Item | Choice |
|---|---|
| Systems | (1) AASIST (ASVspoof 5), incumbent; (2) pretrained XLS-R + AASIST, trained on ASVspoof 2019 LA by its authors |
| Test sets, identical trials for both | ASVspoof 5 `dev_report` subset (unseen by system 2); In-the-Wild seeded 10 % subset; IndicSynth Hindi pilot (400 clips) |
| Excluded | ASVspoof 2019 LA eval: in-domain for system 2, so it is only a sanity check that the checkpoint loads correctly (target near its published number) |
| Preprocessing | each system's own published front-end processing; no extra normalisation |
| Metrics | EER, minDCF, min Cllr, ROC-AUC; per attack and per generator; latency p50/p95 per 4 s window on CPU; peak memory |
| Calibration | fitted on `dev_calibration` only; verdict-band shares reported on the test sets with frozen thresholds |
| Uncertainty | speaker-level (cluster) bootstrap, paired differences with 95 % intervals; a difference whose interval includes 0 is "not significant" |
| Freeze | system fingerprint recorded before scoring; each test set scored once |

**Decision rule, fixed before running:**
- If system 2 has a significantly lower minDCF on In-the-Wild **and** does not do significantly worse on ASVspoof 5 `dev_report`, it becomes the basis for Kaggle fine-tuning (ASVspoof 5 train + 2019 LA, codec augmentation, clean-EER guard).
- Otherwise, AASIST stays and we report the negative result.

**Step 0 (before any scoring):**
1. Verify the checkpoint licence and download source.
2. Pin it with a sha256 hash.
3. Reproduce its published 2021 LA or 2019 LA number on a subset to confirm it loads correctly.

**Result (2026-12-07):** the rule says adopt. XLS-R + AASIST had significantly lower minDCF on
both In-the-Wild and ASVspoof 5 `dev_report`, but it ranked Qwen3-TTS clones of a real
speaker above that speaker's own voice (T7 pilot1). So it becomes the fine-tuning base, not
the deployed detector. Numbers: `docs/MODEL_BENCHMARK.md`; run record: `docs/EXPERIMENT_LOG.md`.

## 6. Experiments 1–3 (feature level): feasibility

These answer the brief's scientific questions and can run on CPU alongside Experiment A.

- **Same-speaker pairs exist.** In ASVspoof 5 dev, every spoof is labelled with the target speaker it imitates, and all 392 spoof target speakers also have bona fide audio (checked on the protocol file, 2026-12-07).
- **Successful clones can be selected.** ECAPA already identifies attacks that pass as the target: A09, A10 and A12 are accepted over 95 % of the time. Experiment 1 should report pitch overlap separately for these "successful clone" attacks, since those are the brief's threat model.
- **Leakage guard.** Any per-feature classifier is fitted on `dev_calibration` speakers and tested on `dev_report` speakers.
- **Channel control.** Every feature is re-measured after the simulated μ-law and GSM channels. A feature that separates clean audio but shifts with the channel is reported as channel-sensitive.

**Planned outputs:**
- **Experiment 1:** per-speaker F0 distribution overlap, bona fide versus spoof, with a distance measure and its interval.
- **Experiment 2:** AUC of LFCC, CQCC and MFCC with a simple back-end, per attack.
- **Experiment 3:** AUC of group-delay and phase features, and of jitter, shimmer and HNR.

## 7. Gaps the brief raises that data cannot yet cover

1. **TTS vs VC vs cloning as separate outputs.**
   - ASVspoof 5's protocol does not label attacks as TTS or VC. The database paper describes each system, but it was unreachable and is not yet verified.
   - **Proposed definitions:**
     - **cloned:** synthetic, and matches the claimed or enrolled speaker. This combines the existing spoof and speaker branches.
     - **AI-generated:** synthetic, no claimed identity.
     - **voice-converted:** an attribution label. Keep it as research output until a labelled test set exists. Do not present it to users.
2. **Real-time voice conversion.** No verified public dataset. Generating one needs consented source speakers and an ethics review (as for T7).
3. **Modern zero-shot cloners (e.g. XTTS-class).** Partly covered: IndicSynth includes XTTS v2. ASVspoof 5 eval (A17–A32) needs the 200 GB volume.
4. **Real telephone and VoIP audio.** Only simulated so far. The T7 collection protocol is ready, but no recordings exist yet.

## 8. Deliverables plan

To avoid duplicating existing documents:

| Brief deliverable | Plan |
|---|---|
| `VOICE_CLONING_RESEARCH.md` | this file |
| `DATASET_ANALYSIS.md` | new; adds the per-dataset fields the brief asks for (speakers, counts, attack methods, formats, unseen-model suitability) and links to `dataset_protocol.md` for licence verification instead of repeating it |
| `MODEL_BENCHMARK.md` | new; one table per test set, ours and published kept apart; starts with existing baselines plus Experiment A |
| `EXPERIMENT_LOG.md` | new; one entry per run, pointing at `experiments/<area>/<run_id>/`. `weekly_progress.md` stays the narrative log |
| Modular implementation | extend the existing modules: acoustic and phase features in `research/preprocessing/features.py`; SSL detector in `research/models/antispoofing/`; fusion and calibration already in `research/evaluation/` |

## Sources (published)

- Tak et al., "Automatic speaker verification spoofing and deepfake detection using wav2vec 2.0 and data augmentation", Odyssey 2022. [arXiv 2202.12233](https://arxiv.org/abs/2202.12233); code [TakHemlata/SSL_Anti-spoofing](https://github.com/TakHemlata/SSL_Anti-spoofing).
- Müller et al., "Does Audio Deepfake Detection Generalize?", Interspeech 2022. [arXiv 2203.16263](https://arxiv.org/abs/2203.16263).
- Jung et al., AASIST, ICASSP 2022 (EER 0.83 % on 2019 LA eval, reproduced in this repo).
- ASVspoof 5 organisers' baseline README (15.2 % dev EER), repository at commit `fe23d30`.
