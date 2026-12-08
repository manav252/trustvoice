# Experiment Log

One entry per run, newest first. Each points at its committed outputs. The narrative log stays in
`docs/weekly_progress.md`; numbers are in `docs/MODEL_BENCHMARK.md`.

## 2026-12-08 · Shortcut audit with the paper's band rule (ASVspoof 5 dev, In-the-Wild)

- **Question:** can one trivial feature tell bona fide from spoof in our evaluation data? Method
  of arXiv 2612.07089 ("Right for the Wrong Reasons", Müller, Kawa et al., AAAI 2027): Eq. 1 band
  classifier on one feature, EER on the ROC convex hull, fitted in-sample.
- **Code / outputs:** `research/evaluation/shortcuts.py` (BS.1770 loudness, band-rule EER;
  `tests/test_shortcuts.py`), `scripts/shortcut_audit.py`,
  `experiments/shortcuts/<set>/{features.tsv,results.json}`, figure `docs/figures/shortcuts.png`
  (`scripts/plot_shortcuts.py`).
- **Sets:** seeded 10 % subsets. ASVspoof 5 dev: 3,133 bona fide, 10,960 spoof. In-the-Wild:
  1,996 bona fide, 1,182 spoof.
- **Differences from the paper:** silence comes from an energy gate (20 ms frames more than
  40 dB below the clip's 95th-percentile frame), not WebRTC VAD; band
  edges are searched on 200 quantiles; subsets, not full sets.
- **Result** (band-rule EER %, ours / paper; 50 = no shortcut):

  | Feature | ASVspoof 5 dev | In-the-Wild |
  |---|---|---|
  | duration | 47.6 / 46.5 | 39.2 / 41.7 |
  | loudness (LUFS) | 46.6 / 44.4 | 35.7 / 36.5 |
  | active speech level (ours only) | 45.8 / – | 37.7 / – |
  | leading silence | 47.3 / 46.0 | 34.2 / 29.3 |
  | trailing silence | 47.0 / 48.7 | 35.5 / 39.2 |
  | silence ratio | 39.5 / 43.3 | 31.8 / 46.0 |

  - Our numbers are within 5 points of the paper's, except silence ratio on In-the-Wild:
    52 % of its real clips have no gated-silent frame (16 % of fakes), so our energy gate
    separates them better than the paper's VAD. Treat that row as specific to the feature definition.
  - ASVspoof 5 has only weak shortcuts. Held out (band chosen on `dev_calibration` speakers,
    errors on `dev_report`), every feature is at 47–50 % except silence ratio, at 40.7 %.
  - In-the-Wild is strongly shortcut-prone: fakes are longer, about 3 LU quieter and more often
    start with silence. Its EERs for content-blind rules are 32–39 %, so a detector's In-the-Wild
    score can partly reflect these cues.
- **For the product:** the level shortcut matches our quiet-voice false alarms. The level
  correction removes level as a cue at inference. Duration and silence cues remain, so the
  analysis tab will show where a recording sits on these distributions.
- **Limits:** the ASVspoof 5 train audio is not on this machine, so the training set aasist5
  learned from is not audited.

## 2026-12-08 · Kaggle run 2: aasist5 fine-tune with codec augmentation (validation only)

- **Setup:** `experiments/finetuned/kaggle2/run_info.json`. Init AASIST-ASVspoof5; ASVspoof 5
  train (73,000) + ASVspoof 2019 LA train A01–A06 (25,380); codec augmentation μ-law, GSM-FR,
  G.722; lr 5e-6 (run 1: 2e-5), 3 epochs, 12,297 steps, seed 1234.
- **Validation** (`val.jsonl`; 2,316 files from `dev_calibration` speakers, the same set as
  run 1):

  | | Start | Best (step 8,000) | End (step 12,297) |
  |---|---|---|---|
  | minDCF, clean + telephony | 0.433 | 0.352 | 0.354 |
  | minDCF, clean | 0.330 | 0.276 | 0.276 |
  | EER, clean | 15.2 % | 14.8 % | 14.1 % |
  | minDCF, telephony | 0.536 | 0.429 | 0.431 |
  | EER, telephony | 22.9 % | 20.1 % | 19.7 % |

  - unlike run 1 (clean EER 15.2 % → 20.2 %), clean audio did not get worse by the end;
  - clean EER was worse than at the start from step 1,000 to 3,000 (17.4 % at step 1,000);
  - most of the gain came in the first 1,000 steps; after step 2,000 minDCF stays within
    0.352–0.361.
- **Not yet a result:** these are validation numbers on the speakers that also choose the best
  step and fit the calibration. Before any claim or switch in the app:
  - score the checkpoint on `dev_report`, In-the-Wild, the scenario bench and pilot1;
  - refit the calibration.
- **Missing:** the checkpoint itself. Only `data.pkl`, `version` and `byteorder` arrived;
  those three files are the index of the `.pt` archive, without the `data/` tensor files.
- **Expected limit:** the augmentation has no noise and no Opus, which are the bench's worst
  conditions.

## 2026-12-07 · Scenario test bench: simulated everyday conditions

- **Question:** how do both detectors hold up under phone codecs, Bluetooth, noise, echo,
  level problems and short clips, before any end-to-end deployment?
- **Code:** `research/preprocessing/scenarios.py` (21 scenarios, tests in
  `tests/test_scenarios.py`); `scripts/scenario_eval.py`.
- **Outputs:** `experiments/robustness/scenarios/{<scenario>.tsv,results.json}`; tables in
  `docs/MODEL_BENCHMARK.md`.
- **Trials:** 200 bona fide + 200 spoof from ASVspoof 5 `dev_report` (seed 1234), plus pilot1.
  Calibration frozen. All conditions are **simulated**.
- **Result:**
  - aasist5 is reliable only on clean or lightly compressed wideband audio (clean, Opus 24k,
    mSBC, AAC, MP3, light echo: minDCF 0.22–0.28);
  - steady noise (pink SNR 10, white SNR 20, car + Bluetooth) makes aasist5 call almost
    everything synthetic: 92–99 % of real voices flagged;
  - babble (crowd) noise does the opposite: aasist5 catches only 15–22 % of fakes;
  - narrowband phone codecs: aasist5 catches 11–51 % of fakes (GSM with 5 % packet loss: 11 %);
  - w2v2_aasist has lower minDCF than aasist5 in every scenario except `quiet`, but flags 0 of 10 pilot1 clones in every scenario, and flags 55 % of real
    voices on GSM and 82 % on the simulated street call;
  - a −30 dB level change hurts both (aasist5 orders 8 % of pilot1 pairs correctly), which
    points to missing loudness normalisation in the input path (hypothesis, not yet tested);
  - 1 s clips: real voices flagged 35 % (aasist5) and 54 % (w2v2).
- **Limits:** simulated conditions only; 400 trials per scenario; pilot1 is one speaker.
- **Audit, 2026-12-08:**
  - **Reproducibility:** clean scores match the earlier ASVspoof 5 runs to 3e-6, the loader
    matches the app, and no babble talker overlaps a test speaker.
  - **Two simulation bugs fixed, 5 scenarios re-scored:**
    - AAC, MP3 and mSBC kept 1,024 / 1,105 / 73 samples of encoder priming, which shifted the
      audio. With the fix, the pilot1 clones are caught 10/10 under AAC and MP3 (was 9/10 and
      8/10).
    - Pink noise had a DC offset and half its power below 100 Hz; it is now high-passed at
      50 Hz. That makes `pink_snr10` and `car_bluetooth` harsher than first reported.
  - **App-path check:** the app takes the median over windows instead of the first 4 s. It
    gives the same verdict in 89.8–99.5 % of clips (see `docs/MODEL_BENCHMARK.md`).
- **Next:** loudness normalisation before scoring (re-run `quiet`, `clipped`); noise and codec
  augmentation in the XLS-R fine-tune; per-channel calibration; real recordings (T7, replay).

## 2026-12-07 · Experiment A: zero-shot XLS-R + AASIST against aasist5

- **Question:** does a pretrained SSL detector generalise better than the deployed aasist5 to
  data neither was tuned on?
- **Design:** `docs/VOICE_CLONING_RESEARCH.md` §5, fixed before scoring.
- **Code:** `scripts/experiment_a.py`; scores from `scripts/run_experiment.py` with
  `research/configs/w2v2_aasist_{in_the_wild,asvspoof5_dev}_subset10.yaml`.
- **Outputs:** `experiments/baseline/experiment_a/results.json`;
  `experiments/baseline/w2v2_aasist_pretrained/{in_the_wild_subset10,asvspoof5_dev_subset10,indicsynth_pilot}/`;
  `experiments/baseline/aasist_asvspoof5_pretrained/indicsynth_pilot/`.
- **Model:** `SpeechAntiSpoofingBenchmarks/W2V2-AASIST` at `28cd1839`, ONNX sha256 `837169de…`.
- **Result:**
  - minDCF on In-the-Wild: 0.262 against 0.746, difference −0.484 [−0.650, −0.278];
  - minDCF on ASVspoof 5 `dev_report`: 0.147 against 0.306, difference −0.159 [−0.198, −0.118];
  - Hindi spoofs detected: 25 % against 19 %, not significant;
  - latency: about 1.6× slower and 3.9× the memory.
- **Decision (pre-registered rule):** adopt XLS-R + AASIST as the base for fine-tuning.
  Significantly lower minDCF on In-the-Wild, and not worse (in fact lower) on ASVspoof 5.
- **Caveat recorded after the rule was applied:** on T7 pilot1 (below) it ranks Qwen3-TTS
  clones above the speaker's real voice. So it is adopted for fine-tuning, not deployed as is:
  fine-tuning must add recent generators, and T7 must be re-run before any switch in the app.

## 2026-12-07 · T7 pilot1: one speaker against Qwen3-TTS clones

- **Protocol:** `docs/realworld_collection.md`. Participant P01, consent `C001-self`; audio
  outside Git.
- **Generator:** `scripts/make_clone_set.py`, Qwen3-TTS-12Hz-0.6B-Base at `5d83992`, seed 1234,
  in-context mode with the reference transcript.
- **Outputs:** `experiments/realworld/pilot1/{clips.tsv,results.json,w2v2_aasist_raw_scores.tsv}`.
- **Result:**
  - aasist5 orders 96 % of real–clone pairs correctly and calls all 10 clones "likely synthetic",
    but calls no real clip "likely genuine";
  - w2v2_aasist orders only 26 % correctly.
- **Limits:** n = 20, one speaker, one microphone, one generator; real clips are noisier than
  the clones.
- **Next:** replay the clones through a speaker and re-record them; more participants.
