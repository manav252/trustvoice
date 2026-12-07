# Experiment Log

One entry per run, newest first. Each points at its committed outputs. The narrative log stays in
`docs/weekly_progress.md`; numbers are in `docs/MODEL_BENCHMARK.md`.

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
    mSBC, AAC, MP3, light echo: minDCF 0.23–0.28);
  - steady noise (pink SNR 10, white SNR 20, car + Bluetooth) makes aasist5 call almost
    everything synthetic: 92–96 % of real voices flagged;
  - babble (crowd) noise does the opposite: aasist5 catches only 15–22 % of fakes;
  - narrowband phone codecs: aasist5 catches 11–51 % of fakes (GSM with 5 % packet loss: 11 %);
  - w2v2_aasist has lower minDCF than aasist5 in every scenario except `quiet`, but flags 0 of 10 pilot1 clones in every scenario, and flags 55 % of real
    voices on GSM and 82 % on the simulated street call;
  - a −30 dB level change hurts both (aasist5 orders 8 % of pilot1 pairs correctly), which
    points to missing loudness normalisation in the input path (hypothesis, not yet tested);
  - 1 s clips: real voices flagged 35 % (aasist5) and 54 % (w2v2).
- **Limits:** simulated conditions only; 400 trials per scenario; pilot1 is one speaker.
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
