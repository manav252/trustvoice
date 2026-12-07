# Experiment Log

One entry per run, newest first. Each points at its committed outputs. The narrative log stays in
`docs/weekly_progress.md`; numbers are in `docs/MODEL_BENCHMARK.md`.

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
