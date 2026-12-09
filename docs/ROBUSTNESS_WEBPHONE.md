# Web phone AI-voice check under everyday conditions (simulated)

Date: 2026-12-09. Script: `scripts/scenario_eval_webphone.py`. Results:
`experiments/robustness/webphone/results.json` (per-clip scores in `<scenario>.tsv`, clip ids only).

## What was tested

- **Scored exactly as the web phone scores:** `aasist5.onnx` (the file the browser runs), every
  4.04 s window with a 2 s hop, median, wideband calibration, then the app's three labels:
  "AI voice", "Not sure", "Sounds human".
- **Clips:**
  - 200 real and 200 fake English clips (ASVspoof 5 dev, the seeded sample of `scenario_eval.py`);
  - 200 fake **Hindi** clips (IndicSynth: 100 freevc24 voice conversion, 100 xtts_v2 TTS clones);
  - the 20 consented pilot clips (10 real recordings of one speaker on a laptop mic, 10 Qwen3-TTS
    clones of the same speaker).
- **Conditions:** 12 simulations from `research/preprocessing/scenarios.py`. Four are new in this
  run: loudspeaker replay, replay then a web call, replay then a SIM call, and a caller in a car on
  a web call.

**These are simulations, not real calls or real rooms.** Real recordings remain the evidence.

**IndicSynth has no real Hindi speech,** so for Hindi only the share of fakes caught is measured.
How often a real Hindi speaker would be wrongly called "AI voice" is **not** measured. The EERs
pair English real speech with each fake set.

## Results

"AI / ? / human" = % called *AI voice* / *Not sure* / *Sounds human*.

| Condition | English fakes AI / ? / human | Hindi fakes AI / ? / human | English real: wrongly "AI voice" | Pilot real: wrongly "AI voice" | EER (English / Hindi fakes) |
|---|---|---|---|---|---|
| Clean | 81.5 / 14.5 / 4.0 | 20.5 / 79.5 / 0.0 | 3.5 % | 10 / 10 | 11.0 / 24.0 % |
| Web call (Opus 24k) | 79.5 / 17.5 / 3.0 | 18.0 / 82.0 / 0.0 | 3.5 % | 10 / 10 | 14.5 / 22.0 % |
| SIM call (GSM) | 82.5 / 17.5 / 0.0 | 42.0 / 58.0 / 0.0 | **31.0 %** | 10 / 10 | 23.0 / 44.0 % |
| Bluetooth earbuds (mSBC) | 82.0 / 14.5 / 3.5 | 15.5 / 84.5 / 0.0 | 4.0 % | 10 / 10 | 12.0 / 27.0 % |
| Traffic / vehicle noise (pink, 10 dB) | 100 / 0 / 0 | 100 / 0 / 0 | **100 %** | 10 / 10 | 41.0 / 47.5 % |
| Street, other talkers (10 dB) | 22.5 / 75.5 / 2.0 | 0.5 / 98.0 / 1.5 | 1.5 % | 4 / 10 | 25.5 / 45.5 % |
| Caller in a car, Bluetooth | 100 / 0 / 0 | 100 / 0 / 0 | **100 %** | 10 / 10 | 41.5 / 51.0 % |
| Caller in a car, web call | 100 / 0 / 0 | 100 / 0 / 0 | **100 %** | 10 / 10 | 43.5 / 46.5 % |
| Small room (RT60 0.3 s) | 80.0 / 16.5 / 3.5 | 22.0 / 78.0 / 0.0 | 5.5 % | 10 / 10 | 12.5 / 26.5 % |
| AI voice played through a loudspeaker | 61.5 / 37.5 / 1.0 | 28.5 / 71.5 / 0.0 | 8.0 % | 10 / 10 | 23.5 / 30.0 % |
| Loudspeaker, then web call | 51.5 / 47.5 / 1.0 | 19.5 / 80.5 / 0.0 | 4.0 % | 10 / 10 | 23.5 / 27.5 % |
| Loudspeaker, then SIM call | 24.5 / 73.5 / 2.0 | 2.5 / 95.5 / 2.0 | 2.5 % | 10 / 10 | 37.0 / 46.0 % |

## What it means

1. **English, clean or over a web call: works reasonably.** About 80 % of fakes are called
   "AI voice", and about 4 % of real voices are wrongly flagged.
2. **Hindi fakes are mostly missed.** About 20 % are called "AI voice" and about 80 % "Not sure".
   None is called "Sounds human", so the model is unsure rather than fooled. The model was trained
   on English (ASVspoof 5).
3. **Noise breaks it.** With traffic or car noise, *every* clip is called "AI voice", real
   speakers included. A real person calling from a car would be labelled as AI.
4. **Other talkers in the background hide fakes.** In street babble, almost no fake is caught,
   though few real voices are flagged either.
5. **A loudspeaker hides fakes, as expected.** English fakes caught drops from 81.5 % to 61.5 %
   (replay), 51.5 % (replay then web call) and 24.5 % (replay then SIM call). Hindi drops to
   about 2 % over a SIM call.
6. **SIM-call audio:** 31 % of real English voices are called "AI voice".
7. **The pilot speaker's real recordings are all called "AI voice" on this path.**
   - The model still ranks them above the clones of the same speaker, but all fall below the
     calibrated "AI voice" threshold.
   - Making them louder does not fix it: at -20 dBFS, 6 of 10 are still "AI voice".
   - The earlier bench, with a different path (first crop only, band routing), called 3 of 10
     "AI voice".
   - So the calibration from ASVspoof 5 does not transfer to this speaker and microphone.

## Consequences for the product

- **Confirms the design change of 2026-12-09:** an AI voice alone only gets a calm label; scam
  words decide warnings, family alerts and auto-end. Given points 3, 6 and 7, the voice label must
  not trigger anything on its own.
- **Proposed next steps:**
  - Detect background noise and show "Too noisy to judge" instead of "AI voice".
  - Fine-tune with Indian-language real and fake speech plus noise and codec augmentation.
  - Collect consented real Hindi recordings (pilot 2), so false alarms on real Hindi speakers can
    be measured.
