# Noise Cleaner (web page)

Noisy voice in, clean voice out: upload a recording or use the microphone, see the spectrogram
before and after, play both, download the clean voice. All processing is in the browser; no audio
is uploaded.

    python3 scripts/noise_cleaner_web.py       # downloads what it needs once, opens the browser
    node frontend/noise_cleaner/test.mjs       # checks the light filter against the official model

The `gh-pages` branch holds a ready-to-host copy without the voice sample. GitHub Pages serves it at
<https://manav252.github.io/trustvoice/> while the repository is public (or on a paid GitHub plan). To update it, run `python3 scripts/noise_cleaner_web.py --site DIR` and commit DIR there. The Android
app there (`NoiseCleaner.apk`) is `:cleaner:assembleRelease`, also built without the sample.

Two filters:

- **DPDFNet** (`dpdfnet.js`; dpdfnet4, Ceva, Apache-2.0, 12 MB, run by ONNX Runtime Web, MIT):
  the one this page and the Noise Cleaner phone app (`android/cleaner`) use. Live delay 60 ms plus the
  device's audio buffers.
- **GTCRN** (`gtcrn.js`; MIT, 0.14 MB): the light filter of the TrustVoice phone app, used here only if the other cannot load.

Mean scores against the clean original (higher is better; 24 short mixes at 0 or 5 dB with wind,
rain, animals, engines and similar, made for this comparison; a small check, not a benchmark):

| | noisy | GTCRN | DeepFilterNet3 | dpdfnet2 | dpdfnet4 | dpdfnet8 |
|---|---|---|---|---|---|---|
| PESQ, wind (8) | 1.59 | 2.45 | 2.84 | 2.99 | 3.04 | 3.08 |
| PESQ, other noise (16) | 1.27 | 1.70 | 1.91 | 2.04 | 2.09 | 2.11 |
| STOI, wind (8) | 0.956 | 0.956 | 0.974 | 0.979 | 0.980 | 0.982 |
| STOI, other noise (16) | 0.820 | 0.870 | 0.907 | 0.925 | 0.931 | 0.934 |

No filter gives back a voice perfectly when the noise is as loud as the voice. It does not clean
phone calls.
