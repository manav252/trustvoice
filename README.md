# TrustVoice

TrustVoice is a research project with a production track. It aims to detect AI-generated speech, voice cloning and impersonation in real time.

**Working research title:** *Adaptive Real-Time Voice Authenticity and Impersonation Detection Framework Using Multi-Branch Feature Fusion and Temporal Evidence Aggregation.*

> **Status: Week 2 (baselines measured; research prototype API and CLI).**
> All numbers below come from `experiments/**/results.json`, produced by committed configs in
> `research/configs/`. These are public pretrained baselines, not the TrustVoice fusion model,
> and none of them is reliable against current voice generators.

## Noise Cleaner: try it

Noisy voice in, clean voice out, in real time, with spectrograms before and after. The sound is
processed on your own device and is not uploaded. For the private repository you need to be a
collaborator and signed in to GitHub.

**Web app** (Mac or Linux with Git and Python 3):

```bash
git clone -b android-app https://github.com/manav252/trustvoice
cd trustvoice
python3 scripts/noise_cleaner_web.py
```

It opens <http://localhost:8765> in the browser. The first run downloads the filter and makes a windy
voice sample. Upload a noisy recording, use the microphone, or play the sample. Ctrl+C stops it.

**Android app** (64-bit phone, Android 8 or later): download
[NoiseCleaner.apk](https://github.com/manav252/trustvoice/raw/gh-pages/NoiseCleaner.apk) (19 MB), open it
on the phone and allow the install. Test build, not yet tried on a real phone.

Filter: DPDFNet by Ceva (Apache-2.0), run by ONNX Runtime (MIT). It does not clean live phone
calls, and a voice buried in very loud noise can still sound rough. Code and scores:
[web app](https://github.com/manav252/trustvoice/tree/android-app/frontend/noise_cleaner),
[Android app](https://github.com/manav252/trustvoice/tree/android-app/android/cleaner).

### Measured so far

| System (pretrained, unmodified) | Data | Result |
|---|---|---|
| AASIST (2019 LA) | ASVspoof 2019 LA eval, 71,237 trials | EER 0.83 %, min t-DCF 0.0275 (matches the paper) |
| AASIST (2019 LA) | ASVspoof 5 dev, 10 % subset (14,093) | EER 38.4 %, minDCF 0.875 |
| RawNet2 (2021 DF) | ASVspoof 5 dev, 10 % subset | EER 34.5 %, minDCF 0.828 |
| AASIST, ASVspoof 5 organisers' baseline | ASVspoof 5 dev, 10 % subset | EER 15.1 %, minDCF 0.313; A12 73.6 % |
| same, calibrated on `dev_calibration` | `dev_report` speakers (7,172) | minDCF 0.306, actDCF 0.316 (raw: 0.974) |
| A12 veto (exploratory): aasist5 + 2019 AASIST at 1 % of real speech | ASVspoof 5 dev_report | A12 detected 0 → 52.9 %, spoofs called genuine 5.23 → 2.29 %, real speech called synthetic 3.82 → 4.92 %; dropped: no gain on In-the-Wild |
| AASIST, ASVspoof 5 organisers' baseline, frozen ASVspoof 5 thresholds | In-the-Wild, seeded 10 % (3,178) | EER 26.8 %; **59.1 % of real speech called synthetic**, 95.6 % of fakes detected |
| App verdict with phone-band routing, simulated codecs | ASVspoof 5 dev_report (7,172) | real speech called synthetic: clean 3.7 %, GSM 5.6 %, Opus 12k 3.0 %, Opus 24k 3.6 %, **G.722 8.9 %**; spoofs detected 75.0 % clean, 38–42 % on narrowband codecs |
| same, simulated 8 kHz μ-law phone audio, calibrated on it | `dev_report` speakers | EER 22.8 %, minDCF 0.508 [95 % CI 0.470, 0.537] vs clean 0.306 [0.278, 0.333] |
| same, phone audio with the app's clean calibration | `dev_report` speakers | 23.8 % of genuine speech called "likely synthetic" (clean: 3.8 %); spoofs caught 77.7 % |
| same, phone audio routed to a phone calibration by high-band energy (app default) | `dev_report` speakers | genuine called "likely synthetic" 4.4 %, but spoofs caught 52.2 % (rest mostly inconclusive); actDCF 0.663 → 0.535; clean audio unchanged |
| same | ASVspoof 2019 LA eval subset (7,119) | EER 33.7 % (2019-trained AASIST: 0.95 %) |
| ECAPA-TDNN (VoxCeleb) | ASVspoof 5 Track 2 subset | SV-EER 2.2 %, but accepts 53.8 % of spoofs as the target |
| ECAPA + calibrated AASIST (SASV, C1) | Track 2 subset, report speakers | a-DCF 0.290 vs 0.353 ECAPA alone; difference not significant (95 % CI −0.140 to +0.006, 57 speakers) |

The CLI and API default to the calibrated ASVspoof 5 AASIST with three outcomes. On held-out
speakers it called 75.7 % of spoofs "likely synthetic" and 5.2 % "likely genuine". It called
87.5 % of genuine speech "inconclusive", so it rarely confirms a real voice.

Weekly details: [`docs/weekly_progress.md`](docs/weekly_progress.md). Metric definitions and
splits: [`docs/experiment_protocol.md`](docs/experiment_protocol.md).

## Try it

```bash
bash scripts/fetch_aasist.sh && bash scripts/fetch_rawnet2.sh && python scripts/fetch_ecapa.py
python scripts/analyze_file.py clip.wav [--reference ref.wav] [--json]   # one file
HF_HUB_OFFLINE=1 uvicorn backend.app.main:app --port 8000                 # API + test page (file or live) at /
python scripts/smoke_test.py                                              # lint, tests, regression
```

Phone access, HTTPS and the container are covered in [`docs/deployment.md`](docs/deployment.md).
GPU fine-tuning (Kaggle or Colab, resumable): `research/notebooks/finetune_cm_kaggle_colab.ipynb`.

## Research questions (hypotheses, not claims)

1. **Adaptive multi-branch fusion:** can a learned gating network beat fixed-weight fusion and single-model baselines? It would weight four branches: synthetic-speech detection, speaker identity, audio integrity and audio quality.
2. **Temporal evidence aggregation:** in streaming, does GRU or TCN aggregation over overlapping windows improve the trade-off between stability and detection latency? Baselines are single-window, moving-average and EMA.
3. **Identity-aware impersonation assessment:** combining consent-based speaker verification with spoof detection. Speaker similarity is never treated as evidence that speech is human, because a good clone *should* resemble its target.
4. **Quality-aware calibration and abstention:** temperature scaling, quality-conditioned thresholds and an explicit *inconclusive* outcome.

## Repository layout

```
research/      models (antispoofing, speaker, fusion, common), datasets, preprocessing,
               training, evaluation, configs, notebooks
backend/       FastAPI service (api, services, streaming, inference, database, schemas), tests
frontend/      React + TypeScript dashboard
integrations/  twilio/, webrtc/
datasets/      versioned manifests and metadata only. Raw audio is never committed.
experiments/   baseline/, fusion/, multilingual/, robustness/
deployment/    Docker and AWS (later phases)
docs/          proposal, architecture, dataset and experiment protocols, weekly progress
scripts/       fetch, scoring, evaluation, experiment runner, smoke test, CLI
tests/         repository-level tests
```

Model architectures, training, evaluation and production inference are kept in separate places. Production inference imports models from `research/models` instead of copying them.

## Environment setup

Requires **Python 3.11** (pinned to `>=3.11,<3.12`).

```bash
python3.11 -m venv .venv   # or: uv venv --python python3.11 .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Use `requirements.lock.txt` for an exact transitive reproduction.

**CPU-only machines:** the PyPI torch wheel bundles CUDA libraries (~4 GB). To avoid them, install torch and torchaudio from the CPU index first:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchaudio==2.11.0
```

**Verify the environment:**

```bash
python scripts/check_environment.py
pytest
ruff check . && ruff format --check .
```

Tests that need model weights or ASVspoof data skip until the fetch scripts have been run
(`scripts/fetch_aasist.sh`, `scripts/fetch_rawnet2.sh`, `scripts/fetch_ecapa.py`) or
`TRUSTVOICE_DATA_ROOT` points at the data. CI (`.github/workflows/ci.yml`) runs the same checks
without them on every push and pull request.

### Dependency notes

- `torch` and `torchaudio` must be an **exactly matched** pair (2.11.0 / 2.11.0). `torchaudio==2.11.1` fails to load against `torch==2.11.0`.
- Audio I/O uses **soundfile (libsndfile)** rather than `torchaudio.load`, which now requires TorchCodec. torchaudio is still used for DSP (resampling, spectrograms).
- Backend dependencies are in `requirements.txt` (`backend` extra in `pyproject.toml`); the container uses `requirements-serve.txt`. The React frontend is not started; the API serves a plain HTML test page.

## Data and privacy rules

- Raw datasets, voice samples, call audio, checkpoints and secrets are **never** committed (see `.gitignore`).
- Dataset access, licences and permitted use go in `docs/dataset_protocol.md` before any data is used.
- Voice enrollment is consent-based. Raw call audio is not retained by default.

## Progress

See [`docs/weekly_progress.md`](docs/weekly_progress.md).

## Licence

Not yet selected (see `LICENSE`). Third-party code and models keep their own licences.
