# Deployment (Week 2 prototype)

TrustVoice is a research prototype. The verdicts come from public baseline detectors. Their
measured weaknesses are recorded in `docs/weekly_progress.md`. The service must not be used to
make decisions about real people.

## What gets served

- `GET  /api/v1/health`: model status and the disclaimer.
- `POST /api/v1/analyze`: multipart `audio` (required). Optional `references` (up to 5) need
  `consent=true`.
- `GET  /`: a mobile test page. It records unprocessed WAV in the browser (no echo cancellation,
  noise suppression or AGC) or takes an uploaded file.

The server is stateless:

- Each upload is written to a temp directory and deleted in a `finally` block.
- Nothing is logged except the duration, wall time and verdict.
- One inference runs at a time.

Limits come from environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `TRUSTVOICE_DATA_ROOT` | `/home/user/data` | where fetched weights live |
| `TRUSTVOICE_MAX_UPLOAD_MB` | 25 | per-file size limit |
| `TRUSTVOICE_MAX_DURATION_S` | 180 | per-file length limit |
| `TRUSTVOICE_MAX_REFERENCES` | 5 | reference clips per request |
| `TRUSTVOICE_DETECTORS` | `aasist5` | which detectors run (`aasist5`, `aasist`, `rawnet2`) |
| `TRUSTVOICE_THREADS` | 4 | torch CPU threads |

## 0. Demo on a laptop (quickest, microphone included)

Docker, CPU only, the same image that was built and tested on 2026-12-06. Build it the evening
before: the first build downloads about 1 GB and takes 10-20 minutes.

```bash
git clone https://github.com/manav252/trustvoice.git && cd trustvoice
docker build --build-arg TRUSTVOICE_CODE_COMMIT=$(git rev-parse HEAD) -t trustvoice .
docker run --rm -p 7860:7860 trustvoice
```

Open `http://localhost:7860/`. The microphone works because the page is on `localhost`.
Checked in Chromium on 2026-12-06:

- an ASVspoof 5 spoof upload gives "Likely synthetic" and a bona fide one "Inconclusive", about
  3 s each;
- the live check updates every 2 s and gives a final verdict on Stop.

Expect most real voices to come out "Inconclusive". That is the honest behaviour of the current
baseline detector (see the disclaimer on the page), not a fault.

## 0b. Demo on a Mac without Docker (conda)

```bash
cd ~/trustvoice && git pull
conda create -y -n trustvoice python=3.11 && conda activate trustvoice
python -m pip install -r requirements-serve.txt
bash scripts/fetch_aasist.sh
export TRUSTVOICE_DATA_ROOT="$HOME/trustvoice-data" && mkdir -p "$TRUSTVOICE_DATA_ROOT"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Use `python -m pip` and `python -m uvicorn`, not bare `pip`/`uvicorn`: on a Mac with another
Python installed (e.g. python.org 3.12 under `/Library/Frameworks`), the shell can pick that
Python's `uvicorn`, which fails with `No module named 'soundfile'`.

Open `http://localhost:8000/`. Only the aasist5 weights are needed for the page. The speaker
comparison (optional section) also needs `python scripts/fetch_ecapa.py`.

## 1. Local run

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
bash scripts/fetch_aasist.sh && bash scripts/fetch_rawnet2.sh && python scripts/fetch_ecapa.py
HF_HUB_OFFLINE=1 .venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/`.

You can run the same analysis without a server:

```bash
python scripts/analyze_file.py clip.wav --reference ref.wav --json
```

## 2. Phone on the same Wi-Fi

Open `http://<laptop-LAN-IP>:8000/` on the phone. **Upload works, but the Record and live check
buttons do not.** Browsers allow microphone access only on HTTPS or `localhost`. To record on a phone you
need an HTTPS URL, for example from option 3.

## 3. Hugging Face Spaces (Docker), for a public HTTPS URL

The `Dockerfile` builds a CPU image:

- It installs `requirements-serve.txt` and CPU-only torch.
- At build time it runs the three fetch scripts. These pin commits and check SHA-256 hashes.
- It serves on port 7860, the Spaces default, as user 1000, with `HF_HUB_OFFLINE=1`.

Deploying to Spaces:

1. Create a Space with the Docker SDK.
2. Push this repository's tree to it.
3. Spaces builds the image and serves it over HTTPS.

**This publishes the service.** Decide who may use it before deploying. Uploaded audio passes
through the Space's hardware.

**Verification status (2026-12-06): the image builds and serves offline.** Built with Docker 29.9.3
from this `Dockerfile`, unchanged: 3.36 GB on disk, 897 MB compressed. The build sandbox reaches
the internet only through an HTTPS proxy, so the test build used a local base image (python:3.11-slim
plus the proxy's CA certificate, apt switched to the HTTPS mirrors), passed in with
`--build-context`, `--network host` and proxy build arguments. That base was never pushed. Spaces
needs none of it. Checked with the container started under `--network none`, so no internet:

- runs as uid 1000 with `HF_HUB_OFFLINE=1`; health reports the models loaded and ffmpeg present;
- `/api/v1/analyze` on an ASVspoof 5 dev bona fide FLAC (inconclusive), a spoof FLAC (likely
  synthetic) and the same spoof as 44.1 kHz MP3 via ffmpeg (likely synthetic), about 2–3 s each;
- `/api/v1/stream`: ready, three updates, final verdict for 9 s of audio sent in 0.5 s chunks;
- the same two files give identical raw scores (6.4496 and 2.5027) and identical calibration file
  hashes inside the image and in the development venv.

To record the code version in the system fingerprint (the image has no `.git`), build with
`--build-arg TRUSTVOICE_CODE_COMMIT=$(git rev-parse HEAD)`. A Spaces build sets no build arguments,
so its fingerprint shows `code_commit: null` unless the Space's Dockerfile sets the value.

Not yet verified: a build on Spaces itself, HTTPS and microphone access from a phone through the
Space URL, and speed on the free 2 vCPU hardware.

Expected CPU cost on free Spaces hardware (2 vCPU): measured on this machine at 4 threads,
AASIST takes about 250 ms and RawNet2 about 70 ms per 4 s window. The free tier is likely
slower.

## Licences of what the image downloads

LICENSE files read from the pinned clones:

- **AASIST** (clovaai): MIT, © NAVER Corp.
- **ASVspoof 5 `Baseline-AASIST`:** MIT, © NAVER Corp.
- **ASVspoof 2021 `DF/Baseline-RawNet2`:** MIT, © eurecom-asp.
- **SpeechBrain ECAPA:** Apache-2.0, per its model card.

The ASVspoof 5 `evaluation-package` has no licence file. It is imported from the clone and is
not copied into the image's source tree.

The pretrained weights were trained on challenge data, so their redistribution terms follow the
challenges' terms. See `docs/dataset_protocol.md`.

The weights are fetched at build time and are never committed to this repository.
