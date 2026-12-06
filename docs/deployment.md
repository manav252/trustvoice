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

**Verification status: the image has not been built yet.** The development container has a
Docker client but no daemon. What was verified instead:

- A clean venv with only `requirements-serve.txt` installed passes the API calls.
- A build simulation ran the fetch scripts from scratch into an empty data root (216 MB of
  weights, 23 MB of code clones).
- The server then started with `HF_HUB_OFFLINE=1` and no HF cache, and answered a real
  `/analyze` request.
- This simulation found and fixed a bug: ECAPA had tried to reach the Hub when no HF cache was
  present.

The first real `docker build` may still fail on image-specific issues, such as apt package
names or the CPU torch wheel index.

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
