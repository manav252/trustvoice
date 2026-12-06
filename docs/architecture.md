# Architecture

Status key: **[built]** implemented and tested · **[partial]** a working baseline exists · **[planned]** not started.

## 1. Layers

```
research/      models, datasets, preprocessing, training, evaluation (pure Python, no web code)
backend/       FastAPI service: imports research/ for inference, owns I/O, auth, storage
frontend/      React dashboard: talks to backend over REST + WebSocket only
integrations/  Twilio / WebRTC adapters: convert vendor audio into the common stream format
```

Rules:
- Model code lives once in `research/models`. The backend imports it and never copies it.
- Route handlers contain no inference logic. Services wrap the research code.

## 2. Audio path (shared by research and live inference)

```
source (file | Twilio | WebRTC)
  → decode                [built: files via soundfile; planned: Twilio μ-law frames, WebRTC]
  → standardise           [built: explicit mono down-mix, sinc resample to 16 kHz, logged]
  → validate              [built: typed issues; errors ⇒ "inconclusive", never scored]
  → window                [built: offline and streaming windowers, identical output]
  → detector branches     [partial: pretrained AASIST, AASIST-ASVspoof5, RawNet2 (spoof) and ECAPA
                           (identity) wrapped and evaluated; integrity, quality branches planned]
  → fusion                [partial: logistic score fusion (F1) and SASV C0/C1 probes; adaptive planned]
  → temporal aggregation  [planned: MA / EMA / GRU / TCN, compared]
  → calibrated risk       [partial: logistic calibration to LLR on dev_calibration, routed wideband vs
                           phone-band by high_band_db; three-way verdict band; learned
                           quality-conditioned calibration planned]
  → event (WebSocket)     [partial: WS /api/v1/stream sends a running verdict per window; no call
                           ids, storage or dashboard fan-out yet]
```

**Built components** (`research/preprocessing/`):

| Module | Responsibility |
|---|---|
| `audio_io.py` | Load and inspect audio. Keeps the original properties (`AudioInfo`) and a processing log. Rejects missing, corrupt, empty and truncated files, including truncated WAVs that libsndfile would load silently. |
| `transforms.py` | Mono down-mix, resampling (pinned torchaudio sinc settings), opt-in peak normalisation. |
| `segmentation.py` | `window_bounds` / `segment` (offline) and `StreamingWindower` (live), with tail policy drop/pad/keep. Windows carry stream sample indices for time alignment. |
| `quality.py` | Peak/RMS dBFS, DC offset, clipping ratio and longest run, silence ratio, heuristic SNR estimate, 99%-energy bandwidth. |
| `validation.py` | Turns quality measurements into errors and warnings under a `ValidationPolicy`. |
| `features.py` | Log-mel, LFCC, MFCC and linear spectrogram, each with a recorded config. |
| `degradation.py` | Simulated G.711 μ-law telephony channel, byte-identical to ffmpeg. |
| `visualize.py` | Waveform and spectrogram figures. |

**Design decisions:**
- No implicit processing (normalisation, trimming, DC removal, pre-emphasis), because spoofing artefacts can live in silence, level and high frequencies.
- Down-sampling to 16 kHz necessarily removes content above 8 kHz. This is recorded per sample.
- Streaming and offline windowing are tested to produce identical windows, so offline evaluation is representative of live behaviour.

## 3. Data layer [built]

- `research/datasets/schema.py`: the `MetadataRecord` standard schema (14 required fields plus `extra`), with validation and split-overlap checks.
- Dataset adapters map native protocols to manifests (CSV). The ASVspoof 5 adapter is built.
- Raw audio lives under `$TRUSTVOICE_DATA_ROOT`, outside Git. Manifests use relative paths.

## 4. Service layer

**Built (Week 2 prototype, `backend/`):** `GET /api/v1/health`, `POST /api/v1/analyze` (file
upload, optional consented reference clips), `WS /api/v1/stream` (live analysis) and a mobile
test page at `/` with a live check. Stateless: uploads
live in a temp directory deleted after each request; nothing is stored. The route handler only
validates and delegates to `services/analysis.py`, which calls `research/inference/analyze.py`.
Container: `Dockerfile` (see `docs/deployment.md`).

**Live analysis** (`research/inference/streaming.py`, `WS /api/v1/stream`). The client sends
`{"type": "start", "sample_rate": N}`, then binary frames of little-endian float32 mono samples
(at most 1 MB each), then `{"type": "stop"}`. The server answers `ready`, then one `update` per
scored window (a 4.04 s window every 2 s of audio), then `final` and closes. Every update uses
the **mean of the last 5 window scores** (about 12 s of audio) → calibrated LLR → vote →
verdict, where file analysis uses the median of all windows. The recent mean catches a cloned
voice taking over mid-call far more often than a running median, at the same accuracy on
pure recordings (`docs/fusion_spec.md` §5). Each update names its rule in `aggregation`. At
stop, the leftover tail is scored as in `analysis_windows`, so the live windows equal the file
windows for the same 16 kHz audio (tested); the final verdict is the recent-mean rule on them,
which for recordings longer than about 12 s can differ from the file verdict. Other sample rates are resampled one window at a
time, which can differ slightly from resampling a whole file. Audio is held in memory only for
the current window and dropped when the session ends. At most 4 concurrent streams, each capped
at `TRUSTVOICE_MAX_DURATION_S`. The forgetting-factor accumulator of `docs/fusion_spec.md` §5
was compared and did not beat the recent mean.

**Planned:**

- **API endpoints:**
  - `POST /api/v1/calls`, `/voice/enroll`, `/voice/verify`, `/analyze`
  - `GET /calls/{id}/risk`, `/alerts`, `/health`
  - `WS /api/v1/stream/{call_id}` (per-call streams with stored risk events)
- **Storage:** PostgreSQL holds tenants, calls, risk events, encrypted speaker embeddings and audit logs. Redis holds stream state, rate limits and pub/sub to dashboards.
- **Privacy:** consent-gated enrollment, raw audio not retained by default, retention controls, secure deletion, Twilio signature validation.

## 5. Risk output (planned)

The outcomes are *likely human*, *likely synthetic*, *speaker mismatch*, *suspicious manipulation* and *inconclusive*.

Speaker similarity is never treated as evidence of human origin, because a successful clone resembles its target. Nobody is labelled fraudulent automatically.
