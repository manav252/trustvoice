# TrustVoice

TrustVoice is a research project with a production track. It aims to detect AI-generated speech, voice cloning and impersonation in real time.

**Working research title:** *Adaptive Real-Time Voice Authenticity and Impersonation Detection Framework Using Multi-Branch Feature Fusion and Temporal Evidence Aggregation.*

> **Status: Week 1, Day 1 (environment and repository setup).**
> There are no models, datasets, results or product features yet. Nothing in this repository should be read as a performance claim until it appears in `experiments/` with a reproducible configuration.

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
scripts/       utility scripts (environment check)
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
```

### Dependency notes

- `torch` and `torchaudio` must be an **exactly matched** pair (2.11.0 / 2.11.0). `torchaudio==2.11.1` fails to load against `torch==2.11.0`.
- Audio I/O uses **soundfile (libsndfile)** rather than `torchaudio.load`, which now requires TorchCodec. torchaudio is still used for DSP (resampling, spectrograms).
- Backend and frontend dependencies will be added when those phases begin.

## Data and privacy rules

- Raw datasets, voice samples, call audio, checkpoints and secrets are **never** committed (see `.gitignore`).
- Dataset access, licences and permitted use go in `docs/dataset_protocol.md` before any data is used.
- Voice enrollment is consent-based. Raw call audio is not retained by default.

## Progress

See [`docs/weekly_progress.md`](docs/weekly_progress.md).

## Licence

Not yet selected (see `LICENSE`). Third-party code and models keep their own licences.
