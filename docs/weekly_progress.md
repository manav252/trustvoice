# TrustVoice — Weekly Progress Log

Entries record what was **executed and verified**, not just what was planned.

---

## Week 1 — Research foundation

### Day 1 — Environment and repository setup (2026-12-05) ✅

**Hardware (development container)**

| Item | Value |
|---|---|
| OS | Ubuntu 24.04.5 LTS (KVM VM), kernel 6.18 |
| CPU | Intel Xeon @ 2.10 GHz, 4 cores (AVX-512, AMX available) |
| RAM | 15 GiB, no swap |
| GPU | **None.** `nvidia-smi` absent, `torch.cuda.is_available() == False` |
| Disk | 252 GB volume, ~56 GB free after install (venv is 4.5 GB) |
| Tools | git 2.43, ffmpeg, docker, Node 22.23.5, uv 0.11.32 |

This is an ephemeral cloud container. Anything not committed and pushed is lost when the session ends.

**Environment**

- Python 3.11.18 (system `/usr/bin/python3.11`) in `.venv` created with uv.
- Direct dependencies pinned in `requirements.txt`. The full transitive lock (102 packages) is in `requirements.lock.txt`.

| Package | Version |
|---|---|
| torch / torchaudio | 2.11.0+cu130 / 2.11.0+cu130 (CPU in use) |
| numpy / scipy | 2.4.6 / 1.17.1 |
| scikit-learn | 1.9.1 |
| librosa | 0.11.0 (resolver picked this over 1.0.1) |
| soundfile / libsndfile | 0.14.0 / 1.2.2 |
| transformers | 5.26.0 |
| speechbrain | 1.1.2 |
| huggingface-hub | 2.6.0 |
| pandas / matplotlib / pyyaml | 3.1.2 / 3.11.2 / 6.0.4 |
| pytest / ruff | 9.2.0 / 0.17.6 |

**Verification (executed):** `python scripts/check_environment.py` → `status ok`

- tensor ops and autograd OK. 10× 1024² matmul takes 0.20 s on CPU.
- 44.1 kHz stereo FLAC write/read round-trip, mono down-mix and resample to 16 kHz: the spectral peak stays at exactly 440.0 Hz.
- 80-band mel spectrogram and librosa MFCC OK.
- The SpeechBrain inference API imports. The ECAPA model was not downloaded yet; that is Day 5.
- `pytest`: 2 passed. `ruff check` and `ruff format --check`: clean.

**Issues encountered and resolutions**

1. **`download.pytorch.org` is blocked** by the container's network policy (proxy tunnel refused). torch was installed from PyPI instead, which bundles the CUDA 13 runtime (~4 GB, unused on CPU).
2. **torch/torchaudio ABI mismatch.** The first attempt used `torch==2.11.0` with `torchaudio==2.11.1`. `libtorchaudio.so` failed to load with `undefined symbol: torch_exception_get_what_without_backtrace`. torch 2.11.1 does not exist, so torchaudio was downgraded to 2.11.0. A test now asserts the versions match.
3. **`torchaudio.load` requires TorchCodec** in this release. **Decision:** use `soundfile` for I/O, which supports WAV and FLAC (ASVspoof uses FLAC), and use torchaudio only for DSP. Compressed formats (MP3, Opus, μ-law telephony) will be decoded via ffmpeg or explicit codecs when needed.
4. **Network reachability for upcoming days:**
   - huggingface.co: reachable (needed for SpeechBrain ECAPA on Day 5).
   - GitHub over git: reachable (AASIST clone tested on Day 4).
   - **zenodo.org and www.asvspoof.org: blocked.** ASVspoof 5 is distributed through Zenodo, so Day 2 needs those hosts allowed, or the data placed in `TRUSTVOICE_DATA_ROOT` by another route.

**Decisions**

- Added `scripts/` and top-level `tests/`, which were not in the original structure, for repo-level tooling and smoke tests.
- Directories without code contain only `.gitkeep`. No stub modules were written.
- `LICENSE` records that no licence has been selected. **The project owner needs to choose one.**

**Commands used**

```bash
mkdir -p /home/user/trustvoice && cd /home/user/trustvoice && git init -b main
uv venv --python /usr/bin/python3.11 .venv && source .venv/bin/activate
uv pip install "torch==2.11.0" "torchaudio==2.11.0"
uv pip install numpy scipy scikit-learn librosa soundfile transformers speechbrain \
    huggingface_hub pandas pyyaml matplotlib pytest ruff
uv pip freeze > requirements.lock.txt
python scripts/check_environment.py
pytest
ruff check scripts tests && ruff format --check scripts tests
```

### Day 2 — ASVspoof 5 protocols, metadata schema, dataset licences (2026-12-05) ✅

**Network.** `zenodo.org` and `www.asvspoof.org` were added to the environment allowlist. arXiv, the In-the-Wild site, VoxCeleb and Common Voice were still unreachable (DNS resolution failed for each).

**ASVspoof 5 (Zenodo 10.5281/zenodo.14498691, v0.1).** The full release is 142.3 GB, which exceeds the ~56 GB free here. Only `README.txt`, `LICENSE.txt` and `ASVspoof5_protocols.tar.gz` were downloaded to `/home/user/data/ASVspoof5` (outside the repo). The archive md5 matches Zenodo, and every protocol file md5 matches the README.

**Implemented**
- `research/datasets/schema.py`: the `MetadataRecord` standard schema, with validation, CSV row (de)serialisation and split-overlap (leakage) checks.
- `research/datasets/asvspoof5.py`: the track-1 parser (enforces the format consistency rules seen in the real data), a codec-config mapping, and track-2 enrollment and trial parsers.
- `research/datasets/manifest.py`: manifest read/write and a summary.
- `scripts/build_asvspoof5_manifest.py`: verifies md5s and row counts, writes the manifests, and writes `datasets/metadata/asvspoof5_summary.json`.
- `docs/dataset_protocol.md`: dataset status table, verified protocol facts and experimental implications.
- `tests/test_asvspoof5.py`: 23 tests on synthetic fixtures (invented IDs) plus 3 opt-in tests on the real protocols.

**Verified results (executed)**
- All 1,004,081 track-1 rows parse with 0 errors (44 s), and the counts match the README exactly.
- train, dev and eval are speaker-disjoint and generator-disjoint (A01–08 / A09–16 / A17–32).
- `pytest` with the real protocols: 30 passed. `ruff`: clean.

**Findings that affect later work** (details in `dataset_protocol.md` §3)
1. The README has errors (column count, file names). The parser follows the shipped files.
2. Codec and channel conditions exist **only in eval**. Codec robustness is fully out-of-domain, and quality-conditioned calibration needs our own degraded dev copy.
3. Eval coded files are copies of other eval files (`codec_seed`). Any eval subset must group by seed.
4. Neither `language` nor `attack_type` (TTS/VC) is in the protocol. Both are left null until confirmed from the database paper.
5. No verified dataset provides **Hindi spoofed speech**. This is a real gap for the multilingual objective.

**Licences:** verified for ASVspoof 5, ASVspoof 2019 (record metadata), WaveFake (CC BY-SA 4.0) and IndicVoices (CC BY 4.0 card, gated). In-the-Wild, Common Voice and VoxCeleb are **UNVERIFIED**.

**Commands used**
```bash
curl -s https://zenodo.org/api/records/14498691            # record + file list + md5s
curl -L -o ASVspoof5_protocols.tar.gz https://zenodo.org/api/records/14498691/files/ASVspoof5_protocols.tar.gz/content
md5sum *; tar -xzf ASVspoof5_protocols.tar.gz -C protocols
python scripts/build_asvspoof5_manifest.py --protocol-dir /home/user/data/ASVspoof5/protocols
TRUSTVOICE_ASVSPOOF5_PROTOCOLS=/home/user/data/ASVspoof5/protocols pytest -q
```

### Day 3 — planned (awaiting approval)

- Audio loader (soundfile), sample-rate inspection, mono conversion, resampling, segmentation and overlapping windows, signal-quality analysis, and validation, with tests for empty, corrupt, silent, stereo, varied-rate, short, long and clipped audio.
- Waveform and spectrogram visualisation. Real ASVspoof audio needs at least part of the dev set downloaded (see the storage decision).
