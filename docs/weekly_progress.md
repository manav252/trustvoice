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

### Day 3 — Audio pipeline and ASVspoof 5 dev audio audit (2026-12-05) ✅

**Data.** ASVspoof 5 dev set downloaded from Zenodo:
- `flac_D_aa/ab/ac.tar`, 20 GB.
- The first streaming attempt failed with a connection reset at 4.7 GB. It was replaced by a resumable download (`curl -C -`), with each `.tar` MD5-checked before extraction.
- All 3 MD5s match the README (`df0be449…`, `1e8cd685…`, `5e0031f0…`).
- 142,134 files extracted (140,950 track-1 + 1,184 enrollment), matching the README exactly.
- The verified `.tar` files were then deleted, with approval, to free disk.

**Implemented** (`research/preprocessing/`)
- `audio_io.py`: soundfile loader with original-property preservation and a processing log.
- **WAV truncation detection.** libsndfile silently loads a truncated WAV with the missing part dropped, so RIFF headers are now checked and truncated files are rejected by default.
- `transforms.py`: mono down-mix and pinned sinc resampling.
- `segmentation.py`: offline windowing plus a `StreamingWindower` that produces identical windows.
- `quality.py`, `validation.py`: quality report and typed errors and warnings.
- `features.py`: log-mel, LFCC, MFCC and spectrogram.
- `degradation.py`: G.711 μ-law telephony simulation, byte-identical to ffmpeg's `pcm_mulaw` encode and decode over all 65,536 inputs. The classic `g711.c` encoder differs from ffmpeg on 512 of them.
- `visualize.py`, `scripts/audit_audio.py`, `scripts/visualize_samples.py`.
- Tests: 82 passed + 3 opt-in real-protocol tests. They cover empty, corrupted, truncated, silent, stereo, mixed sample rates, short, long (10 min, streamed), clipped, and streaming/offline equivalence.

**Audit of all 140,950 dev files** (`datasets/metadata/asvspoof5_dev_audio_audit.json`)
- 0 missing files, 0 header errors. 100% are 16 kHz, mono, FLAC/PCM_16, which confirms the README's declared rate and lets `channel_count = 1` count as verified.
- The 1,184 enrollment files are also all 16 kHz mono FLAC, 10.0–20.0 s long.
- **Duration:** median about 7.0 s for both classes, but the short tail is uneven:

| | < 0.5 s | < 1 s | < 4 s | min |
|---|---|---|---|---|
| bona fide (31,334) | 3 | 3 | 188 (0.6%) | 0.08 s |
| spoof (109,616) | 17 | 112 | 1,644 (1.5%) | 0.06 s |

- **Seeded validation sample** (seed 1234, 2,000 files: 467 bona fide, 1,533 spoof): 0 decode errors and 0 issues at the default policy. Clipping is effectively absent (p95 clipped ratio 0).
- **Silence ratio** (median, sample): bona fide 14.2% vs spoof 8.5%. This is descriptive only, but it marks a possible **shortcut** that later experiments must control for, for example by evaluating with leading and trailing silence trimmed as an ablation.

**Figures:** `docs/figures/asvspoof5_dev/` holds 2 bona fide clips plus one spoof each from A10, A13, A15 and A16 (seed 1234). Regeneration was checked to be reproducible: same samples, identical numbers, byte-identical PNGs.

**Findings and corrections**
1. A truncated WAV loads silently in libsndfile. This is now detected.
2. ffmpeg's μ-law encoder is not the `g711.c` truncating encoder, as I had first stated. It rounds to the nearest level.
3. **Limitation of `bandwidth_hz` (99%-energy bandwidth).** On real speech it tracks spectral tilt, not band edges. Example: spoof A10 in the figures has visible energy up to ~7.7 kHz with a hard edge, yet a BW99 of 3,226 Hz. It still separates 8 kHz telephony audio from wideband audio in tests, but a proper spectral-edge measure is needed before it is used as a quality feature.
4. Very short clips (min 0.06 s) exist and lean towards spoofs. The Day 4 loader must handle them exactly as the official AASIST code does, which tiles or pads to 64,600 samples, and that handling must be stated.

**Commands used**
```bash
curl -L -C - --retry 5 -o tars/flac_D_xx.tar https://zenodo.org/api/records/14498691/files/flac_D_xx.tar/content
md5sum tars/flac_D_xx.tar && tar -xf tars/flac_D_xx.tar
python scripts/audit_audio.py --manifest datasets/manifests/asvspoof5/dev.csv \
    --data-root /home/user/data/ASVspoof5 --validate-sample 2000 --seed 1234 \
    --out datasets/metadata/asvspoof5_dev_audio_audit.json
python scripts/visualize_samples.py --manifest datasets/manifests/asvspoof5/dev.csv \
    --data-root /home/user/data/ASVspoof5 --out-dir docs/figures/asvspoof5_dev --seed 1234
pytest -q && ruff check .
```

### Day 4 — AASIST baseline ✅

All numbers below are from command output; result files are in `experiments/baseline/aasist_pretrained/`.

**1. Reproduction: official pretrained AASIST on ASVspoof 2019 LA eval (in-domain)**

| | Reproduced (CPU) | Published |
|---|---|---|
| EER | **0.8295 %** | 0.83 % |
| min t-DCF | **0.02753** | 0.0275 |

- All 71,237 trials (7,355 bona fide, 63,882 spoof). LA.zip MD5 matched Zenodo (`30c98f11…`).
- Scored with the official model, `pad(64600)` and `evaluation.calculate_tDCF_EER` at commit `a04c986`. Our own `compute_eer` gives the same 0.8295 %.
- **Gap: none at the reported precision.** The deviations (CPU instead of GPU, the `np.float` alias, batch 8 instead of 24) do not move the result. Scores vary by at most 2.4e-6 with batch size.
- Per attack, EER ranges from 0.00 % (A09) to 2.61 % (A18). A17 at 1.26 % is the only other attack above 1 %.

**2. Cross-dataset: same model on ASVspoof 5 dev (seeded 10 % subset)**

- 14,093 trials (3,133 bona fide, 10,960 spoof), stratified by label and attack, seed 1234. The id list is committed.
- **EER 38.43 %.** Per attack: A09 38.9, A10 39.1, **A11 54.5**, A12 11.7, A13 27.2, A14 13.9, **A15 58.5**, A16 40.7 (%).
- For A11 and A15 the EER is above 50 %: the model scores those spoofs as more bona fide than real speech.
- The full dev set (140,950 trials) was not scored. It would take about 10 h on this CPU, and is optional.

**3. CPU inference time per window (batch 1, forward only)**

Hardware: 4-core Xeon, no GPU, torch 2.11.0. Measured with 10 warm-up runs and 100 timed runs.

| threads | 1 s window | 2 s window | 4.04 s window |
|---|---|---|---|
| 4 | p50 57 ms, p95 73 ms | p50 120 ms, p95 154 ms | p50 248 ms, p95 293 ms |
| 1 | p50 128 ms, p95 153 ms | p50 262 ms, p95 305 ms | p50 683 ms, p95 757 ms |

- Real-time factor on a 4.04 s window: about 0.06 at 4 threads, 0.17 at 1 thread.
- Bulk scoring throughput with 4 processes × 1 thread was about 3.8–4 utterances/s. Full LA eval took about 5 h.

**4. μ-law simulation: clean vs 8 kHz μ-law round trip (same 7,119 LA eval trials)**

*Simulation, not real call audio:* resample to 8 kHz, G.711 μ-law encode/decode (ffmpeg-identical), resample back to 16 kHz.

| | EER | EER threshold |
|---|---|---|
| clean | 0.95 % | 1.18 |
| μ-law 8 kHz (simulated) | 1.08 % | −0.27 |

- Subset: 736 bona fide, 6,383 spoof, stratified by attack, seed 1234.
- The EER barely changes: +0.13 pp, about one bona fide trial at this subset size.
- **But the scores shift down by 0.84 on average (bona fide −0.92, spoof −0.83), so a fixed threshold breaks.** At the clean full-set EER threshold (1.494), μ-law audio gives FRR 2.99 % and FAR 0.23 %.
- Conclusion: the model's ranking survives this codec, but its calibration does not. Thresholds must be set on telephony-like audio.

**Issues met**
- At batch 24 each scoring process peaks at about 5 GB of RAM, so 4 parallel processes ran out of memory. Batch 8 fixed it.
- The batch-24 timing outputs were set aside, not used.

**Commands used**
```bash
bash scripts/fetch_aasist.sh
python scripts/time_aasist.py --out experiments/baseline/aasist_pretrained/cpu_latency.json
# x4 shards (i = 0..3), then merge + evaluate
python scripts/score_aasist.py --dataset asvspoof2019_la_eval --data-root $DATA/ASVspoof2019 \
    --out experiments/baseline/aasist_pretrained/asvspoof2019_la_eval/scores.shard$i.txt \
    --threads 1 --batch-size 8 --num-shards 4 --shard-index $i
python scripts/merge_scores.py --expected 71237 --out .../scores.txt .../scores.shard{0,1,2,3}.txt
python scripts/evaluate_scores.py --scores .../scores.txt --out .../results.json \
    --asv-scores $DATA/ASVspoof2019/LA/ASVspoof2019_LA_asv_scores/ASVspoof2019.LA.asv.eval.gi.trl.scores.txt
# mu-law: same with --degrade mulaw --subset-ids .../asvspoof2019_la_eval_subset10_seed1234.txt, then
python scripts/evaluate_scores.py --scores <clean scores.txt> --compare <mulaw scores.txt> --names clean mulaw_8k_sim --out ...
```

### Day 5 — RawNet2, ECAPA-TDNN, speaker similarity, analysis CLI

**Models set up** (official code at pinned commits, weights hash-checked; nothing copied into the repo)

| Model | Source / licence | Trained on | Params | CPU, 4.04 s window, 4 threads, batch 1 |
|---|---|---|---|---|
| AASIST | clovaai/aasist `a04c986`, MIT | ASVspoof 2019 LA train | 297,866 | p50 248 ms |
| RawNet2 (DF) | asvspoof-challenge/2021 `9b33f5e`, MIT; weights from asvspoof.org | ASVspoof 2019 LA train (per README) | 17,621,410 | p50 66 ms (median of 20, quick check) |
| ECAPA-TDNN | speechbrain/spkrec-ecapa-voxceleb `0f99f2d`, Apache-2.0 | VoxCeleb1+2 (per model card; card EER 0.80 %) | 20,767,552 | 15 s clip in ~2.4 s while other jobs ran |

- RawNet2's weights have no published checksum; the sha256 recorded at download is pinned in `rawnet2.py`.
- Hugging Face's Xet storage host is blocked here; `HF_HUB_DISABLE_XET=1` downloads over plain HTTPS.

**RawNet2 on the same seeded subsets as AASIST**

| Subset | AASIST EER | RawNet2 EER |
|---|---|---|
| ASVspoof 2019 LA eval, 7,119 trials (in-domain) | 0.95 % | 4.60 % (A17 9.1 %, A18 14.0 %) |
| ASVspoof 5 dev, 14,093 trials (cross-dataset) | 38.43 % | 34.54 % (A14 6.9 % … A11 46.6 %) |

**Speaker similarity: ECAPA-TDNN on ASVspoof 5 Track 2 dev** (100 seeded speakers of 361 eligible; 1,000 target, 1,000 non-target, 1,000 spoof trials; cosine to the mean of normalised enrollment embeddings)

- SV-EER (target vs non-target) **2.2 %**; target vs spoof EER **14.9 %**; min a-DCF (ASV only) **0.309**.
- At the SV-EER threshold, **53.8 % of spoofs are accepted** as the claimed speaker: A09 97.8, A10 95.4, A12 97.7, A15 65.5, A16 60.2, A11 4.3, A13 0.0, A14 0.8 (%).
- The detectors and the speaker model fail on different attacks (e.g. A12: AASIST 11.7 % EER but 97.7 % accepted by ECAPA; A11: AASIST 54.5 % EER but 4.3 % accepted). Early evidence for fusion.

**Engineering**
- Cold file reads on this disk take ~180 ms (decode < 1 ms). `score_aasist.py` now prefetches the next batch in threads: RawNet2 3 -> 10.4 utt/s, AASIST 2.8 -> 3.8 utt/s; AASIST scores unchanged (max diff 4.8e-7).
- `scripts/analyze_file.py` (+ `research/inference/analyze.py`): try the baselines on your own WAV/FLAC/MP3: per-window AASIST and RawNet2 scores, a verdict (both above threshold = likely genuine, both below = likely synthetic, else inconclusive) and an optional ECAPA check against reference clips. Prints its caveats every time. Found and fixed during testing: a short leftover tail tiled to 4 s was scored as fake, so the last window now ends at the file end.
- Speaker embeddings are biometric data derived from dataset audio and are kept out of git.

### Day 6 — Metrics, calibration, splits, configs

- **Official ASVspoof 5 metrics** (`research/evaluation/asvspoof5_metrics.py`): minDCF, actDCF, Cllr (Track 1) and min a-DCF (Track 2), imported unmodified from the organisers' evaluation package at `fe23d30` (the package has no licence file, so no code is copied).
- **Calibration** (`research/evaluation/calibration.py`): prior-weighted logistic calibration (scores -> LLR), Cllr, min Cllr via PAV. Tested on synthetic data with a known LLR.
- **Splits** (`research/datasets/splits.py`, `scripts/make_splits.py`): the two committed 10 % subsets regenerate byte for byte; new speaker-disjoint ASVspoof 5 dev split into `dev_calibration` (392 speakers) and `dev_report` (393), both containing all attacks A09–A16 (so `dev_report` is speaker-unseen, not attack-unseen).
- **Configs** (`research/configs/*.yaml`, `scripts/run_experiment.py`): one config per reported run; re-running all of them reproduced every score file byte for byte (scoring resumed with 0 left).
- **ASVspoof 5 AASIST baseline found**: the organisers' repo ships an AASIST trained on ASVspoof 5 train (MIT; README: 15.2 % EER on dev). Added as variant `AASIST-ASVspoof5`; scoring the same subsets is running.

Official metrics on raw scores (minDCF does not depend on calibration; Cllr/actDCF do):

| Run | EER | minDCF | min Cllr | Cllr (raw) |
|---|---|---|---|---|
| AASIST, 2019 LA eval (full) | 0.83 % | 0.024 | 0.039 | 0.092 |
| AASIST, ASVspoof 5 dev subset | 38.43 % | 0.875 | 0.916 | 1.410 |
| RawNet2, 2019 LA eval subset | 4.60 % | 0.104 | 0.169 | 0.620 |
| RawNet2, ASVspoof 5 dev subset | 34.54 % | 0.828 | 0.883 | 5.569 |

### Day 7 — ASVspoof 5 baseline, calibration and fusion probe, Week 2 prototype

**The organisers' ASVspoof 5 AASIST** (`AASIST-ASVspoof5`, trained on ASVspoof 5 train), same seeded subsets as the other baselines:

| Subset | EER | minDCF | min Cllr |
|---|---|---|---|
| ASVspoof 5 dev, 14,093 trials | **15.12 %** (README, full dev: 15.2 %) | 0.313 | 0.490 |

Per attack (EER, each attack vs all bona fide): A14 1.1, A11 3.6, A09 4.5, A10 4.9, A13 9.9, A15 10.1, A16 12.7, **A12 73.6 %**. A12 is ranked *more* bona fide than real speech. This is the attack ECAPA also accepts 97.7 % of the time (Day 5), so neither branch covers it.

**Calibration and fusion probe** (`scripts/run_probe.sh` → `experiments/fusion/asvspoof5_dev_probe/results.json`). Fitted on the 6,921 subset trials from `dev_calibration` speakers and reported on the 7,172 from `dev_report` speakers (1,546 bona fide, 5,626 spoof). Official metrics:

| System (report half) | minDCF | EER | Cllr | min Cllr | actDCF |
|---|---|---|---|---|---|
| AASIST-ASVspoof5, calibrated | **0.306** | 15.6 % | 0.628 | 0.481 | **0.316** |
| RawNet2 (2021), calibrated | 0.831 | 34.3 % | 0.926 | 0.878 | 1.000 |
| AASIST (2019), calibrated | 0.901 | 39.1 % | 0.938 | 0.924 | 0.925 |
| F1 fusion AASIST-ASVspoof5 + RawNet2 | 0.313 | 16.4 % | 0.586 | 0.487 | 0.318 |
| F1 fusion of all three | 0.374 | 17.0 % | 0.532 | 0.509 | 0.385 |

- **Calibration fixes the operating point.** Raw AASIST-ASVspoof5 logits treated as LLRs give actDCF 0.974 and Cllr 3.39 on the full subset. A two-parameter map fitted on other speakers brings actDCF to 0.316, within 0.01 of the minDCF.
- **The 2021 detectors add nothing usable.** Fusing them lowers Cllr slightly but does not improve minDCF (speaker-level bootstrap over 370 report speakers: F1 with RawNet2 − alone = +0.007, 95 % CI [−0.013, +0.024]). Adding the 2019 AASIST as well is clearly worse (+0.068, CI [+0.039, +0.094]). AASIST-ASVspoof5 calibrated: minDCF 0.306, CI [0.278, 0.333]. Fusion F2/F3 must therefore wait for a second *ASVspoof 5-trained* branch; it cannot reuse these.
- **Three-way verdict for the prototype** (`verdict_band`). "Likely genuine" requires an LLR above the value 5 % of calibration spoofs exceed. "Likely synthetic" requires an LLR below the value 5 % of calibration bona fide fall under. On `dev_report`:

| | likely genuine | inconclusive | likely synthetic |
|---|---|---|---|
| bona fide | 8.7 % | 87.5 % | 3.8 % |
| spoof | 5.2 % | 19.1 % | 75.7 % |

  Both 5 % targets held on unseen speakers (5.2 % and 3.8 %). The detector is useful for flagging fakes, but at this strictness it almost never confirms a real voice.

**Cross-dataset, the other way round.** AASIST-ASVspoof5 on the 2019 LA eval subset (7,119 trials) gets **33.7 % EER**, minDCF 0.619. The 2019-trained AASIST gets 0.95 % on the same trials. The worst attacks are A16–A19 at 54–60 %, i.e. ranked as more genuine than real speech. Neither model transfers across datasets in either direction (38.4 % one way, 33.7 % the other). For the spoof branch this means training on more than one corpus and evaluating on an unseen one; ASVspoof 5 alone is not enough.

**Spoofing-aware speaker verification (SASV)**: ECAPA cosine with AASIST-ASVspoof5 (calibrated on Track 1 `dev_calibration`), on the 100-speaker Track 2 subset. Split by enrollment speaker: 430 trials per class for calibration, 570 for reporting. Official a-DCF cost model (Ptrg 0.9, Pnon 0.05, Pspf 0.05).

| System (report half) | min a-DCF | a-DCF at calibration-fitted threshold(s) | spoofs accepted | targets rejected |
|---|---|---|---|---|
| ECAPA only | 0.302 | 0.353 | 8.1 % | 26.3 % |
| C0 product rule | 0.298 | 0.310 | 18.1 % | 9.8 % |
| C1 two thresholds | n/a (no single score) | **0.290** | 19.0 % | 7.7 % |

- **Not significant.** A speaker-level bootstrap (1,000 resamples of the 57 report-half enrollment speakers, thresholds fixed) gives C1 − ASV-only = −0.063, 95 % CI [−0.140, +0.006], and C0 − ASV-only = −0.043, CI [−0.128, +0.030]. Both intervals include 0. The SASV fusion gain is **not established** on this subset; it needs the full Track 2 trial list.
- Under this cost model a missed target costs most, so every fitted operating point accepts many spoofs: 18–19 % even with the CM in the loop. A product that must reject clones needs a different cost setting, chosen on purpose, not this default.
- The CM threshold C1 picked (raw 5.43) is far below the Track 1 EER threshold (7.48). With the default costs the CM is used only to veto the most obvious fakes.

**Prototype switched to the calibrated detector.** `scripts/analyze_file.py`, `POST /api/v1/analyze` and the test page now default to `aasist5` with the LLR map and verdict band above. Responses carry `file_llr` and a per-detector `vote`, and the caveats quote the measured verdict rates. The 2019 detectors remain available with `--detectors` / `TRUSTVOICE_DETECTORS`.

**Training path for the spoof branch.** `research/training/finetune_cm.py` follows the official ASVspoof 5 recipe (weighted CE, Adam 1e-4, cosine schedule, random 4 s crops). It adds optional simulated telephony, gain and white-noise augmentation, labelled as ours. It validates on `dev_calibration` only and is resumable to the batch: `last.pt` holds model, optimiser, scheduler, RNG and file-list hash. `research/notebooks/finetune_cm_kaggle_colab.ipynb` streams the chosen Zenodo tar parts with MD5 checks and runs it on a Kaggle or Colab GPU. Status: tested on CPU with synthetic audio (train, checkpoint, resume, validate); **not yet run on a GPU or on real training data**.

**Checks:** 134 tests pass (3 need the protocol env var). `scripts/smoke_test.py` passes all steps, including the score regression for all three detectors (max diff ≤ 1.9e-6 against committed scores).

## Week 2 — Prototype and training path

Started early, alongside Days 5–7; everything below is committed.

- **API** (`backend/`): FastAPI `GET /api/v1/health`, `POST /api/v1/analyze`. Limits on size, length and references; ffmpeg fallback for formats libsndfile cannot read. Reference clips only with `consent=true`. Uploads are deleted after every request and nothing is stored. 7 API tests, one of which runs the real models end to end.
- **Mobile test page** at `/`: records unprocessed audio in the browser (echo cancellation, noise suppression and AGC off) as WAV, or uploads a file. Shows the verdict, per-window scores and caveats.
- **Container and deployment guide** (`Dockerfile`, `requirements-serve.txt`, `docs/deployment.md`): CPU image with weights fetched and hash-checked at build time, offline at runtime. Not yet built: there is no Docker daemon here. A from-scratch build simulation passed, and it caught one bug, fixed: ECAPA had tried to reach the Hub without an HF cache.
- **Calibrated default detector and fine-tuning path:** see Day 7.
- **Live analysis** (`research/inference/streaming.py`, `WS /api/v1/stream`, live check on the test page): the browser streams raw microphone samples. The verdict appears after 4 s, updates every 2 s and is final at Stop. It uses the same windows and decision rule as file analysis; tests check that the final live verdict equals the file verdict. Checked end to end in headless Chromium with a fake microphone playing a dev-set bona fide clip: updates at 4.1, 6.1 and 8.1 s, then a final result (inconclusive) after 10 s. That check found a missing dependency, fixed: uvicorn needs `websockets` to accept WebSocket connections, and the FastAPI test client does not.

- **Phone-audio baseline (the "before" number for fine-tuning).** Same 14,093-trial ASVspoof 5 dev subset, after a simulated 8 kHz G.711 μ-law round trip (*simulation, not real call audio*). Results are in `experiments/baseline/aasist_asvspoof5_pretrained/asvspoof5_dev_mulaw_subset10/` and `experiments/fusion/asvspoof5_dev_mulaw_probe/`.

  | AASIST-ASVspoof5 | clean | μ-law 8 kHz (sim.) |
  |---|---|---|
  | EER, full subset (raw) | 15.1 % | 22.7 % |
  | minDCF, full subset (raw) | 0.313 | 0.523 |
  | minDCF, `dev_report`, calibrated in-condition [95 % CI] | 0.306 [0.278, 0.333] | 0.508 [0.470, 0.537] |
  | genuine called "likely synthetic" with the app's clean calibration | 3.8 % | 23.8 % |
  | spoofs called "likely synthetic" with the app's clean calibration | 75.7 % | 77.7 % |

  - Bona fide scores drop more than spoof scores (mean shift −2.35 vs −0.45), so on phone audio real voices are pushed towards the "fake" side.
  - Attacks hit hardest: A16 12.7 → 30.1 % EER, A15 10.1 → 23.8 %, A11 3.6 → 15.6 %. A12 stays at about 73 % in both conditions.
  - The CIs do not overlap: the degradation is real, not sampling noise. The app's caveat now quotes the 23.8 % figure.
  - The fine-tuning run is meant to close this gap. `scripts/eval_finetuned.py` reports the fine-tuned model against these exact numbers.

- **Phone-band routing (stopgap until fine-tuning).** `high_band_db` (4.5–7.5 kHz vs 0.3–3.4 kHz power density, median over windows) decides whether a recording gets the clean calibration or the one fitted on simulated phone audio. The threshold, −31.55 dB, is chosen on `dev_calibration` speakers only (minimum routing errors; the conditions overlap slightly, because some clean ASVspoof 5 recordings are themselves band-limited). The same rule runs in file and live analysis. Results on `dev_report` (`experiments/fusion/asvspoof5_dev_bandwidth_routing/`, `scripts/bandwidth_routing.py`):

  | condition, system | genuine → "synthetic" | spoof → "synthetic" | spoof → "genuine" | actDCF |
  |---|---|---|---|---|
  | clean, clean calibration only | 3.82 % | 75.68 % | 5.23 % | 0.316 |
  | clean, routed | 3.69 % | 75.04 % | 5.35 % | 0.318 |
  | μ-law (sim.), clean calibration only | 23.80 % | 77.68 % | 0.75 % | 0.663 |
  | μ-law (sim.), routed | 4.40 % | 52.15 % | 5.56 % | 0.535 |
  | μ-law (sim.), oracle (condition known) | 3.82 % | 51.90 % | 5.62 % | 0.525 |

  - Routing errors on `dev_report`: 142 of 7,172 clean files went to the phone calibration (2.0 %) and 75 of 7,172 μ-law files to the clean one (1.0 %). Routed results are within 0.6 points of the oracle.
  - **Trade-off, not a free gain:** five times fewer false alarms on real phone voices, but on phone audio a quarter of the spoofs move from "likely synthetic" to "inconclusive", and slightly more spoofs are called "likely genuine". The underlying detector is unchanged (minDCF 0.508 either way). Only fine-tuning can improve separation itself.
  - **Abuse case:** low-pass filtering a fake sends it to the phone calibration. There it is called "likely genuine" about as rarely as on clean audio (5.6 % vs 5.2 %), but is flagged "likely synthetic" less often.
  - Made the app default because actDCF, the cost at the actual decisions, improves on phone audio and is unchanged on clean audio. The phone caveat shown to users quotes the trade-off.

**Open, and needs the project owner:**
1. A public HTTPS deployment, needed for microphone recording on phones (e.g. Hugging Face Spaces). It publishes the service, so it needs an account decision.
2. A GPU fine-tuning run on Kaggle or Colab (the notebook needs a GitHub token secret for the private repo).
3. Project licence; verification of the remaining dataset licences; a source of Hindi synthetic speech.

**Next research steps:**
1. Fine-tune AASIST-ASVspoof5 with telephony augmentation and report on `dev_report` and simulated phone audio.
2. Add a second training corpus to reduce the cross-dataset collapse measured above.
3. Choose a cost setting for the product that reflects clone rejection, and refit the SASV operating point on it.

## Week 3 — Plan (set by the project owner, 2026-12-06)

**Status statement:** TrustVoice is a research-backed prototype, not yet a validated real-time voice authentication product. GPU training, real-call evaluation and deployment are the next major milestones.

1. **GPU execution:** run the fine-tuning notebook on Kaggle or Colab and establish the first TrustVoice-trained checkpoint (evaluate with `scripts/eval_finetuned.py`).
2. **Model improvement:** investigate why AASIST misses attack A12 (73.6 % EER clean, about 73 % on μ-law) and evaluate architectures that generalise better to unseen generators.
3. **Phone robustness:** test actual phone recordings, not just simulated 8 kHz μ-law and codec round trips.
4. **Multilingual coverage:** establish a verified Hindi genuine/synthetic speech dataset strategy.
5. **Deployment:** build the Docker image and deploy the API with HTTPS.
6. **Evaluation:** establish a held-out test protocol that measures false acceptance, false rejection, calibration and inconclusive rates.

**Progress on objective 2 (generalisation):** ASVspoof 2019 LA train can now be added as a second training corpus (`--train2019-*` in `finetune_cm.py`, `USE_LA2019` in the Kaggle notebook, off by default so the running job is unaffected). Without the flags the file list and its hash are unchanged (tested). Licences for the next candidates are verified and listed in `docs/dataset_protocol.md` §7; nothing beyond ASVspoof is downloaded yet.

**A12 analysis** (`scripts/a12_analysis.py`, `experiments/fusion/asvspoof5_dev_a12/results.json`; existing dev 10 % subset scores, no new scoring; `dev_report`, speaker-level 95 % intervals):

- **What fails:** the app's detector (aasist5) detects **0 %** of A12 and calls **40.5 %** of A12 "likely genuine". Its median raw A12 score (11.8) is above the median for real speech (9.5), so A12 is not a borderline case: it looks more genuine than genuine.
- **Not a subgroup or a trivial cue:** A12 EER is 67–76 % for each attacker adaptation tag (AC1 73.4, AC2 76.1, AC3 67.1) and for both genders (F 73.5, M 71.7). Duration and high-band level do not separate A12 from real speech (AUC 0.49 and 0.52).
- **Unseen attacks make the verdict band look better than it is:** if the calibration and band are fitted without A12 (a stand-in for a new generator), real speech gets 90 % "likely genuine" instead of 8.7 %, and **99.9 % of A12 is called "likely genuine"**. A band fitted on known attacks can be confidently wrong on a new one.
- **The 2019-trained detectors cover A12:** AASIST (ASVspoof 2019 LA) has A12 EER 12.9 % and detects 81.0 % [77.8, 84.2] of A12 in its own band, but is weak on the other attacks (25.5 % of all spoofs detected) and calls 8.4 % of real speech synthetic. RawNet2: A12 EER 28.9 %.
- **Weighted (logistic) fusion does not help:** on A12 the two AASIST scores are negatively correlated (r = −0.21). aasist5 + aasist detects 2.5 % of A12 when the fusion is fitted with A12, and 0.1 % when A12 is held out.
- **An "either detector" veto does help (exploratory):** "likely synthetic" if aasist5 says so, or if the 2019 AASIST is below its 1st percentile on calibration *real speech*. No spoof is used to place the veto, and aasist5's synthetic cut moves from 5 % to 4 %, so the calibration false-alarm budget stays 5 %. On `dev_report`:

| Rule | Real speech called synthetic | All spoofs detected | Spoofs called genuine | A12 detected |
|---|---|---|---|---|
| aasist5 alone (the app) | 3.82 % [2.51, 5.27] | 75.68 % [74.39, 76.84] | 5.23 % [4.49, 6.03] | 0.0 % |
| + 1 % veto | 4.92 % [3.37, 6.57] | 80.32 % [79.05, 81.64] | 2.29 % [1.81, 2.78] | 52.9 % [48.1, 57.9] |
| + 2 % veto | 5.89 % [4.27, 7.61] | 77.89 % [76.54, 79.19] | 1.48 % [1.11, 1.86] | 65.4 % [60.9, 69.9] |

  Caveats: the veto size was picked after seeing these `dev_report` results, the other attacks lose a few points of detection (A15 76 → 69 %, A16 68 → 62 % at 1 %), and real-speech false alarms on `dev_report` rise by about 1.1 points. It needs a second model per window, so live analysis would cost roughly twice the CPU. **Not adopted in the app.** Next: test it on attacks neither model nor rule has seen (ASVspoof 2019/2021 LA eval, In-the-Wild), and compare with the planned ASVspoof 5 + 2019 LA fine-tune (`USE_LA2019`), which addresses the same gap in a single model.
- **Cross-corpus check** (`scripts/veto_crosscorpus.py`, `experiments/fusion/asvspoof2019_la_eval_veto/results.json`): the same frozen raw thresholds on ASVspoof 2019 LA eval (7,119 trials both detectors scored, 67 speakers; nothing refitted). LA 2019 attack labels are a different set from ASVspoof 5's: LA "A12" is not ASVspoof 5 A12.

| Rule | Real speech called synthetic | All spoofs detected | Spoofs called genuine |
|---|---|---|---|
| aasist5 alone | 1.22 % [0.13, 2.81] | 34.72 % [32.72, 36.60] | 8.74 % [7.63, 9.85] |
| + 1 % veto | 0.95 % [0.00, 2.32] | 56.38 % [54.77, 57.94] | 4.39 % [3.75, 5.11] |

  The false-alarm budget does not grow on this corpus. Detection gains are largest on A16 (0.8 → 58.7 %) and A19 (0.8 → 73.9 %), which the LA README describes exactly as train attacks A04 and A06 (waveform concatenation, spectral filtering), the 2019 AASIST's training data. These two are likely optimistic (the README gives types only, not system identity). A17 (1.0 → 47.1 %) and A18 (0.0 → 29.3 %) appear only in LA eval and are unseen by both models. This is supporting evidence, not proof: the 2019 AASIST is in-domain on this corpus.
- **In-the-Wild, the unseen test** (`scripts/veto_crosscorpus.py --corpus itw`, `experiments/fusion/in_the_wild_veto/results.json`): seeded 10 % subset, 1,996 real and 1,182 fake clips from 54 public figures, unseen by both detectors and by the rule. Raw EER: aasist5 26.8 %, 2019 AASIST 42.7 %. With the frozen ASVspoof 5 thresholds (official one-crop scoring):

| Rule | Real speech called synthetic | Real speech called genuine | Fakes detected | Fakes called genuine |
|---|---|---|---|---|
| aasist5 alone | 59.1 % [44.4, 70.6] | 0.15 % | 95.6 % [91.7, 98.3] | 0.08 % |
| + 1 % veto | 56.5 % [41.6, 68.0] | 0.15 % | 94.6 % [89.7, 97.9] | 0.08 % |

  **The veto does not help on real-world audio, and is dropped.** The bigger finding is domain shift: on In-the-Wild recordings almost everything scores low, so the thresholds fitted on ASVspoof 5 call most *real* voices synthetic. The high detection rate is a side effect of that, not skill. Any real-world use needs calibration on real-world bona fide audio first.
- **Same finding through the app's own path** (`scripts/itw_app_path.py`, `experiments/realworld/in_the_wild_app_path/`; 300 real + 300 fake clips, 49 speakers, `FileAnalyzer.analyze` with windows, routing and the calibrated band, reported with `verdict_report` and the system fingerprint): real voices called "likely synthetic" **53.7 % [37.7, 68.1]**, "likely genuine" 0.33 %; fakes detected 96.0 % [91.9, 98.9], called genuine 0.0 %. EER 25.0 %, Cllr 1.05 bits (worse than an uninformative 1.0), balanced ECE 0.26. Phone-band routing picked the narrowband calibration for 16.3 % of real and 23.0 % of fake clips. **Implication for demos:** a real person speaking into a laptop or phone microphone may well get "likely synthetic". The page's disclaimer must be read out, and the current system must not be presented as able to clear a real caller.
- How A12 was generated is described in the ASVspoof 5 papers. They could not be read from this environment (arXiv blocked), so no generator is named here.

**Progress on objective 4 (Hindi):** spoof-side pilot on IndicSynth Hindi (400 clips, XTTS v2 and FreeVC24; the Hindi split has no VITS). The app calls 15.3 % [8.5, 22.6] "likely synthetic", 84.5 % "inconclusive", 0.25 % "likely genuine", against 75.7 % detected on ASVspoof 5 `dev_report`. The detector rarely accepts Hindi fakes but mostly abstains on them. False alarms on real Hindi speech are still unmeasured: Kathbath access was requested but not yet granted. Details in `docs/dataset_protocol.md` §7.

**Progress on objective 5 (deployment):** the Docker image builds (3.36 GB) and serves file analysis and live streaming with no network access, as user 1000, with scores identical to the development environment. A build argument now records the code commit in the system fingerprint. Not done: deploying to Hugging Face Spaces (needs the owner's approval, because it publishes the service) and checking HTTPS microphone access from a phone. Details in `docs/deployment.md` §3.

**Temporal aggregation for live analysis (carried over, done):** on 800 constructed 20 s streams, all ways of combining windows tie on recordings that are entirely real or entirely fake. They differ when a cloned voice takes over mid-call: the app's running median detects 18.8 % [10.8, 28.0] of such takeovers by 20 s, and a moving average of the last 5 windows detects 72.5 % [62.9, 82.1], with the same false-alarm and detection rates on pure streams. Judging single windows alone, 20.6 % of real streams get flagged at some point. Full table in `docs/fusion_spec.md` §5. Applied (owner's decision, 2026-12-06): live verdicts now use the mean of the last 5 window scores; file uploads keep the median over the whole file. Each live update names its rule in `aggregation`. With the app's own calibration band the switch-stream detection is 67.5 % (recent mean) vs 10.0 % (median), and 5.0 % of real streams are ever flagged under both.

**Codec round trips (carried over, done)** (`scripts/codec_eval.py`, `experiments/fusion/asvspoof5_dev_report_codecs/results.json`): the 7,172 `dev_report` subset trials through ffmpeg codecs, scored with aasist5 and given the app's verdict with phone-band routing. All channels are **simulations**, not real calls. 95 % speaker-level intervals.

| Channel | EER | Routed to phone calibration | Real speech called synthetic (app) | same, clean calibration only | Spoofs detected (app) |
|---|---|---|---|---|---|
| clean | 15.6 % | 2.0 % | 3.7 % [2.5, 4.9] | 3.8 % | 75.0 % [73.8, 76.2] |
| G.711 μ-law (8 kHz) | 22.8 % | 99.0 % | 4.4 % [3.1, 5.7] | 23.8 % | 52.2 % [50.4, 53.8] |
| GSM full rate (8 kHz) | 28.5 % | 99.6 % | 5.6 % [4.3, 7.1] | 32.9 % | 42.0 % [40.0, 43.7] |
| Opus 12 kb/s narrowband | 26.2 % | 99.7 % | 3.0 % [2.0, 4.0] | 21.7 % | 38.5 % [36.7, 40.1] |
| Opus 24 kb/s wideband | 16.7 % | 4.3 % | 3.6 % [2.4, 5.0] | 3.9 % | 70.7 % [69.3, 72.1] |
| G.722 (16 kHz) | 17.1 % | 2.1 % | **8.9 % [7.1, 10.9]** | 9.1 % | 78.4 % [77.2, 79.4] |

- Routing works for every narrowband codec it was not fitted on (GSM, Opus 12k): it picks the phone calibration for over 99 % of trials, and false alarms on real speech fall from 22–33 % to 3–6 %. The price is detection: only 38–42 % of spoofs are called synthetic on these channels.
- Wideband codecs stay on the clean calibration, correctly. Opus 24k costs little. **G.722 more than doubles false alarms (8.9 %)**, and routing cannot help because the channel is wideband. A wideband-codec calibration, or codec augmentation in training, is needed.


**Codec augmentation for the next training run (implemented, not yet trained):** `finetune_cm.py --augment codecs` puts half of the training crops through one real ffmpeg codec round trip (G.711 μ-law, GSM full rate or G.722, chosen at random), then noise and gain as before. Opus is never used in training, so the two Opus rows above remain a test on an unseen codec. The cost is about 48 ms per item on CPU (about 0.3 s per batch of 24 over 4 data workers, against about 1.8 s per GPU step on a T4). In the Kaggle notebook: `AUGMENT = "codecs"` (with or without `USE_LA2019`), which trains into its own run folder (`aasist5_codecs_ft`, `aasist5_la19_codecs_ft`). G.722 and GSM results after this run will be on codecs seen in training, so they are not generalisation results; Opus is.

**Real-world recalibration test (In-the-Wild, speaker-disjoint)** (`scripts/itw_recalibration.py`, `experiments/realworld/in_the_wild_recalibration/results.json`): the three-way band refitted on half of the 54 In-the-Wild speakers and measured on the other half, over 200 random speaker splits (median, with the 2.5–97.5 % range over splits). aasist5, one 4 s crop per clip, 1,996 real and 1,182 fake clips. The calibration is affine, so only the thresholds move; ranking (EER 26.8 %) is unchanged.

| Band | Real called synthetic | Real called genuine | Fakes detected | Fakes called genuine |
|---|---|---|---|---|
| Frozen (ASVspoof 5, the app's) | 58.6 % [41.9, 69.9] | 0.1 % | 95.7 % | 0.0 % |
| Refitted on held-out In-the-Wild speakers | 4.8 % [1.3, 14.4] | 44.7 % | 26.0 % [13.3, 44.5] | 5.0 % |

- Refitting restores the 5 % false-alarm target on unseen real-world speakers, and almost half of real voices are then called genuine. The price is detection: only about a quarter of real-world fakes are still called synthetic. In-the-Wild real speech scores about 5 raw units lower than ASVspoof 5 real speech, so the whole band has to move down.
- How much real speech it takes: fitted on the real clips of only 1, 3 or 10 speakers, the median false-alarm rate on the other speakers is 21.0 %, 7.9 % and 4.9 %, but the range over splits stays wide (up to 85 %, 47 % and 22 %). A recalibration needs real recordings from many speakers, not a handful.
- Not adopted: In-the-Wild stays evaluation-only, and a band fitted on it would be tuned to one corpus. The direction for the app is a calibration set of consented real-world recordings (objective 3) and a detector trained on more varied real speech.

**First GPU fine-tune (Kaggle T4, run 1) — negative result, not adopted** (`experiments/finetuned/kaggle1/`: `run_info.json`, and the validation records of `metrics.jsonl` as `val.jsonl`). AASIST-ASVspoof5 fine-tuned on the full ASVspoof 5 train set (73,000 files) with telephony augmentation, lr 2e-5, 15,205 steps (5 epochs, about 8 h). Validation: 2,316 `dev_calibration` files, clean and simulated μ-law.

| Checkpoint | Clean EER | Clean minDCF | Phone EER | Phone minDCF |
|---|---|---|---|---|
| Starting model (step 0) | **15.2 %** | **0.330** | **22.9 %** | 0.536 |
| Kept as best.pt (step 6000, lowest mean minDCF) | 19.7 % | 0.349 | 25.3 % | **0.480** |
| Final (step 15,205) | 20.2 % | 0.365 | 25.9 % | 0.495 |

- Clean EER rose to 19.4 % by step 1,000 and stayed between 19.4 % and 20.7 % at all 16 checkpoints. Only phone-channel minDCF improved; phone EER got worse.
- Likely cause (not tested): the starting model was trained on this same training set, so training loss was near 0 from the start and further training fits the training attacks (A01–A08) at the expense of the unseen validation attacks (A09–A16).
- The selection rule (mean minDCF over clean and phone) kept a checkpoint worse on clean audio than the start. It now also requires clean EER to be no worse than the starting model's (`--clean-eer-guard`, on by default), so a run that never beats the start keeps the starting model as best.pt.
- The app keeps the pretrained model. The validation set chose the checkpoint, so these numbers are not a pristine test; no `dev_report` evaluation was run for this checkpoint.
- Run 2 plan: new attacks from ASVspoof 2019 LA train (`USE_LA2019`), codec augmentation (`AUGMENT = "codecs"`), lr 5e-6, with the guard.
