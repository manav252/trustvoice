# Noise reduction before speaker analysis

An optional stage in front of the speaker modules. It reduces background noise, shows and measures
what changed, and passes either version of the recording on.

```
WAV -> load and check -> noise reduction -> measurements and plots -> denoised WAV
                                                    |
                         original or enhanced  -----+--> diarization (to be connected)
                                                    +--> speaker verification (existing ECAPA)
```

**Status.** Verification is connected and tested through the application's own code path.
**Diarization is not integrated: this repository has no diarization module.** The connection point
exists and is tested with a stand-in, which says nothing about a real diarizer.

## Setup

After the normal setup in the README (Python 3.11):

```bash
pip install -r requirements-enhance.txt
pip install --no-deps deepfilternet==0.5.6 deepfilterlib==0.5.6
python scripts/fetch_deepfilternet.py
python scripts/fetch_ecapa.py
```

`pesq` is compiled during installation and needs a C compiler. The DeepFilterNet3 weights (8 MB,
MIT or Apache-2.0) go to `$TRUSTVOICE_DATA_ROOT/models` and are checked against a fixed SHA-256.

## Use

```bash
python scripts/enhance_audio.py noisy.wav --out /path/outside/git/noisy --method both
streamlit run frontend/enhancement/app.py --server.address localhost --server.fileWatcherType none
```

`--clean` adds an aligned noise-free recording (enables PESQ, STOI, SI-SDR); `--speaker-ref` adds a
recording of the claimed speaker, which needs that person's consent. `--config` takes a YAML file
with only the settings to change (defaults: `research/enhancement/enhancement.yaml`).
`--server.fileWatcherType none` avoids harmless import errors that Streamlit's file watcher
triggers inside SpeechBrain.

```python
from research.enhancement.pipeline import Enhancer

enhancer = Enhancer()
result = enhancer.process("noisy.wav", method="deepfilternet")   # or spectral_gate, none
samples, rate = result.audio("enhanced"), result.sr              # mono float32
enhancer.downstream(result, "original", ["speaker.wav"])         # the same call for "enhanced"
```

Each output folder holds `original_audio.wav` (a byte copy), `denoised_audio.wav`, single and
side-by-side waveform and spectrogram PNGs, and `evaluation_metrics.json` with every setting,
package version, processing step and measurement. A non-empty folder is refused unless
`--overwrite` is given. The dashboard keeps uploads in a temporary folder for the browser session;
if the server is killed, a `trustvoice-enh-*` folder can remain in the system's temporary folder.

### Connecting a diarizer

Set `diarizer: "package.module:function"`. The function receives `(samples, sample_rate)`, mono
float32 at the recording's own rate, and returns `[(start_s, end_s, speaker), ...]`. Both versions
have the same length and no time shift, so times refer equally to either.

## Design decisions

| Decision | Why |
|---|---|
| Reuses `audio_io`, `validation`, `transforms`, `quality` | One loader and one resampler in the project; existing files are unchanged |
| The recording keeps its sample rate | DeepFilterNet3 works at 48 kHz: audio is resampled to it and back, and both steps are logged. Spectral gating runs at the recording's rate. ECAPA's 16 kHz conversion happens in its adapter |
| Stereo is averaged to mono for processing | The speaker model takes mono; the stereo original is kept |
| Level is only ever reduced, to a peak of 0.99 | Prevents clipping without hiding the real level |
| Chunks of 60 s with 5 s of warm-up and a 20 ms blend | One pass needed 3 GB for 5 minutes of audio |
| DeepFilterNet uses one CPU thread | With four on a busy machine, 3 s of audio took 30 s; with one, 20 s took 0.7 s |
| `torchaudio.backend` stand-in | DeepFilterNet 0.5.6 imports one removed type, for an annotation only. Its declared `numpy<2` limit is not needed: the compiled part gives correct results with NumPy 2.4 (tests) |
| Shared colour scale, 0 dB = loudest bin of the original | Per-panel scaling would hide a drop in speech level |
| No "SNR improvement" without a clean recording | Muting pauses raises any loud-to-quiet ratio even when speech is damaged. Level changes in the original's quiet and loud frames are reported instead, marked as estimates |
| Enhanced audio is not sent to the deepfake detectors | They were calibrated on unprocessed audio; the effect is untested |

## Limits

- Processed and tested on CPU only; the GPU setting exists but has not been run.
- WAV input only (`allowed_formats`).
- Denoisers remove noise, not a second talker: overlapping speech stays or is damaged.
- DeepFilterNet3 is a full-band model; 8 and 16 kHz recordings reach it with an empty upper band.

## Experiments

`scripts/enhancement_eval.py` (its docstring describes the protocol):

```bash
python scripts/enhancement_eval.py mix --speakers 60 --tests 4 --fetch-noise \
    --out experiments/enhancement/asvspoof5_dev_mix
python scripts/enhancement_eval.py vbdemand --out experiments/enhancement/vbdemand_test
```

Diarization performance is not measured, because there is no module to measure.
