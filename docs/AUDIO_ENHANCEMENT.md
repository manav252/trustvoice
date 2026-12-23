# Noise reduction before speaker analysis

An optional stage in front of the speaker modules. It reduces background noise, shows and measures
what changed, and passes either version of the recording on.

```
WAV -> load and check -> noise reduction -> measurements and plots -> denoised WAV
                                                    |
                         original or enhanced  -----+--> diarization (research/diarization)
                                                    +--> speaker verification (existing ECAPA)
```

**Status.** Verification (existing ECAPA code path) and diarization (`research/diarization`, see
[`DIARIZATION.md`](DIARIZATION.md)) are connected and run on either version of a recording.

**Recommendation from the measurements below: enhance for listening, but run speaker verification
on the original audio.** Full-strength noise reduction made verification worse in steady noise.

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
python scripts/enhance_audio.py noisy.wav --out /path/outside/git/noisy --method all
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

### Using another diarizer

Set `diarizer: "package.module:function"`; `null` switches the step off. The function receives
`(samples, sample_rate)`, mono float32 at the recording's own rate, and returns
`[(start_s, end_s, speaker), ...]`. Both versions have the same length and no time shift, so times
refer equally to either.

## Real time

`research/enhancement/live.py` cleans audio block by block as it arrives. It needs numpy, scipy
and onnxruntime, not torch:

```bash
pip install -r requirements-live.txt
python scripts/fetch_gtcrn.py                      # 0.5 MB, only for gtcrn
python scripts/live_denoise.py                     # microphone -> headphones, GTCRN
python scripts/live_denoise.py --method bandpass
python scripts/live_denoise.py --wav noisy.wav     # timing test on a file
```

| method | what it removes | model | delay added | CPU, one server core | process memory |
|---|---|---|---|---|---|
| band-pass 300-3400 Hz (Butterworth, SciPy) | only noise outside the band | none | one block | 0.2% | 111 MB |
| GTCRN (MIT, trained on DNS3) | noise inside the speech band too | 0.5 MB | 32 ms | 5% | 146 MB |

Measured with 16 ms blocks on 18.7 s of audio; the slowest GTCRN block took 2.6 ms. Memory is
mostly Python and its libraries. The delay excludes the sound card's. The microphone loop has been
tested with a stand-in device only, not with real hardware, and not on a phone.

OpenCV is an image library: it can draw a spectrogram but has no audio filters. SciPy does the
filtering here.

Both methods are also available for files (`--method gtcrn`, `bandpass`) and in the dashboard.
The Android app runs the same GTCRN model in Kotlin (`android/README.md`, "Noise reduction").

Results on the 240 clips and noises described under Experiments (`enhancement_eval.py mix --live`).
PESQ / STOI (higher is better):

| noise | none | band-pass | GTCRN | GTCRN, 12 dB limit |
|---|---|---|---|---|
| clean | 4.64 / 1.00 | 3.87 / 0.97 | 4.05 / 0.99 | 4.52 / 1.00 |
| white, 5 dB | 1.05 / 0.81 | 1.20 / 0.78 | 1.77 / 0.86 | 1.21 / 0.85 |
| events, 5 dB | 1.59 / 0.86 | 1.66 / 0.83 | 2.17 / 0.92 | 1.90 / 0.90 |
| environment, 5 dB | 1.15 / 0.81 | 1.36 / 0.79 | 1.71 / 0.87 | 1.39 / 0.86 |
| environment, 0 dB | 1.07 / 0.72 | 1.21 / 0.71 | 1.43 / 0.80 | 1.17 / 0.78 |
| babble, 5 dB | 1.16 / 0.77 | 1.32 / 0.75 | 1.21 / 0.75 | 1.21 / 0.78 |

Speaker verification equal error rate in % (lower is better), marked as in Experiments:

| noise | none | band-pass | GTCRN | GTCRN, 12 dB limit |
|---|---|---|---|---|
| clean | 2.18 | 2.50 (-0.4 to +1.2) | 2.08 (-1.2 to +0.0) | 2.12 (-0.8 to +0.4) |
| white, 5 dB | 2.93 | 3.71 (+0.0 to +1.9) | **7.08** (+2.1 to +5.0) | 2.92 (-0.9 to +1.2) |
| events, 5 dB | 2.08 | 2.50 (-0.1 to +1.5) | 2.08 (-0.4 to +0.4) | 2.08 (-0.5 to +0.4) |
| environment, 5 dB | 2.91 | 3.74 (+0.0 to +1.6) | **5.42** (+1.2 to +4.2) | 2.50 (-0.8 to +0.8) |
| environment, 0 dB | 3.33 | **4.23** (+0.4 to +2.1) | **7.91** (+2.7 to +5.8) | 3.75 (-0.8 to +0.9) |
| babble, 5 dB | 4.98 | **7.08** (+0.4 to +3.4) | **7.50** (+0.9 to +4.2) | 5.42 (-0.8 to +0.8) |

- GTCRN improves both quality measures in every noise except babble, where it does not help:
  it cannot separate one voice from other voices.
- The band-pass raises PESQ a little but lowers STOI in every condition: it also cuts speech.
- As with DeepFilterNet3, full-strength GTCRN makes speaker verification worse in white,
  environmental and babble noise. Give verification the original audio. With the 12 dB limit no
  difference was measurable.
- On 54 VoiceBank + DEMAND pairs PESQ went from 1.95 to 2.48 with GTCRN and 2.42 with the band-pass; STOI
  from 0.92 to 0.92 and 0.90.
- `results.json` also holds SI-SDR. It is meaningless for the band-pass, whose phase shift counts
  as error.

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

60 speakers and 240 test clips of ASVspoof 5 dev (real speech), noise added at a known level.

Speech quality against the clean clip, PESQ / STOI (higher is better):

| noise | none | spectral gating | DeepFilterNet3 | DeepFilterNet3, 12 dB limit |
|---|---|---|---|---|
| clean | 4.64 / 1.00 | 1.79 / 0.93 | 4.28 / 0.99 | 4.58 / 1.00 |
| white, 5 dB | 1.05 / 0.81 | 1.18 / 0.81 | 1.91 / 0.88 | 1.24 / 0.86 |
| events (dog, baby, clock), 5 dB | 1.59 / 0.86 | 1.14 / 0.79 | 2.44 / 0.93 | 1.96 / 0.91 |
| environment (rain, sea, engines, fire), 5 dB | 1.15 / 0.81 | 1.13 / 0.79 | 1.90 / 0.89 | 1.47 / 0.87 |
| environment, 0 dB | 1.07 / 0.72 | 1.08 / 0.70 | 1.59 / 0.83 | 1.23 / 0.80 |
| babble (4 talkers), 5 dB | 1.16 / 0.77 | 1.08 / 0.72 | 1.28 / 0.77 | 1.26 / 0.80 |

Speaker verification equal error rate in % (lower is better), enrolment on unprocessed clean clips.
In brackets: 95% interval of the difference from "none", resampling speakers. Bold: worse than
"none" with the whole interval above zero.

| noise | none | spectral gating | DeepFilterNet3 | DeepFilterNet3, 12 dB limit |
|---|---|---|---|---|
| clean | 2.18 | 2.92 (-0.1 to +1.7) | 2.50 (+0.0 to +0.5) | 2.19 (-0.0 to +0.0) |
| white, 5 dB | 2.93 | **6.67** (+1.7 to +4.7) | **7.46** (+2.5 to +5.6) | 3.33 (-0.8 to +2.1) |
| events (dog, baby, clock), 5 dB | 2.08 | **3.74** (+0.2 to +2.5) | 2.08 (-0.8 to +0.8) | 2.08 (-0.5 to +0.3) |
| environment (rain, sea, engines, fire), 5 dB | 2.91 | **5.06** (+1.3 to +4.2) | **5.42** (+1.2 to +4.2) | 2.82 (-0.8 to +0.8) |
| environment, 0 dB | 3.33 | **12.50** (+6.7 to +11.2) | **7.50** (+2.1 to +5.8) | 3.75 (-0.4 to +1.2) |
| babble (4 talkers), 5 dB | 4.98 | **8.33** (+1.7 to +5.6) | 5.42 (-1.2 to +1.9) | 4.60 (-1.3 to +0.9) |

- DeepFilterNet3 improves quality in every noise type, but hardly for babble, and costs a little
  on clean speech.
- At full strength it makes verification clearly worse in white and environmental noise. With the
  12 dB limit no difference from unprocessed audio was measurable, in either direction.
- Spectral gating with these settings makes verification worse in every noise type and rarely
  improves quality. Its loud frames lose level too: it removes speech, not only noise.
- Enhancing the enrolment clips as well did not repair this. With spectral gating it is unsafe:
  25 to 48% of wrong speakers were then accepted at the application's threshold.
- On 54 noisy/clean pairs of VoiceBank + DEMAND (two speakers) PESQ went from 1.95 to 2.83 with
  DeepFilterNet3 and to 1.69 with spectral gating. DeepFilterNet3's own training speech may overlap
  this corpus, which we could not check.

Noise was mixed in digitally, at one or two levels, and no telephone codec was applied; results on
real noisy calls can differ. Settings were not tuned on these data.

Diarization with and without noise reduction: [`DIARIZATION.md`](DIARIZATION.md).

Sources: ASVspoof 5 (ODC-By 1.0); ESC-10 noise clips (K. J. Piczak, ESC dataset, CC BY);
VoiceBank + DEMAND (Valentini-Botinhao, CC BY 4.0, `JacobLinCool/VoiceBank-DEMAND-16k`).
