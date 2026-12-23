# Speaker diarization: who spoke when

`research/diarization/diarizer.py`. Built from pretrained parts; nothing was trained here.

1. **Speech**: Silero VAD 6.3 (MIT) finds the speech regions at 16 kHz.
2. **Voices**: 1.5 s windows every 0.75 s go through the ECAPA-TDNN that verification already uses.
3. **Speakers**: average-linkage clustering of cosine distances. A distance threshold decides how
   many speakers there are, unless the number is given. Clusters with under 2 s are merged.
4. **Times**: every 10 ms of speech goes to the best-fitting speaker.

## Use

Setup as in [`AUDIO_ENHANCEMENT.md`](AUDIO_ENHANCEMENT.md) (`requirements-enhance.txt`,
`scripts/fetch_ecapa.py`).

```bash
python scripts/diarize.py call.wav
python scripts/diarize.py call.wav --speakers 2 --rttm call.rttm   # number of speakers known
```

```python
from research.diarization.diarizer import Diarizer

Diarizer()(samples, sample_rate, num_speakers=None)   # [(start_s, end_s, "SPEAKER_00"), ...]
```

It is also the default `diarizer` of the noise-reduction stage and its dashboard, which run it on
the original and on the enhanced audio. Labels mean nothing outside one recording.

## Limits

- One speaker at a time: where people talk over each other only one is reported, and the other's
  speech counts as missed.
- Speakers with only a few seconds of speech can be merged into another speaker.
- Works on whole recordings, not on a live stream.
- Measured on English broadcast, web video and meeting recordings, not on Indian phone calls.

## Evaluation

Diarization error rate (DER) = missed + false + wrongly attributed speech, as a share of the
reference speech. Overlapping speech is scored. Lower is better.

The threshold was chosen on 12 VoxConverse dev recordings and fixed before any test recording was
scored (`experiments/diarization/ecapa_ahc/threshold.json`): 0.75, DER 7.53%. The result is flat
from 0.75 to 0.85 (7.5 to 7.6%) and gets worse outside (9.8% at 0.70, 10.9% at 0.90).

```bash
python scripts/fetch_diarization_eval.py     # 0.4 GB of labelled recordings, outside Git
python scripts/diarization_eval.py tune --out experiments/diarization/ecapa_ahc
python scripts/diarization_eval.py test --out experiments/diarization/ecapa_ahc
```

Data: VoxConverse (Chung et al., CC BY 4.0) and AMI (CC BY 4.0), from the `diarizers-community`
copies on Hugging Face.
