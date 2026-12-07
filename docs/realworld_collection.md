# Real-world recording collection (test set T7)

Status: protocol, scoring script (`scripts/score_realworld.py`) and clone generator (`scripts/make_clone_set.py`) ready; no recordings collected.
Owner decisions still open are marked **Decision**.

## 1. Why

Every number so far comes from corpora (ASVspoof, In-the-Wild, IndicSynth) or from simulated
channels. On In-the-Wild the app flags 54–59 % of real voices as synthetic, and a band refitted
on held-out In-the-Wild speakers brings that back to about 5 %, but only when fitted on real
speech from about 10 or more speakers (`docs/weekly_progress.md`, real-world recalibration
test). T7 measures the app on the audio it would meet in use: real people, real phones, real
call paths. It can later supply a real-world calibration set.

## 2. Two uses, never mixed

- **Test (T7 proper):** scored once per frozen system (`docs/experiment_protocol.md` §8) and
  reported whatever the result.
- **Calibration (later, optional):** a separate set of *participants*, never the test
  participants. If one collection serves both, the participant split is fixed and committed
  (seeded, like `datasets/splits/`) before anything is scored.

## 3. Participants and consent

- Adults only, each signing a consent form before any recording. The form's id goes into the
  manifest (`consent_id`); `score_realworld.py` refuses rows without one.
- Participants are named only by a pseudonymous id (`P01`, `P02`, ...). The key linking ids to
  people is kept by the data owner, on paper or in a separate encrypted file, never with the
  audio and never in git.
- **Cloned voices:** making a fake of a participant's own voice needs explicit, separate
  consent on the form. Without it, use only stock voices of a TTS system for the spoof side.
- **Decision:** which TTS/cloning systems to use, and that their terms allow this use. Record
  each generator's name and version in the manifest (`generator`).
- **First generator (decided 2026-12-07):** Qwen3-TTS-12Hz-0.6B-Base (Apache-2.0, revision
  `5d83992`), voice cloning from a reference recording. `scripts/make_clone_set.py` renders the
  read sentences 01-10 of `datasets/realworld/sentences_en.txt` in the participant's voice,
  cloned from their recording of sentence R, and appends the manifest rows. It supports 10
  languages, not Hindi. Smoke test on CPU (2 threads, a public ASVspoof 2019 training voice,
  speaker-embedding-only mode): 5.5 s of audio in 53 s; ECAPA cosine 0.48 to the reference
  versus 0.22 to another speaker. Pipeline check only, not a result.

Consent form, minimum content (to be checked by the institution's ethics process if one applies):

1. What is recorded: read and spontaneous speech, through the listed devices and call apps.
2. Purpose: testing a research detector of synthetic speech; not product training unless ticked.
3. Optional, separately ticked: (a) a synthetic copy of my voice may be generated for the test;
   (b) my recordings may be used to calibrate the detector.
4. Retention: the audio is deleted within 30 days of scoring; only scores and the verdicts are
   kept, without my name. **Decision:** the retention period.
5. Withdrawal: I can withdraw at any time before deletion, and my rows are then removed.
6. No publication of my audio. Results are only reported in aggregate.

## 4. What to record

Per participant, aim for 10 clips of 5–15 s for each channel recorded: half read (a fixed list of
sentences) and half spontaneous (e.g. "describe your morning").

| Channel (`channel`) | How | Device examples (`device`) |
|---|---|---|
| `direct` | recorded on the device, no transmission | `laptop_mic`, `android_phone`, `iphone` |
| `phone_call` | a normal mobile call, recorded at the receiving end | `android_phone` |
| `whatsapp_voice` | a WhatsApp voice note, exported | `android_phone`, `iphone` |
| `web_app` | the TrustVoice page's own recorder, in a browser | `laptop_mic` |

Spoof clips: the same sentence list rendered by each chosen generator, then sent through the
same channels (for example played into a phone call), so real and fake differ in source, not
channel.

**Size.** At least 10 participants, preferably 20 or more, with similar numbers of clips each.
Intervals are computed over participants, so 10 participants give wide intervals. Record
language (`language`) per clip. Hindi recordings directly address objective 4.

Recording rules: a quiet room, no music; note anything unusual in a separate log, not in the
manifest. Files in any format the app accepts (WAV, FLAC, MP3, M4A, OGG).

## 5. Storage and retention

- Audio and `manifest.csv` live only in `$TRUSTVOICE_DATA_ROOT/realworld/<set>/` on the data
  owner's machine, never in git, never uploaded elsewhere.
- `score_realworld.py` writes only scores and verdicts to `experiments/realworld/<set>/`. A
  clip is named there by the first 12 hex of its sha256, not by its file name.
- The script never deletes audio. After scoring, the data owner deletes the audio as the consent
  form says, and keeps the hashes if the set may need re-checking.

## 6. Manifest

`manifest.csv`, one row per clip:

```csv
file,participant,label,channel,device,language,generator,consent_id
p01_direct_01.wav,P01,bonafide,direct,laptop_mic,en,,C001
p01_call_01.m4a,P01,bonafide,phone_call,android_phone,en,,C001
tts_call_01.m4a,P01,spoof,phone_call,android_phone,en,<generator name and version>,C001
```

A spoof row carries the participant whose sentences (and, with consent, voice) it copies, so
the bootstrap keeps real and fake of one person together.

## 7. Scoring

```bash
TRUSTVOICE_DATA_ROOT=/data python scripts/score_realworld.py --set pilot1
```

Results: the `verdict_report` of `docs/experiment_protocol.md` §8 (false alarms, detection,
false acceptance, inconclusive shares, Cllr; 95 % intervals over participants) for all clips and
per channel, plus the system fingerprint. Report T7 next to the In-the-Wild numbers.
