# Pilot 2: one-person recording script

**Purpose:** a second pilot for the level-correction decision, and a first real look at device
differences. One speaker (you), on whatever devices you have. It follows the T7 protocol
(`docs/realworld_collection.md`); this page is the short version to read while recording.

## What you need

- The devices you can use: your phone, your laptop and, if possible, one borrowed phone for
  5 minutes (a different maker is best).
- A quiet room. About 25 minutes in total.
- The sentence list: `datasets/realworld/sentences_en.txt` (sentence R and sentences 01–10).

## Record

For **each device**, using its normal voice-recorder app, with no extra settings:

1. **Reference:** sentence R once, normal voice, phone about 20 cm from your mouth.
   File: `p01_<device>_R.<ext>`.
2. **Normal:** sentences 01–10, one file each, phone about 20 cm away.
   Files: `p01_<device>_normal_01` ... `_10`.
3. **Quiet:** sentences 01–10 again, phone on the table about 1 m away, speaking softly as
   you would on a call you don't want overheard.
   Files: `p01_<device>_quiet_01` ... `_10`.

On your own phone only, also send yourself **one WhatsApp voice note** with sentences 01–03
and export it: `p01_<phone>_whatsapp_01`.

Use device names such as `android_samsung`, `android_redmi`, `iphone`, `laptop`.

## Afterwards

- Put the files in `$TRUSTVOICE_DATA_ROOT/realworld/pilot2/` on your machine, never in Git, and
  fill `manifest.csv` as in `docs/realworld_collection.md` §6 (`label` = `bonafide`).
- Clones of your voice are made from each device's sentence R with
  `scripts/make_clone_set.py`, which needs your separately ticked consent. They are then
  scored together with the real clips.
- Delete the audio after scoring, as the consent form says.

## What it will answer

- Whether the level correction helps or hurts on real quiet and normal recordings (pilot 1 had
  one session only).
- How much the detector's score moves between devices for the same voice and sentence.

One speaker cannot show how the detector behaves across people; it is a check, not a result.
