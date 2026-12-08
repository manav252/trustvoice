# Challenge-Response Voice Liveness: Research Plan

**Status:** plan only, 2026-12-08. No experiment in this document has been run.

## 1. Idea

Passive detection scores whatever audio arrives. Our results show its limits: one attack (A12)
ranks as more genuine than real speech, and real-world audio is far harder than benchmark audio
(`docs/VOICE_CLONING_RESEARCH.md` §2). A challenge changes the problem. When the passive score is
unsure, the app asks the caller to do something a real-time voice clone finds hard, then checks
the answer. It is the voice version of "blink or turn your head" in face liveness.

## 2. Prior art (the idea itself is not new)

Found by search on 2026-12-08. Only abstracts and search summaries have been read so far; the
full papers must be read before any comparison with their numbers.

| Work | What it does (from its abstract) |
|---|---|
| D-CAPTCHA, arXiv 2301.03064 (2023; earlier version DF-Captcha, arXiv 2208.08524) | Proposes asking the caller for a task a deepfake model struggles to generate; checks that the response starts within about 1 s of the challenge |
| PITCH, arXiv 2402.18085 (2024) | Taxonomy of 20 candidate audio challenges (human hearing, linguistics, environment); 18,600 original and 1.6 million deepfake samples from 100 users; human review combined with automatic scoring |
| Deep-Fake CAPTCHA, arXiv 2609.11404 (2026) | Voice and video calls; scores realism, identity consistency, task completion and response time; real-time deepfake models and user studies |

So "challenge-response for calls" is established. A project here has to add something specific.

## 3. Where we can add something

These are candidate gaps. Each must be checked against the full papers before it is claimed.

1. **Automatic compliance checks.** Check that the answer did what was asked (a whisper has no
   voicing, a hum follows the target pitch, the phrase matches the prompt), measured by signal
   processing and ASR, not by a deepfake detector. Compliance is a simpler question than "is this
   synthetic", so it may stay robust as clones improve.
2. **Challenge only when unsure.** Use the passive detector's verdict band, which we already have,
   to challenge only inconclusive calls. Measure how many genuine callers get challenged; that
   cost decides whether the product is usable.
3. **Phone channel and Indian languages.** Responses pass through phone codecs (our scenario
   bank: GSM-FR, Opus narrowband, μ-law, mSBC; AMR is not in our ffmpeg build) and are spoken
   in Hindi and English. Whether the published challenges survive narrowband audio is, as far
   as we know so far, untested.
4. **Current open real-time converters.** Re-test with open voice-conversion systems available
   at the time of the experiment, chosen after checking their licences.

## 4. Hypotheses

- **H1 (compliance).** For at least one challenge, real speakers pass the automatic compliance
  check far more often than real-time clones of them (target: at least 90 % against at most
  30 %, on report speakers).
- **H2 (detector gap).** On challenge answers, the passive detector separates real and clone
  better than on normal speech (EER lower by a margin whose CI excludes 0).
- **H3 (channel).** H1 still holds after phone codecs.
- **H4 (cost).** Challenging only inconclusive calls challenges at most 20 % of genuine callers.

The thresholds above are proposals to agree with the supervisor before data is collected, not
results.

## 5. Challenges and how each answer is checked

| Challenge | Automatic compliance check | Why it may be hard for a clone |
|---|---|---|
| Say a random phrase (shown on screen) | ASR word error against the prompt | Must be produced live; tests latency |
| Whisper the phrase | Share of voiced frames (F0 tracker) near 0 | Converters are trained on voiced speech |
| Hum a given note or rising tone | F0 contour follows the target | Singing and humming are rare in training data |
| Say it slowly, then fast | Syllable rate ratio | Converters may smooth timing |
| Stop when interrupted (barge-in) | Time from interruption to silence | Streaming pipelines buffer audio |
| Tap the phone or cover the mic while speaking | Broadband transient / spectral change present | Converters remove or distort non-speech sounds |
| Response delay (all challenges) | Onset within a set time after the prompt | Conversion adds latency |

Laughing and emotional speech are left out for now: there is no reliable automatic compliance
check for them.

## 6. Data and experiment

- **Speakers.** About 20 consenting adults, Hindi and English, recorded on their own phones
  (protocol as `docs/realworld_collection.md`). Each records the normal reading passage and every
  challenge.
- **Clones.** For each speaker, real-time clones made from a short enrolment sample with two or
  three open converters. The "attacker" hears the same challenge and answers through the
  converter. Candidate systems are chosen and their licences checked before any download.
- **Channel.** Every answer is also passed through the codec bank.
- **Splits.** Speakers are split into calibration and report halves, as for ASVspoof 5 dev. Every
  threshold is fitted on calibration speakers only.
- **Measures per challenge:** compliance pass rate (real vs clone), passive-detector EER, speaker
  similarity of the clone to the target (ECAPA), response latency, all with speaker-level
  bootstrap CIs.

## 7. Phase 0: a pilot before recruiting anyone

The researcher records the challenges in their own voice and makes a clone of their own voice
(self-consent). This tests the recording flow and the compliance checks, and gives a first look
at whether any challenge separates real from clone. No conclusion is drawn from one speaker.

## 8. Ethics and data handling

- Written consent for recording and for cloning each participant's voice; supervisor and ethics
  approval before Phase 1.
- Recordings and clones stay outside Git, under `TRUSTVOICE_DATA_ROOT`, and are deleted at the end
  of the study unless consent says otherwise. Only derived scores and features are committed.
- Clones are used only inside the experiment and never played to third parties.

## 9. What is needed to start

1. Full texts of PITCH and Deep-Fake CAPTCHA, to confirm the gaps in §3.
2. Supervisor agreement on the hypotheses and thresholds in §4.
3. A choice of open voice-conversion systems, after a licence check.
4. For Phase 1: ethics approval and participants.
