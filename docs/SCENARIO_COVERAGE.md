# Scenario Coverage Before End-to-End Deployment

Goal: before TrustVoice is deployed end to end, list the everyday situations it will meet and
show, for each one, whether we have **measured** it, only **simulated** it, or not tested it.
The app may only make claims about scenarios with measured evidence. Everything else is shown
to the user as "untested for this kind of audio".

Status key:

- **Measured (real):** real recordings of this scenario, scored by the app.
- **Simulated:** corpus audio passed through a software model of the scenario (for example a
  codec round trip). Useful, but not the real path.
- **Corpus only:** covered by a public dataset that is near the scenario, not the scenario itself.
- **Untested:** no evidence.

Numbers are for the deployed detector (`aasist5`) unless stated; see `docs/MODEL_BENCHMARK.md`.

## 1. Who uses it, for what

| # | Daily-life use case | Typical audio | Main risk |
|---|---|---|---|
| U1 | "Family emergency" call: a cloned relative asks for money | Mobile call, distressed voice, noise | Missed fake, so money is lost |
| U2 | Bank / OTP / KYC fraud call | Mobile call or WhatsApp call, scripted | Missed fake |
| U3 | Boss or colleague asks for an urgent transfer | WhatsApp voice note or call, office noise | Missed fake |
| U4 | Forwarded voice note ("listen to what he said") | WhatsApp voice note, re-forwarded, re-encoded | Missed fake, or a real person wrongly accused |
| U5 | Public clip of a politician or celebrity | Social media video, background music | Wrongly accusing a real clip |
| U6 | Checking your own voice (consented testing, demos) | Laptop or phone mic | Low trust if real voices come out "synthetic" |
| U7 | A child (or an elderly or unwell person) picks up and shares details | Any call | The listener cannot judge a percentage or a warning; harm happens during the call |

U5 and U6 make the cost of a **false alarm** (a real voice called fake) as important as a
missed fake. The three-way verdict (with "inconclusive") is kept for that reason.

## 2. Channels: how the audio reaches the app

| # | Channel | What happens to the audio | Status | Evidence so far |
|---|---|---|---|---|
| C1 | Recorded directly on a laptop or phone | Mic colouring, room | **Measured (real)**, 1 speaker | T7 pilot1: clones 10/10 "likely synthetic"; real voice 7/10 inconclusive, 3/10 "likely synthetic" |
| C2 | Normal mobile call (2G/3G, GSM / AMR-NB, 8 kHz) | Narrowband codec, packet loss | **Simulated** (GSM-FR, G.711) | GSM-FR: spoofs caught 42 % (75 % clean), EER 28.5 %. AMR-NB untested |
| C3 | VoLTE / HD call (AMR-WB, EVS, 16 kHz) | Wideband codec | **Untested** | (closest: G.722 simulated, EER 17.1 %) |
| C4 | WhatsApp / Telegram call | Opus, network adaptation, echo cancelling | **Simulated** (Opus) | Opus 12 kbit/s narrowband: spoofs caught 38 %; Opus 24 kbit/s wideband: 71 % |
| C5 | WhatsApp voice note, possibly forwarded many times | Opus, re-encoded each forward | **Simulated** (Opus 24k ×3) | aasist5 catches 48 % of fakes (81 % single encode); w2v2 99 % |
| C6 | Zoom / Meet / Teams | Opus + noise suppression + automatic gain | **Untested** | — |
| C7 | Speakerphone, or a recording played from another device (replay) | Loudspeaker + room + second mic | **Untested** | Planned: replay pilot1 clones |
| C8 | Bluetooth headset or car | SBC / mSBC, 16 kHz | **Simulated** (mSBC; car noise + mSBC) | mSBC alone: no loss. Car noise + mSBC: aasist5 flags 95 % of real voices |
| C9 | Social media (Instagram, YouTube, reels) | AAC/MP3, music, editing | **Corpus only** (In-the-Wild) | In-the-Wild: EER 26.8 %; 59 % of real voices called "likely synthetic" |
| C10 | Voicemail / IVR | Narrowband, strong compression | **Untested** | — |

For U7 a verdict on a page is not enough:
- **Plain warning:** the warning must be a plain one on the call screen ("this voice may be AI; do not share codes or money").
- **Guardian alert:** a trusted adult may need an alert.
- **Real scammers:** many scam calls use a real human voice, which a deepfake detector correctly calls real. Scam-intent cues in the conversation (asking for an OTP, money or secrecy) are a separate detector the product would need.
- **Legal:** recording or analysing a call with a minor needs a legal check on children's data and consent (for example India's DPDP Act, 2023) before any trial.

## 2b. Devices: what records the audio

Each device has its own microphone, noise suppression and, over Bluetooth, its own codec. A
detector can mistake that processing for synthesis (a false alarm) or have it hide a fake.

| # | Device | What changes | Status |
|---|---|---|---|
| D1 | MacBook / laptop mic | Mic colouring, room | **Measured (real)**, 1 speaker (pilot1) |
| D2 | Android phones (cheap and flagship) | Different mics, noise suppression per maker | Untested |
| D3 | iPhone | Voice isolation, wind reduction | Untested |
| D4 | AirPods and other Bluetooth earbuds | Beamforming, heavy noise suppression; Bluetooth call codec (narrowband or 16 kHz wideband) | Codec only simulated (mSBC: no loss); noise suppression untested |
| D5 | Wired earphones with mic | Cheap capsule, cable noise | Untested |
| D6 | Car Bluetooth / smart speaker | Far-field mic, echo cancelling | Untested |
| D7 | Landline / feature phone | Narrowband, old codecs | Untested |

T7 already records the device per clip (`device` column), so results can be reported per
device once several devices are collected. Plan step 2 should cover at least D1–D4.

## 3. Acoustic conditions

| # | Condition | Status | How to cover |
|---|---|---|---|
| A1 | Quiet room | Measured (C1 pilot) | — |
| A2 | Street, traffic, market | **Simulated** (babble, pink, white, street call) | Babble: aasist5 misses most fakes; steady noise: flags most real voices. Record real next |
| A3 | Inside a car, bus or train | **Simulated** (car noise + mSBC) | aasist5 flags 95 % of real voices; w2v2 19 % |
| A4 | TV / music in the background | Untested | Same; In-the-Wild partly |
| A5 | Echoey room or hall | **Simulated** (synthetic RT60 0.3 s, 0.8 s) | Small loss at 0.3 s; moderate at 0.8 s |
| A6 | Wind, outdoor phone | Untested | Record real |
| A7 | Very loud, clipped or very quiet audio | **Simulated** (+20 dB clip, −30 dB) | Both hurt badly; loudness normalisation needed |

## 4. Speaker and speech conditions

| # | Condition | Status | Note |
|---|---|---|---|
| S1 | Clip shorter than 4 s | **Simulated** (2 s, 1 s) | 1 s: 35 % (aasist5) / 54 % (w2v2) of real voices flagged. Show a "too short" note under 2 s |
| S2 | Long call where only part is fake (spliced) | **Untested** | The live check judges about the last 12 s; needs a partial-fake test set |
| S3 | Distressed, crying, shouting, whispering (scam style) | Untested | Collect acted emotional speech, with consent |
| S4 | Children, elderly speakers | Untested | Consent rules are stricter for children |
| S5 | Indian English accents | Measured, 1 speaker (pilot1) | More participants needed |
| S6 | Hindi | **Spoof only:** 19 % of Hindi fakes caught | No real Hindi yet, so no false-alarm rate |
| S7 | Code-mixed Hinglish | Untested | Common in real calls |
| S8 | Other Indian languages (Marathi, Gujarati, Tamil, ...) | Untested | Kathbath access is still pending |
| S9 | Two people talking or overlapping | Untested | The app assumes one main speaker |
| S10 | Singing or music-only audio | Untested | Show "not speech" instead of a verdict |

## 5. Kinds of fake

| # | Attack | Status | Evidence |
|---|---|---|---|
| F1 | Older TTS / voice conversion (ASVspoof 2019–2024 systems) | Corpus | ASVspoof 5: spoofs caught 75.7 %, EER 15.6 % |
| F2 | Zero-shot voice clone from a short sample (2025 open models, e.g. Qwen3-TTS) | **Measured (real), 1 speaker** | pilot1: aasist5 ranked 96 % of pairs correctly; XLS-R only 26 % |
| F3 | Other open cloning models (XTTS v2, F5-TTS, OpenVoice, ...) | XTTS v2: Hindi only (IndicSynth) | Licences to verify per model before use |
| F4 | Commercial cloning services | Untested | Terms of service and consent to check first |
| F5 | Real-time voice conversion during a live call (RVC-style) | **Untested** | High risk for U1–U3 |
| F6 | Replay of a genuine recording of the person | **Untested** | Not synthetic; needs a liveness check, not only a deepfake detector |
| F7 | Partial fake: real call with fake words spliced in | **Untested** | See S2 |
| F8 | Laundered fake: re-recorded, noise added, re-encoded | Untested | C7 + A2–A7 cover it |

## 6. What this means

- **Measured with real audio:** one speaker on one laptop mic against one cloning model.
  Everything else is simulated, corpus-only or untested.
- **Biggest gaps for daily-life use:**
  1. real phone and WhatsApp audio (C2–C5);
  2. replay through a speaker (C7);
  3. real-time voice conversion (F5);
  4. partial fakes (F7);
  5. real Hindi and Hinglish speech (S6–S7).
- **Known weak points already measured:**
  - phone codecs halve the share of fakes caught (75 % → 38–52 %);
  - real voices on social media are often called synthetic (59 % on In-the-Wild);
  - Hindi fakes are mostly missed (19 %).
- **Scenario bench (simulated, 2026-12-07; numbers in `docs/MODEL_BENCHMARK.md`):**
  - aasist5 holds up only on clean or lightly compressed wideband audio;
  - steady noise makes it flag most real voices, crowd noise makes it miss most fakes;
  - very quiet or clipped input breaks both detectors;
  - w2v2_aasist is more robust on ASVspoof 5 but never flags the pilot1 clones.

## 7. Plan to close the gaps, in priority order

| Step | What | Covers | Needs |
|---|---|---|---|
| 1 | Replay the pilot1 clones through a speaker into the live check and a phone | C7, F8 | Nothing new; can start now |
| 2 | T7 collection: about 10 or more consenting participants × channels C1, C2, C4, C5 (real calls and voice notes), real clips and clones sent through the same channel | C1–C5, S5 | Participants, consent forms, retention decision |
| 3 | Noise and room simulation on ASVspoof 5 and T7 (noise, reverberation, clipping) | A2–A7 | Noise and room-response datasets with clear licences |
| 4 | Add more generators to the clone set (open models with checked licences); generate Hindi and Hinglish clones | F2, F3, S6, S7 | Licence check per model |
| 5 | Partial-fake and real-time conversion test sets | F5, F7, S2 | Tooling; consent |
| 6 | Fine-tune XLS-R + AASIST with codecs, noise, and recent generators (Kaggle) | All of the above | Data from steps 2–5 |
| 7 | Per-channel calibration from T7 calibration participants (never the test participants) | C1–C5, U6 | Step 2 |

## 8. End-to-end system (target)

```
user audio ──► input (upload, live mic, shared voice note, call recording)
          ──► checks (length, speech present, channel: wideband / narrowband)
          ──► detector(s) per 4 s window
          ──► per-channel calibration ──► verdict + chance real + "tested / untested" note
          ──► optional speaker check (consented references)
          ──► audio deleted; only the verdict is kept in the page
```

Already built:
- the upload and live check on the web page;
- channel routing between wideband and phone audio;
- calibration and the three-way verdict;
- the speaker check;
- deletion of audio on the server;
- a Docker image, and the Hugging Face Spaces guide (`docs/deployment.md`).

Still to build for deployment:
- HTTPS hosting (Spaces approval is pending);
- importing shared WhatsApp voice notes and call recordings;
- a "not speech" / "too short" gate;
- a per-scenario "tested / untested" note in the verdict;
- usage monitoring without storing audio.

Release gate: the app is released for a scenario only when T7 has a measured result for it,
and the result is shown in the page's caveats.

## 8b. Two products on one engine (decided 2026-12-07: both)

The supervisor wants both an everyday-user product and a business product. They share one
detection engine (the current backend: detectors, channel routing, calibration, verdict) and
differ in how audio arrives and what the user sees.

| | Everyday users (family, children, elderly) | Businesses (banks, call centres, KYC) |
|---|---|---|
| Use cases | U1, U4, U6, U7 | U2, U3 |
| How audio arrives | Shared voice notes and recordings; the live check; later the call itself | Call audio streamed from their phone system (SIP / contact-centre platform), or recordings in batches |
| Main channel | Mobile and WhatsApp audio, many devices (D1–D7) | Narrowband call-centre audio (C2), a few known setups |
| What the user sees | A plain warning, no numbers; an optional alert to a guardian | Chance real, scores, per-call audit record, dashboards |
| Calibration | Per channel and device, from T7 | Per client, fitted on that client's own consented calls |
| Extra detector needed | Scam-intent cues (OTP, money, secrecy) | Replay and liveness (F6), speaker check against enrolled customers |
| Privacy | Personal and children's data (DPDP Act); audio never stored | Client contract and data-processing agreement; retention set by the client |

Platform limits that shape the everyday product:
- **iPhone:** iOS gives apps no access to the audio of a normal phone call.
- **Android:** recent versions keep call audio for system and dialler apps.
- **What that leaves:**
  - analysing shared voice notes and recordings;
  - the speakerphone with the live check;
  - becoming the phone's dialler app;
  - integration with a mobile operator (the route some call-protection apps take).

Verify the current platform rules before building the call feature.

Order:
1. **Engine first:** close the gaps in §7. Both products need them.
2. **Business pilot:** one partner, streamed calls, narrowband. Audio access is simpler and
   consented by contract.
3. **Everyday app:** start with shared voice notes, recordings and the live check, plus plain
   warnings; then decide on the call route.

## 9. Decisions needed (owner / supervisor)

1. **Priority use cases:** which of U1–U6 is the first deployment for?
2. **Participants:** how many, recruited how, and the retention period for their recordings.
3. **Platforms:** both products (decided); still open: Android app first or web first, and which call route (see §8b).
4. **Commercial cloning services (F4):** allowed for testing or not.
5. **Real-time voice conversion (F5) and replay (F6):** in scope for version 1 or later.
