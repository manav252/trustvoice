# Calling app with AI-voice and scam detection: plan and status

This document maps the project brief to what is built, what is next and what is blocked. The
app lives in `android/`. The detector research lives in the rest of this repository.

## Decisions so far

- **Build order:** the phone app comes first. How the app gets the caller's audio is decided last.
- **Scam types:** on-device phrase spotting. Fixed phrase lists only: no transcript is kept and
  nothing is sent. Off by default.
- **Technology:** native Android in Kotlin. The phone app role, call screening, SMS and audio
  capture all need native code anyway. iOS can follow as a reduced version, because iOS allows
  no dialer, SMS app or call audio access.

## Brief against status

| Brief item | Status | Where |
|---|---|---|
| Make and receive calls | Built (v0.1) | `call/` |
| Call history and logs | Built | `ui/CallLogFragment.kt` |
| Messaging | Built: SMS only, no MMS | `sms/` |
| Caller identification | Built: contacts and TRAI series. No community database | `spam/CallerCheck.kt` |
| Spam number detection and auto-filtering | Built: local block list, reports, withheld numbers, threshold | `spam/`, `call/TvCallScreeningService.kt` |
| User controls for filtering and thresholds | Built | `res/xml/settings.xml` |
| Scam classification, number-based | Partly: local signals only | `spam/SpamDecider.kt` |
| Scam classification, phrase-based | Built in both apps: SMS and call speech (Vosk Hindi and Indian English on the device), one shared phrase list, unknown-number authority rule. Android gets live SIM-call audio only through a privileged or accessibility route, so it also checks audio files | `scam/`, `speech/`, `docs/WEB_PHONE.md` |
| Family alerts to favourites | Android: SMS to starred contacts with the caller's number. Web phone: encrypted in-app message | `alert/`, web phone |
| AI-voice detection within 5 s, on device | Android: interface only. Web phone: working in-browser on WebRTC calls, first result after about 4.6 s of audio | `voice/`, `docs/WEB_PHONE.md` |
| Alert on suspicious voice | Android: placeholder card. Web phone: warning and optional auto-end | `call/InCallActivity.kt`, web phone |
| Auto-end high-confidence scam calls | Both apps: optional, only for callers not in contacts | settings |
| Local processing, no audio to servers | Built: the app has no internet permission | manifest |
| End-to-end encryption | SIM calls and SMS cannot be encrypted by an app. Web phone: WebRTC calls (DTLS-SRTP) and ECDH + AES-GCM messages | web phone |
| Lightweight model (quantised, small RAM, battery) | Not yet | see Phase 3 |

## Phases

1. **Phone app (done, v0.1).** Dialer, call log, SMS, caller ID, spam filtering, scam phrases on
   SMS, settings, privacy by construction.
2. **Hardening.** Test on 3–4 real phones (one cheap Android, one Samsung, one Pixel, one
   Xiaomi), because OEM dialer behaviour differs. Then add contacts, search, call blocking
   history, MMS and Hindi UI strings.
3. **On-device voice model (started).**
   - aasist5 exported to ONNX: 1.6 MB, scores match PyTorch to 1.4e-6, and it runs in the
     browser web phone (`docs/WEB_PHONE.md`). Next: the same file in ONNX Runtime Mobile on Android.
   - Export the detector to ONNX or LiteRT.
   - Quantise it to int8. Dynamic int8 was tried and rejected: scores up to 3.8 off, and slower.
   - Measure size, RAM, latency and battery on a mid-range phone.
   - Target a verdict after 5 s of speech.
   - aasist5 is small. The XLS-R model is about 300 M parameters, too large for phones without
     distillation.
   - Our scenario bench shows aasist5 misses most fakes under phone noise suppression and in a
     car. A phone-audio fine-tune is needed before a real alert is trustworthy.
4. **Call audio route.** This is the deferred decision. The options are below.
5. **Call-audio scam phrases (built, untested on real calls).** Vosk Hindi recognition in the
   browser and on Android, feeding the same phrase matcher. Next: test on real recorded calls and
   on a real phone. Indian English added next to Hindi; other Indian languages later.
6. **Community spam database.** Optional: it needs a server, consent, abuse handling and
   compliance with the TRAI rules above.

## Call audio route (deferred)

Android keeps the other party's SIM-call audio for privileged system apps. Google Play has also
barred apps from using the Accessibility API for call recording since 2022. iOS has no API for
cellular call audio at all.

| Route | Automatic? | Play Store | Notes |
|---|---|---|---|
| Speakerphone + microphone | No: the user turns on the speaker | Yes | Android's audio-sharing rules give ordinary apps silence while a SIM call is active, so this probably does not work without the accessibility route below. To be tested on real phones |
| Accessibility service | Yes, once the user enables it | Not for this use (Play barred accessibility call recording in 2022) | Android lets accessibility services capture audio during calls. Possible for a sideloaded demo build; Android 13+ adds extra steps for sideloaded apps |
| In-app encrypted calls (WebRTC) | Yes, for app-to-app calls | Yes | Full audio and true end-to-end encryption, but scammers will not call through our app |
| Phone maker or operator partnership | Yes | Pre-installed | The route Google takes with its own on-device scam detection on Pixel phones |
| Shared voice notes and recordings | User shares a file | Yes | Covers WhatsApp voice-note scams |

## Previous student work

The brief mentions earlier work by a student. It is not in this repository. Link it here once
found, and compare it before Phase 3.
