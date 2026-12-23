# TrustVoice Caller (Android)

A privacy-first phone app: calls, call log, messages, caller ID and spam filtering, with
on-device scam detection. The AI-voice check from the TrustVoice research code plugs in later
(see `docs/CALLING_APP_PLAN.md`).

Version 0.2. Native Kotlin, Android 10 (API 29) and later.


## Noise Cleaner (separate app)

`cleaner/` is an app (about 20 MB) with the noise filter alone: noisy voice in, clean voice out. Play the
built-in sample (people speaking in strong wind), any audio file, or the microphone: it cleans the sound
in real time, draws live spectrograms before and after, lets you hear either one, and shows how fast the
phone cleans. **Add test noise** puts artificial noise on a clean recording.

Its filter is the web page's (`frontend/noise_cleaner/README.md` has the scores): DPDFNet (dpdfnet4, Ceva,
Apache-2.0), run on the phone by ONNX Runtime (MIT), 60 ms delay plus the phone's audio buffers. A unit test
runs it on the windy sample. The TrustVoice app still uses the lighter GTCRN. The spectrogram and
the audio input are in `sound/`, shared by both apps. The release build is for 64-bit ARM phones.

    python3 scripts/noise_cleaner_web.py --prepare    # the filter and the windy sample, kept outside Git
    cd android && ./gradlew :cleaner:assembleRelease  # cleaner/build/outputs/apk/release/

Or, with an emulator running, build, install and open it: `bash scripts/android_demo.sh cleaner`.

It does not clean phone calls: see "Call audio".

## What works in this version

| Area | What it does |
|---|---|
| Phone app | Asks to become the default phone app. Places calls from the dialpad and the call log. Handles incoming and outgoing calls on its own call screen: answer, decline, end, mute and speaker. Shows a full-screen incoming-call alert. |
| Call log | Lists recent calls with contact names and a spam or blocked badge. Tap to call back; long-press to block and report, unblock, or add the number to contacts. |
| Caller ID | Shows the saved contact name, or "Not in your contacts". TRAI 1600-series (bank or government) and 140-series (promotional) numbers are shown with their official meaning. |
| Spam filtering | A call screening service checks the number before the phone rings. It uses your block list, your reports and withheld numbers. Automatic blocking is optional and off by default, with an adjustable threshold. Blocked calls still appear in the call log. |
| Messages | Asks to become the default SMS app. Shows the conversation list and threads, and sends and receives SMS. Long-press a message to delete it; the thread menu deletes the whole conversation or adds the sender to contacts. |
| Add to contacts | On the dialpad (10+ digits), the call screen, the call log menu and a message thread, for numbers not in your contacts. Opens the Contacts app's new-contact screen with the number filled in. |
| Scam phrase check during calls | On by default. Two speech recognisers (Vosk: `vosk-model-small-hi-0.22` for Hindi and Hinglish, `vosk-model-small-en-in-0.4` for Indian English; Apache-2.0, bundled in the APK) turn the call audio into text on the phone. The text is checked against the scam phrase lists and dropped. Strong claims flag on their own ("aap lottery jeet gaye ho", "aapka bank account hack ho gaya hai", "main cyber police se baat kar raha hoon", "digital arrest"). Weak ones need a second sign. A police or government claim from a number that is neither a contact nor a TRAI 1600 number is high risk. The call screen shows the result and a warning, and the phone vibrates. |
| Noise reduction | **Settings → Noise reduction** cleans an audio file or the microphone in real time, with live spectrograms before and after and a switch to hear either version. The call screen shows the same for the audio the app plays. The scam check always hears the original. Model: GTCRN (MIT), written in Kotlin (`sound/`), 0.14 MB, 32 ms delay plus the phone's playback buffer; a unit test holds it to the official model. SIM calls: see "Call audio"; the filter needs the caller's audio, and must be the one playing it. |
| Audio file check | On the call screen, **Check an audio file (demo)** plays a recording aloud and checks it as if it were the caller (see "Call audio" below). **Settings → Check a recording** checks a voice note or call recording without a call. |
| Family alerts | On a high-risk match in a call, every starred contact in the Contacts app gets one SMS: "TrustVoice family alert: Manav (98…) may be on a scam call right now. Caller: 98…. Detected: …. Time …. They were warned and stayed on the call. Please call Manav (98…) to check. If money or an OTP was shared, call 1930 (cyber crime helpline) …". By default only if you are still on the call 20 s after the warning; at most one alert per scam number per day and 3 a day; never for messages (same rules as the web phone). Your name and number for the message are set in Settings. **When to alert them**: 20 s (default), 10 s or right away. **Alert history** shows how many of the 3 daily alerts were used; tap to clear it. |
| Auto-end | Optional, off by default. Ends the call 4 s after a high-risk match, only if the caller is not a contact. |
| Scam phrases in messages | On by default. Flags messages from unknown senders that contain common Indian scam phrases: lottery, investment, police or court impersonation, KYC or OTP, urgent money, gold find, remote-access apps. Phrases are in English, Hinglish and Hindi, and matching runs on the phone. |
| Messages from contacts | A saved contact's message is flagged only if it makes a high-risk scam claim or asks for money urgently or on a new number ("mera phone kho gaya, is number pe paise bhejo"). It shows "Unusual for Papa: … Call Papa on their number to confirm …", because their account may have been hacked. Same rule as the web phone (`contactMoneyAsk`). |
| Show what it hears | Testing switch in Settings, off by default. Shows the recognised words on the call screen; never stored or sent. |
| Settings | Spam, scam and privacy switches, and the list of blocked numbers. |

## Privacy

- **No internet permission.** Nothing in this version can leave the phone.
- **Calls are never recorded.** The scam phrase check turns speech into text in memory, checks it against the phrase lists and keeps only the last two sentences while the call lasts. Nothing is written to storage or sent. The call screening service sees only the number.
- **Family alerts are ordinary SMS** sent from your SIM to the contacts you starred.
- **Everything stays on the phone.** The block list and reports are kept in a local database, and app backup is turned off.
- **Scam phrase checks keep no text.** They return only the matched category.

## Rules this app follows

- **TRAI number series.** TRAI has said that apps must not tag, filter or block calls from the
  1600 series. Promotional 140-series calls are controlled through the DND registry. The app
  therefore never blocks or labels either series as spam (see `spam/NumberRules.kt`). Re-check
  the current TRAI directions before release.
- **Call audio.** Android's audio-sharing rules let only privileged system apps (with
  CAPTURE_AUDIO_OUTPUT) or accessibility services capture audio during a SIM call; an ordinary
  app gets silence. iOS gives call audio to no app. The app listens on the microphone during
  calls and, if only silence arrives for 6 s, says so on the call screen. For demos, and until
  the audio route is decided, use **Check an audio file**.

## Not done yet

- AI-voice detection during calls: the model export, on-device runtime and audio route.
- Live call audio on SIM calls (see "Call audio" above). Not tested on a real phone yet: this
  build was checked with unit tests and a build only, as there was no Android device or emulator.
- Other Indian languages for the speech check (each needs its own model and phrases).
- A community spam database. It needs a server, a data source and a moderation process.
- MMS, group messages, editing contacts inside the app (it opens the Contacts app) and iOS.

## Build

You need JDK 17 or later and the Android SDK (platform 35, build-tools 35). The Hindi and
Indian-English speech models are bundled from the data folder, not from Git. Fetch them once (it lands in
`$TRUSTVOICE_DATA_ROOT`, default `~/trustvoice-data`):

```bash
bash scripts/fetch_vosk_model.sh
cd android
echo "sdk.dir=/path/to/Android/sdk" > local.properties
./gradlew testDebugUnitTest assembleDebug
```

The APK is written to `app/build/outputs/apk/debug/app-debug.apk`. Install it with
`adb install -r`, open TrustVoice and tap **Set up**: accept the phone app role, then the SMS
app role, then the permissions (including the microphone). Without the models the app still
builds; the call screen then says the models are missing. The debug APK is about 140 MB because
it holds both models and the speech library for all four CPU types.

## Demo on the Android emulator (no phone needed)

**Quickest way:** with Android Studio installed and one virtual phone created (Tools > Device
Manager > + > Pixel 8 > API 35), run from the repository root:

```bash
bash scripts/android_demo.sh
```

It downloads the speech models, starts the emulator, builds and installs the app, grants its
permissions, makes it the default phone and SMS app where the emulator allows, and adds a starred
contact "Papa" (5556). Then `bash scripts/android_demo.sh sms` sends a scam SMS,
`bash scripts/android_demo.sh audio` puts a scam-call recording (macOS voices) in Downloads, and
`bash scripts/android_demo.sh call` rings the emulator from a scam number. The manual steps follow.

1. In Android Studio, create a Pixel device with a recent system image and start it. Install
   the APK: `adb install -r app/build/outputs/apk/debug/app-debug.apk`.
2. Open TrustVoice and tap **Set up** until the banner disappears.
3. In the Contacts app add a family member and tap the star. With a second emulator running,
   use its number (for example `5556`) and it receives the SMS for real.
4. In TrustVoice settings, set your name and number for the alert.
5. Record yourself saying a few scam lines in Hindi, Hinglish or English, for example "Main
   cyber police se baat kar raha hoon. Aapka bank account hack ho gaya hai. OTP bataiye." or
   "Your account has been blocked, share the OTP." Drag the file onto the emulator window; it is
   saved to Downloads.
6. Emulator **⋯ → Phone → Call device** from `9876500001`. Answer in TrustVoice.
7. The scam card shows "Listening", then probably "No call audio is reaching the app", because
   the emulator follows the same call-audio rule as a phone. Tap **Check an audio file (demo)**
   and pick your recording. It plays, the card turns to "Possible scam", the warning appears and
   the SMS goes to the starred contact. Open **Messages** to see it in the sent thread.

## Code layout

```
app/src/main/java/com/trustvoice/app/
  call/    InCallService, call screen, call screening, CallManager, ScamCallSession
  spam/    NumberRules (TRAI series), SpamDecider (pure logic), SpamStore (local DB), CallerCheck
  scam/    ScamPhraseMatcher (pure logic); ScamPhrases is generated from the web phone's logic.js
           by scripts/export_scam_phrases.mjs, so both apps use one phrase list
  speech/  Vosk model, microphone and audio-file feeds, Resampler, ScamListener (pure logic)
  alert/   FamilyAlert (starred contacts, SMS), AlertText (message)
  sms/     receive, store, send, thread screen, default-SMS-role services
  voice/   SyntheticVoiceDetector interface (not wired yet)
  ui/      dialpad, call log, messages, settings, blocked numbers
```

The unit tests in `app/src/test` cover the pure logic: number rules, spam decisions, scam
phrases (the same sentences as the web phone tests), the rolling speech listener, the resampler
and the alert text.
