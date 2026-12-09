# TrustVoice Caller (Android)

A privacy-first phone app: calls, call log, messages, caller ID and spam filtering, with
on-device scam detection. The AI-voice check from the TrustVoice research code plugs in later
(see `docs/CALLING_APP_PLAN.md`).

Version 0.1. Native Kotlin, Android 10 (API 29) and later.

## What works in this version

| Area | What it does |
|---|---|
| Phone app | Asks to become the default phone app. Places calls from the dialpad and the call log. Handles incoming and outgoing calls on its own call screen: answer, decline, end, mute and speaker. Shows a full-screen incoming-call alert. |
| Call log | Lists recent calls with contact names and a spam or blocked badge. Tap to call back; long-press to block and report, or to unblock. |
| Caller ID | Shows the saved contact name, or "Not in your contacts". TRAI 1600-series (bank or government) and 140-series (promotional) numbers are shown with their official meaning. |
| Spam filtering | A call screening service checks the number before the phone rings. It uses your block list, your reports and withheld numbers. Automatic blocking is optional and off by default, with an adjustable threshold. Blocked calls still appear in the call log. |
| Messages | Asks to become the default SMS app. Shows the conversation list and threads, and sends and receives SMS. |
| Scam phrases | Optional, off by default. Flags messages from unknown senders that contain common Indian scam phrases: lottery, investment, police or court impersonation, KYC or OTP, urgent money, gold find, remote-access apps. Phrases are in English, Hinglish and Hindi, and matching runs on the phone. |
| Settings | Spam, scam and privacy switches, and the list of blocked numbers. |

## Privacy

- **No internet permission.** Nothing in this version can leave the phone.
- **Calls are never recorded or transcribed.** The call screening service sees only the number.
- **Everything stays on the phone.** The block list and reports are kept in a local database, and app backup is turned off.
- **Scam phrase checks keep no text.** They return only the matched category.

## Rules this app follows

- **TRAI number series.** TRAI has said that apps must not tag, filter or block calls from the
  1600 series. Promotional 140-series calls are controlled through the DND registry. The app
  therefore never blocks or labels either series as spam (see `spam/NumberRules.kt`). Re-check
  the current TRAI directions before release.
- **Call audio.** Android does not give third-party apps the other person's audio on SIM calls,
  and iOS gives it to no app. The AI-voice check is therefore shown as "not available on SIM
  calls yet" until the audio route is decided.

## Not done yet

- AI-voice detection during calls: the model export, on-device runtime and audio route.
- Scam phrase spotting on call audio, which needs a small on-device keyword spotter.
- Automatic ending of high-confidence scam calls, which depends on the two items above.
- A community spam database. It needs a server, a data source and a moderation process.
- MMS, group messages, contacts editing and iOS.

## Build

You need JDK 17 or later and the Android SDK (platform 35, build-tools 35).

```bash
cd android
echo "sdk.dir=/path/to/Android/sdk" > local.properties
./gradlew testDebugUnitTest assembleDebug
```

The APK is written to `app/build/outputs/apk/debug/app-debug.apk`. Install it with
`adb install -r`, open TrustVoice and tap **Set up**: accept the phone app role, then the SMS
app role, then the permissions.

## Code layout

```
app/src/main/java/com/trustvoice/app/
  call/    InCallService, call screen, call screening, CallManager
  spam/    NumberRules (TRAI series), SpamDecider (pure logic), SpamStore (local DB), CallerCheck
  scam/    ScamPhraseMatcher (pure logic)
  sms/     receive, store, send, thread screen, default-SMS-role services
  voice/   SyntheticVoiceDetector interface (not wired yet)
  ui/      dialpad, call log, messages, settings, blocked numbers
```

The unit tests in `app/src/test` cover the pure logic: number rules, spam decisions and scam phrases.
