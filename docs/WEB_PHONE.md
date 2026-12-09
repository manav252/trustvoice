# Web phone

A browser version of the TrustVoice calling app, for testing without an Android phone. It runs
from the existing backend at `/phone`. Two browser tabs, or two devices on the same network,
can call and message each other, with the AI-voice check running in the browser.

## What it does

| Feature | How |
|---|---|
| Calls | Browser to browser over WebRTC (encrypted by DTLS-SRTP). Audio goes directly between the two browsers. No STUN or TURN servers are used, so the browsers must be on the same computer or network. |
| AI-voice check during calls | Each side checks the *other* person's voice. The aasist5 model, exported to ONNX, runs in a Web Worker with ONNX Runtime Web. The first result comes after one 4.04 s window of speech, then updates every 2 s using the mean of the last 5 window scores (the research live rule). A warning is shown when the voice looks AI-generated, and the call can optionally be ended automatically after two "synthetic" results in a row. |
| Check a recording | Upload a voice note. It is decoded at 16 kHz and scored with the research file rule (median of windows) in the browser; nothing is uploaded. |
| Messages | End-to-end encrypted: ECDH P-256 key agreement, then AES-GCM. The server relays ciphertext only and shows a safety number to compare. A key change triggers a warning (trust on first use). |
| Scam phrases | The same phrase lists as the Android app, checked on received messages from numbers not in your contacts. |
| Caller ID and spam | The same rules as the Android app (`logic.js` is a port of `SpamDecider`, `NumberRules` and `ScamPhraseMatcher`): contacts, block list, reports, auto-block threshold and the TRAI 1600/140 exemptions. |
| Call log and contacts | Stored only in that browser, per number. |

What the server sees: the numbers that are online, call set-up messages (SDP), and encrypted
messages for offline numbers, held in memory only. It never receives call audio or message text.

## Run it (Mac or Linux)

You need the project environment, the aasist5 weights already set up for the main app
(`scripts/fetch_aasist.sh`), and `onnx` installed.

```bash
git fetch origin && git checkout android-app
pip install onnx==1.23.2
bash scripts/fetch_web_vendor.sh                 # ONNX Runtime Web, about 15 MB, gitignored
python scripts/export_aasist5_onnx.py            # writes $TRUSTVOICE_DATA_ROOT/models/aasist5_onnx/
uvicorn backend.app.main:app --port 8000
```

Then open `http://localhost:8000/phone` in two tabs. Give each tab a different number, for
example 9000000001 and 9000000002, and call one from the other.

Two tabs on one computer share the same microphone. To hear what a cloned-voice call looks like,
set **My voice in the call** to *Play an audio file* in the calling tab and choose a synthetic
clip. Use headphones to avoid echo.

A second device on the same Wi-Fi can open `http://<your-mac-ip>:8000/phone`. Browsers allow
the microphone only on `localhost` or HTTPS, so on a plain-HTTP second device either use the
audio-file voice source or answer without a microphone (receive only).

## Results so far (automated two-browser test, this server)

| Check | Result |
|---|---|
| Browser vs Python, same files | Real clip median score 14.0119 vs 14.0117; fake clip −2.2628 vs −2.263. The ONNX export differs from PyTorch by at most 1.4e-6. |
| Model | 1.6 MB, 297,866 parameters. About 0.48 s per 4 s window in headless Chromium on 4 threads (1.3 s single-threaded). 83 ms in native ONNX Runtime on the server CPU. |
| Live call, fake clip as the caller's voice | First result about 4.6 s after the caller's audio started ("Possible AI voice"), warning shown. Chance human 28 %; the same file scored 1 % as a recording. |
| Live call, real clip as the callee's voice | "Sounds human", chance human 95 %. |
| Messages | Delivered encrypted; scam phrases flagged; both sides show the same safety number. |

The gap between 28 % live and 1 % as a file is the call path. The browser applies echo
cancellation, noise suppression and automatic gain to microphone input, and Opus compresses it.
The scenario bench found the same weakness: aasist5 loses accuracy under phone-style processing.
This is one clip pair, not an evaluation; it shows the pipeline works, not how accurate it is.

## Limits

- **SIM calls are not covered.** This web phone only covers calls made through it. Calls from ordinary phone numbers still need one of the call-audio routes in `CALLING_APP_PLAN.md`.
- **No NAT traversal.** Calls across different networks would need STUN and TURN servers.
- **Wideband calibration only.** Narrowband routing for recordings is not implemented in the browser yet.
- **Shared browser storage.** Keys are kept in localStorage, so anyone with access to the browser profile can read them.
- **The int8 quantised model is not used.** It scored up to 3.8 off the float model and ran slower, so it was rejected.

## Files

```
backend/app/api/phone.py               signalling and message relay, model and vendor files
backend/app/static/phone/index.html    screens
backend/app/static/phone/app.js        calls, messages, contacts, settings, call log
backend/app/static/phone/logic.js      spam, scam, calibration and window rules (port of the Android logic)
backend/app/static/phone/detector.js   live and recording AI-voice checks
backend/app/static/phone/detector-worker.js   ONNX Runtime Web inference
backend/app/static/phone/capture-worklet.js   audio capture from the call
scripts/export_aasist5_onnx.py         ONNX export with parity check
scripts/fetch_web_vendor.sh            ONNX Runtime Web download (pinned, integrity-checked)
backend/tests/test_phone.py            relay tests
tests/js/phone_logic.test.mjs          logic tests (node --test tests/js/*.test.mjs)
```
