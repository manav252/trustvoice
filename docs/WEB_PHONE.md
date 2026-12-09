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
| Add to contacts | Unknown numbers get an "Add to contacts" button on the call screen, in the chat, in the call log and on the keypad. |
| Testing aid | Settings, "Show what the scam check hears": shows the recognised words live on the call screen, to check microphone and recogniser. Never stored. Off by default. |
| Delete messages | Hover a message and choose Delete, or the bin icon to delete a whole conversation. Deletes from this browser only; the other phone keeps its copy, as with SMS. |
| Numbers | 10 digits, as in India. Pasting +91 98765 43210 or 098765 43210 keeps the 10 digits. |
| Computer keyboard | On a computer the keypad takes digits, Delete, Return (call) and Esc (clear). Typing a digit on another tab opens the keypad. |
| Scam phrases in messages | Checked on received messages from numbers not in your contacts. Messages from saved contacts are flagged only for strong signs (asks for an OTP or PIN, lottery win, police threat...) or a money request that is urgent or to a new number ("mera phone kho gaya, is number pe 5000 bhejo"). That warning is gentler: "Unusual for Papa, call them on their number to confirm", since their account may have been hacked. |
| Scam phrases in calls | The caller's speech is recognised in the browser by two Vosk recognisers on the same audio (vosk-browser 0.0.8; `vosk-model-small-hi-0.22` for Hindi and Hinglish, 42 MB, and `vosk-model-small-en-in-0.4` for Indian English, 36 MB; all Apache-2.0) and matched against the phrase lists in `logic.js`. Each recogniser keeps only its last two sentences in memory; nothing is stored or sent. |
| AI voice vs scam | An AI voice alone is not treated as a scam: companies use automated calls for deliveries and bills. It only gets a calm "AI voice" label on the voice card (from a TRAI 1600/140 line: "registered business line"). Scam words get the warning, the family alert and optional auto-end; an AI voice plus any scam sign gets the strongest warning. An OTP request that mentions a delivery or parcel adds: "Only give a delivery OTP to the agent at your door, never on a call or message." |
| Family alerts | Star contacts as favourites. When a call is flagged as a possible scam (scam words, or an AI voice together with any scam sign), each favourite gets one end-to-end encrypted message with your name and number, the caller's number, what was detected, the time and what to do (call you; if money or an OTP was shared, call the 1930 cyber crime helpline or report at cybercrime.gov.in and ask the bank to block the account). To keep alerts rare enough to be taken seriously: by default only if you are still on the call 20 s after the warning (settable to 10 s or "right away"), never for messages, at most one per scam number per day and at most 3 a day. The caller is never alerted about their own call. The call screen always says whether favourites were alerted and, if not, why; Settings shows the alerts of the last 24 hours and can clear them for a new test. |
| Caller ID and spam | The same rules as the Android app (`logic.js` is a port of `SpamDecider`, `NumberRules` and `ScamPhraseMatcher`): contacts, block list, reports, auto-block threshold and the TRAI 1600/140 exemptions. |
| Call log and contacts | Stored only in that browser, per number. |

What the server sees: the numbers that are online, call set-up messages (SDP), and encrypted
messages for offline numbers, held in memory only. It never receives call audio or message text.

## Scam phrase rules

Phrases live in `logic.js` (`PHRASES`), in Latin and Devanagari spelling, grouped by category:
lottery or prize, bank account / KYC / OTP, police or government impersonation, urgent money,
investment, gold or treasure finds, remote-access apps.

- A **strong** phrase on its own makes the call high risk (for example "aap lottery jeet gaye
  ho", "aapka bank account hack ho gaya hai", "main cyber police se baat kar raha hoon",
  "digital arrest").
- **Weak** phrases ("OTP", "jaldi paise bhejo") make it high risk only together with a second
  category; alone they show "Be careful".
- **Word combinations** catch claims said in many ways: an account word (account, khata, card,
  ATM, KYC, UPI) within four words of a trouble word (hack, block, band, freeze, suspend, fraud,
  expire, kat) is a weak sign, and a strong one with "aap / aapka / your" next to it. So "aapka
  account band ho gaya hai", "aapke khate se paise kat gaye" and "your account has been blocked"
  are all high risk. "SIM band / block" works the same way.
- **Spelled-out letters** from the English recogniser are joined ("o t p" becomes "otp", "k y c"
  becomes "kyc").
- **Service cut-off threats** ("your number will be disconnected", "bijli kat jayegi") are their
  own category.
- **Asking for an OTP, PIN, CVV or password** is high risk on its own ("otp dijiye", "UPI PIN
  enter karo"), unless it is negated, as in a bank's own warning ("OTP kisi ke saath share mat
  karna", "never share your OTP"). Bare "OTP", "KYC", "UPI" or "debited" are not signs, so genuine
  bank OTP and debit messages stay quiet.
- **QR code or fee to receive money**, **Aadhaar misuse** and **"hacked" with "account"** are
  their own word combinations.
- **Caller context:** any police, court or government claim from a number that is not in your
  contacts and not a TRAI 1600 number is high risk, because real agencies do not call from
  random mobile numbers.
- `tests/scam_sentences.tsv` holds the shared test sentences (30 scam, 24 everyday); the web
  and Android tests must give the expected level for every one.
- Phrases must start at a word boundary, so "otp" does not match inside other words.

## Run it (Mac or Linux)

You need the project environment, the aasist5 weights already set up for the main app
(`scripts/fetch_aasist.sh`), and `onnx` installed.

```bash
git fetch origin && git checkout android-app
pip install onnx==1.23.2
bash scripts/fetch_web_vendor.sh                 # ONNX Runtime Web and vosk-browser, gitignored
bash scripts/fetch_vosk_model.sh                 # Hindi and Indian-English speech models, 78 MB, MD5-checked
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

Scam phrases and family alerts (three browsers: caller, callee, a favourite):

| Check | Result |
|---|---|
| Recognised text, 30 scam and 15 normal Hindi sentences (Piper TTS voices) | 30/30 scam sentences flagged (27 high risk; "jaldi paise bhejo" alone is "Be careful" by design), 0/15 normal sentences flagged. The four example sentences above are all high risk. |
| Live call, scam sentences as the caller's voice | "Possible scam" 8.7 s after answering; categories bank account, police impersonation, lottery, plus the unknown-number police rule. Warning shown. |
| Family alert | The favourite received the encrypted alert with the caller's number. |
| Live call, normal Hindi conversation | Not flagged. |

English (same three browsers, Indian-English model added):

| Check | Result |
|---|---|
| Recognised text, 20 English scam and 12 normal sentences, three Piper voices (US and UK English; Piper has no Indian-English voice) | 44 of 60 scam clips high risk, 5 "Be careful", 11 missed; 0 of 36 normal clips flagged. The misses are mostly recognition errors ("guaranteed" heard as "karen cheat", "AnyDesk" as "any dusk"), worst on the US female voice. |
| Hindi clips through the English recogniser | No false alarms on the 15 normal Hindi clips; Hindi results unchanged (30/30 flagged). |
| Live call, English scam sentences as the caller's voice | "Possible scam" 14.5 s after answering (bank account and police categories, unknown-number police rule), warning shown, favourite received the alert. |
| Live call, normal English conversation | Not flagged. |
| Live Hindi scam call with both recognisers running | Unchanged: "Possible scam" 8.7 s after answering. |

The Indian-English model's published word error rate is 49 % on NPTEL lecture speech, much
higher than the Hindi model's. Expect more misses on real English calls than on Hindi ones.

These sentences were spoken by a TTS voice, which Vosk recognises almost perfectly. Real callers,
accents, noise and phone audio will lower recognition; Vosk publishes 15–39 % word error rate
for this model. Needs testing with real recorded calls.

The gap between 28 % live and 1 % as a file is the call path. The browser applies echo
cancellation, noise suppression and automatic gain to microphone input, and Opus compresses it.
The scenario bench found the same weakness: aasist5 loses accuracy under phone-style processing.
This is one clip pair, not an evaluation; it shows the pipeline works, not how accurate it is.

## Limits

- **Family alerts are in-app messages, not SMS.** A browser cannot send SMS. On Android the app can send a real SMS with the user's permission; on the web it would need a paid SMS gateway.
- **Hindi, Hinglish and English only.** Marathi, Gujarati, Tamil and other languages need their own Vosk models and phrase lists. Two recognisers use about twice the processing of one.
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
backend/app/static/phone/detector.js   live and recording AI-voice checks, shared 16 kHz capture
backend/app/static/phone/speech.js     Vosk speech recognition and scam phrase check on calls
backend/app/static/phone/detector-worker.js   ONNX Runtime Web inference
backend/app/static/phone/capture-worklet.js   audio capture from the call
scripts/export_aasist5_onnx.py         ONNX export with parity check
scripts/fetch_web_vendor.sh            ONNX Runtime Web and vosk-browser (pinned, integrity-checked)
scripts/fetch_vosk_model.sh            Vosk Hindi and Indian-English model downloads (MD5-checked)
scripts/export_scam_phrases.mjs        writes the phrase lists into the Android app
tests/scam_sentences.tsv               shared Hindi, Hinglish and English test sentences
backend/tests/test_phone.py            relay tests
tests/js/phone_logic.test.mjs          logic tests (node --test tests/js/*.test.mjs)
```
