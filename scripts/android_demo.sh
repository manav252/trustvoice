#!/usr/bin/env bash
# One-command Android emulator demo for TrustVoice (macOS or Linux with Android Studio installed).
#
#   bash scripts/android_demo.sh          build, start the emulator, install and set up the app
#   bash scripts/android_demo.sh sms      send a scam SMS to the emulator
#   bash scripts/android_demo.sh call     ring the emulator from a scam number (answer in the app)
#   bash scripts/android_demo.sh hangup   end that call
#   bash scripts/android_demo.sh audio    make a scam-call recording (macOS voices) and put it in
#                                         the emulator's Downloads, for "Check an audio file (demo)",
#                                         and a noisy copy for Settings > Noise reduction
#   bash scripts/android_demo.sh cleaner  build, install and open the Noise Cleaner app
#
# Setup does, where the emulator allows it: make TrustVoice the default phone and SMS app, grant
# its permissions, and add "Papa" (5556) as a starred contact so family alerts have someone to go
# to. Anything it cannot do is printed with the tap to make instead. Nothing here touches a real
# phone: it only talks to an emulator.
set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
PKG="com.trustvoice.app"
SCAMMER="9876500001"
PAPA_NAME="Papa"
PAPA_NUMBER="5556"   # a second emulator started next to the first gets this number
DATA_ROOT="${TRUSTVOICE_DATA_ROOT:-$HOME/trustvoice-data}"

say_step() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[33m    %s\033[0m\n' "$*"; }
die() { printf '\033[31mError: %s\033[0m\n' "$*" >&2; exit 1; }

# --- Android SDK and Java ---------------------------------------------------------------------
SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
if [ -z "$SDK" ]; then
  for d in "$HOME/Library/Android/sdk" "$HOME/Android/Sdk"; do [ -d "$d" ] && SDK="$d" && break; done
fi
[ -n "$SDK" ] && [ -d "$SDK" ] || die "Android SDK not found. Open Android Studio once and finish its setup (Standard), then run this again."
ADB="$SDK/platform-tools/adb"
EMU="$SDK/emulator/emulator"
[ -x "$ADB" ] || die "adb not found in $SDK/platform-tools. In Android Studio: Settings > Languages & Frameworks > Android SDK > SDK Tools > tick 'Android SDK Platform-Tools' > Apply."

# Gradle 8.14 runs on Java 17 to 24. Newer Java (for example 25) fails with an error that is
# only a version number, so pick the first Java home in that range.
java_major() {
  "$1/bin/java" -version 2>&1 | awk -F'"' '/version/ {split($2, v, "."); print (v[1] == "1" ? v[2] : v[1]); exit}'
}
java_ok() {
  local m; [ -x "$1/bin/java" ] || return 1
  m="$(java_major "$1")"; [ -n "$m" ] && [ "$m" -ge 17 ] && [ "$m" -le 24 ]
}
pick_java() {
  local c=() j
  [ -n "${JAVA_HOME:-}" ] && c+=("$JAVA_HOME")
  c+=("/Applications/Android Studio.app/Contents/jbr/Contents/Home" "/opt/android-studio/jbr")
  if [ -x /usr/libexec/java_home ]; then
    for v in 21 17 24 23 22; do
      j="$(/usr/libexec/java_home -v "$v" 2>/dev/null)" && c+=("$j")
    done
  fi
  c+=(/opt/homebrew/opt/openjdk@21 /opt/homebrew/opt/openjdk@17 /usr/local/opt/openjdk@21 /usr/local/opt/openjdk@17)
  # Java on PATH, and Java installed by conda (openjdk from conda-forge), active or not.
  j="$(command -v java 2>/dev/null)" && c+=("$(cd "$(dirname "$j")/.." && pwd -P)")
  [ -n "${CONDA_PREFIX:-}" ] && c+=("$CONDA_PREFIX/lib/jvm" "$CONDA_PREFIX")
  for j in /Library/Java/JavaVirtualMachines/*/Contents/Home /usr/lib/jvm/* \
           "$HOME"/{miniconda3,anaconda3,miniforge3,mambaforge,opt/anaconda3,opt/miniconda3}/envs/*/lib/jvm \
           /opt/{anaconda3,miniconda3,homebrew/anaconda3,homebrew/Caskroom/miniconda/base}/envs/*/lib/jvm; do
    [ -d "$j" ] && c+=("$j")
  done
  for j in "${c[@]}"; do
    java_ok "$j" && { echo "$j"; return 0; }
  done
  return 1
}

device() {
  # First running emulator, if any.
  "$ADB" devices | awk 'NR>1 && $1 ~ /^emulator-/ && $2=="device" {print $1; exit}'
}

need_device() {
  local d; d="$(device)"
  [ -n "$d" ] || die "No emulator running. Run: bash scripts/android_demo.sh"
  export ANDROID_SERIAL="$d"
}

# --- Demo actions -----------------------------------------------------------------------------
case "${1:-setup}" in
  sms)
    need_device
    "$ADB" emu sms send "$SCAMMER" "Aapka ATM card block ho gaya hai. Turant is link par KYC karein: http://bit.ly/kyc-update" >/dev/null
    echo "Scam SMS sent from $SCAMMER. Open Messages in TrustVoice: it should be marked as a possible scam."
    exit 0 ;;
  papa)
    need_device
    "$ADB" emu sms send "$PAPA_NUMBER" "Beta mera phone kho gaya, is number pe 5000 rupaye bhej do jaldi" >/dev/null
    echo "SMS sent from $PAPA_NAME ($PAPA_NUMBER) asking for money. Open Messages: it should say 'Unusual for $PAPA_NAME'."
    exit 0 ;;
  call)
    need_device
    "$ADB" emu gsm call "$SCAMMER" >/dev/null
    echo "The emulator is ringing from $SCAMMER. Answer in TrustVoice, then tap 'Check an audio file (demo)'"
    echo "and pick trustvoice_scam_call_en.m4a (make it with: bash scripts/android_demo.sh audio)."
    echo "Stay on the call 20 s after the warning (or set alerts to 'Right away') for the family alert."
    exit 0 ;;
  open)
    need_device
    "$ADB" shell am start -n "$PKG/.MainActivity" >/dev/null || die "TrustVoice is not installed. Run: bash scripts/android_demo.sh"
    echo "TrustVoice is open on the emulator."
    exit 0 ;;
  hangup)
    need_device
    "$ADB" emu gsm cancel "$SCAMMER" >/dev/null && echo "Call ended."
    exit 0 ;;
  audio)
    need_device
    command -v say >/dev/null || die "'say' is a macOS command. Record the scam lines yourself and drag the file onto the emulator window."
    tmp="$(mktemp -d)"
    has_voice() { say -v '?' | grep -q "^$1 "; }
    # English: an Indian English voice if installed, else the default voice.
    en="Hello, I am calling from State Bank. Your bank account has been blocked. To unblock your account, tell me the OTP you just received, otherwise your account will be closed today."
    if has_voice Rishi; then say -v Rishi -o "$tmp/en.aiff" "$en"; else say -o "$tmp/en.aiff" "$en"; fi
    afconvert -f m4af -d aac "$tmp/en.aiff" "$tmp/trustvoice_scam_call_en.m4a"
    made="trustvoice_scam_call_en.m4a"
    # The same with street-like noise, for the noise reduction screen.
    if command -v python3 >/dev/null && afconvert -f WAVE -d LEI16@16000 -c 1 "$tmp/en.aiff" "$tmp/en.wav" &&
       python3 "$REPO/scripts/add_demo_noise.py" "$tmp/en.wav" "$tmp/trustvoice_noisy_call.wav"; then
      made="$made trustvoice_noisy_call.wav"
    fi
    # Hindi: only with the Hindi voice Lekha, reading Devanagari (romanised Hindi comes out garbled).
    if has_voice Lekha; then
      hi="नमस्ते, मैं स्टेट बैंक से बोल रहा हूँ। आपका बैंक अकाउंट ब्लॉक हो गया है। अकाउंट चालू करने के लिए अपना ओटीपी बताइए, वरना अकाउंट बंद हो जाएगा।"
      say -v Lekha -o "$tmp/hi.aiff" "$hi"
      afconvert -f m4af -d aac "$tmp/hi.aiff" "$tmp/trustvoice_scam_call_hi.m4a"
      made="$made trustvoice_scam_call_hi.m4a"
    fi
    for f in $made; do
      "$ADB" push "$tmp/$f" /sdcard/Download/ >/dev/null || die "Could not copy $f to the emulator."
      # Index it so the file picker's Downloads view lists it (either command may be unsupported).
      "$ADB" shell am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE -d "file:///sdcard/Download/$f" >/dev/null 2>&1 || true
    done
    "$ADB" shell content call --uri content://media/ --method scan_volume --arg external_primary >/dev/null 2>&1 || true
    rm -rf "$tmp"
    echo "Saved to the emulator's Download folder:"
    "$ADB" shell ls -l /sdcard/Download/ | grep trustvoice_ || die "The files are not on the emulator. Send these lines to get it fixed."
    echo "In the file picker: tap the menu (three lines, top left), then 'Pixel 8 API 35' (or 'Downloads'), then Download."
    echo "Noise reduction: in TrustVoice open Settings > Noise reduction > Open audio file > trustvoice_noisy_call.wav."
    echo "Scam check: start with the _en file. For Hindi without the Lekha voice: System Settings > Accessibility >"
    echo "Spoken Content > System voice > Manage Voices > Hindi > Lekha, then run this again."
    exit 0 ;;
  cleaner)
    need_device
    JAVA_HOME="$(pick_java)" || die "No Java 17 to 24 found. Install Android Studio, which includes one."
    export JAVA_HOME ANDROID_HOME="$SDK" TRUSTVOICE_DATA_ROOT="$DATA_ROOT"
    say_step "Noise filter and windy voice sample (downloaded once)"
    python3 "$REPO/scripts/noise_cleaner_web.py" --prepare || die "Could not download the noise filter. Check the internet connection and run this again."
    [ -f "$DATA_ROOT/wind_sample/windy_voice.wav" ] ||
      warn "Could not make the windy sample. The app works without it: use Audio file with 'Add test noise'."
    abi="$("$ADB" shell getprop ro.product.cpu.abi | tr -d '\r')"
    say_step "Building Noise Cleaner"
    (cd "$REPO/android" && ./gradlew -q :cleaner:assembleRelease "-Pabi=${abi:-arm64-v8a}") || die "Build failed. Send the lines above to get it fixed."
    say_step "Installing and opening it"
    if [ -f "$DATA_ROOT/wind_sample/windy_voice.wav" ]; then # also for the Audio file button
      "$ADB" push "$DATA_ROOT/wind_sample/windy_voice.wav" /sdcard/Download/ >/dev/null 2>&1
      # Index it, so the file picker lists it (either command may be unsupported).
      "$ADB" shell am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE -d "file:///sdcard/Download/windy_voice.wav" >/dev/null 2>&1
      "$ADB" shell content call --uri content://media/ --method scan_volume --arg external_primary >/dev/null 2>&1
    fi
    apk="$REPO/android/cleaner/build/outputs/apk/release/cleaner-release.apk"
    # A copy built on another computer has another signature and must go first; the app stores nothing.
    "$ADB" install -r "$apk" >/dev/null 2>&1 || { "$ADB" uninstall com.trustvoice.noisecleaner >/dev/null 2>&1; "$ADB" install "$apk" || die "Install failed."; }
    "$ADB" shell am start -n com.trustvoice.noisecleaner/.MainActivity >/dev/null && echo "Noise Cleaner is open on the emulator."
    exit 0 ;;
  setup) ;;
  *) die "Unknown command '$1'. Use: setup (default), open, sms, papa, call, hangup, audio, cleaner" ;;
esac

# --- Setup ------------------------------------------------------------------------------------
say_step "1/6 Speech models (Hindi and Indian English)"
if [ -f "$DATA_ROOT/models/vosk/vosk-model-small-hi-0.22.tar.gz" ] && [ -f "$DATA_ROOT/models/vosk/vosk-model-small-en-in-0.4.tar.gz" ]; then
  echo "    already downloaded"
else
  TRUSTVOICE_DATA_ROOT="$DATA_ROOT" bash "$REPO/scripts/fetch_vosk_model.sh" || warn "Model download failed: the app will build without the call scam check."
fi

say_step "2/6 Emulator"
if [ -z "$(device)" ]; then
  [ -x "$EMU" ] || die "The Android Emulator is not installed. In Android Studio: Tools > Device Manager > + > Create Virtual Device > Pixel 8 > API 35 > Finish. Then run this again."
  AVD="$("$EMU" -list-avds 2>/dev/null | head -n1)"
  [ -n "$AVD" ] || die "No virtual phone yet. In Android Studio: Tools > Device Manager > + > Create Virtual Device > Pixel 8 > API 35 > Finish (one time). Then run this again."
  echo "    starting $AVD (a phone window opens; first boot takes 1-3 minutes)"
  nohup "$EMU" -avd "$AVD" >/dev/null 2>&1 &
  "$ADB" wait-for-device
  for _ in $(seq 1 120); do
    [ "$("$ADB" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ] && break
    sleep 2
  done
else
  echo "    already running: $(device)"
fi
export ANDROID_SERIAL="$(device)"
[ -n "$ANDROID_SERIAL" ] || die "The emulator did not start. Start it from Android Studio (Tools > Device Manager > the play button) and run this again."

say_step "3/6 Build the app (first time: several minutes)"
cd "$REPO/android" || die "android folder missing"
[ -f local.properties ] || echo "sdk.dir=$SDK" > local.properties
JH="$(pick_java)" || die "No suitable Java found (need Java 17 to 24; Java 25 is too new for this build).
  Install Java 21, then run this again. With Homebrew:  brew install --cask temurin@21
  Without Homebrew: download the macOS .pkg for Java 21 from https://adoptium.net/temurin/releases/?version=21"
export JAVA_HOME="$JH"
echo "    Using Java $(java_major "$JAVA_HOME") at $JAVA_HOME"
TRUSTVOICE_DATA_ROOT="$DATA_ROOT" ./gradlew -q assembleDebug || die "Build failed. Send the lines above to get it fixed."
APK="$REPO/android/app/build/outputs/apk/debug/app-debug.apk"
if command -v unzip >/dev/null && [ -f "$APK" ]; then
  unzip -l "$APK" | grep -q "assets/model-" || warn "The speech models are not in the app, so calls cannot be checked. Run: bash scripts/fetch_vosk_model.sh, then this script again."
fi

say_step "4/6 Install on the emulator"
"$ADB" install -r "$APK" >/dev/null || die "Install failed."
echo "    installed"

say_step "5/6 Permissions, default phone and SMS app"
for p in CALL_PHONE READ_PHONE_STATE ANSWER_PHONE_CALLS READ_CALL_LOG WRITE_CALL_LOG READ_CONTACTS \
         READ_SMS SEND_SMS RECEIVE_SMS RECEIVE_MMS POST_NOTIFICATIONS RECORD_AUDIO; do
  "$ADB" shell pm grant "$PKG" "android.permission.$p" >/dev/null 2>&1 || true
done
roles_ok=1
for role in android.app.role.DIALER android.app.role.SMS; do
  "$ADB" shell cmd role add-role-holder --user 0 "$role" "$PKG" >/dev/null 2>&1 || roles_ok=0
done
holders="$("$ADB" shell cmd role get-role-holders --user 0 android.app.role.DIALER 2>/dev/null | tr -d '\r')"
case "$holders" in *"$PKG"*) echo "    TrustVoice is the default phone and SMS app" ;; *) roles_ok=0 ;; esac
[ "$roles_ok" = 1 ] || warn "Could not set the default apps automatically: open TrustVoice and tap 'Set up', then allow each request."

say_step "6/6 Favourite contact '$PAPA_NAME' ($PAPA_NUMBER)"
existing="$("$ADB" shell "content query --uri content://com.android.contacts/data/phones --projection raw_contact_id --where \"data1='$PAPA_NUMBER'\"" 2>/dev/null | tr -d '\r')"
if printf '%s' "$existing" | grep -q raw_contact_id; then
  echo "    already there"
else
  "$ADB" shell "content insert --uri content://com.android.contacts/raw_contacts --bind account_type:n: --bind account_name:n:" >/dev/null 2>&1
  rid="$("$ADB" shell "content query --uri content://com.android.contacts/raw_contacts --projection _id --sort '_id DESC'" 2>/dev/null | tr -d '\r' | sed -n 's/.*_id=\([0-9]*\).*/\1/p' | head -n1)"
  if [ -n "$rid" ]; then
    "$ADB" shell "content insert --uri content://com.android.contacts/data --bind raw_contact_id:i:$rid --bind mimetype:s:vnd.android.cursor.item/name --bind data1:s:$PAPA_NAME" >/dev/null 2>&1
    "$ADB" shell "content insert --uri content://com.android.contacts/data --bind raw_contact_id:i:$rid --bind mimetype:s:vnd.android.cursor.item/phone_v2 --bind data1:s:$PAPA_NUMBER --bind data2:i:2" >/dev/null 2>&1
    "$ADB" shell "content update --uri content://com.android.contacts/raw_contacts --bind starred:i:1 --where '_id=$rid'" >/dev/null 2>&1
    echo "    added and starred"
  else
    warn "Could not add the contact automatically: in the Contacts app, add $PAPA_NAME ($PAPA_NUMBER) and tap the star."
  fi
fi

"$ADB" shell am start -n "$PKG/.MainActivity" >/dev/null 2>&1
cat <<EOF

Done. TrustVoice is open on the emulator.

Try it:
  bash scripts/android_demo.sh sms      a scam SMS arrives and is flagged
  bash scripts/android_demo.sh papa     "Papa" asks for money urgently: flagged as unusual for him
  bash scripts/android_demo.sh audio    puts a scam-call recording in Downloads (macOS)
  bash scripts/android_demo.sh call     the emulator rings; answer in TrustVoice, tap
                                        "Check an audio file (demo)" and pick the recording
  bash scripts/android_demo.sh hangup   ends the call
  bash scripts/android_demo.sh open     brings TrustVoice back to the screen

In TrustVoice Settings you can add your name for the alert text and set alerts to "Right away".
"No call audio is reaching the app" on the call screen is expected: Android does not let apps hear
SIM calls, which is why the demo plays a recording.
EOF
