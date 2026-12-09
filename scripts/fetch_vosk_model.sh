#!/usr/bin/env bash
# Downloads the official small Vosk speech models used by the scam phrase check, from
# alphacephei.com, checks each published MD5, and repacks each as the .tar.gz that vosk-browser
# loads and the Android build bundles. Both models are Apache-2.0.
#   vosk-model-small-hi-0.22     Hindi (also covers Hinglish), 42 MB
#   vosk-model-small-en-in-0.4   Indian English, 36 MB
# Output (outside Git): $TRUSTVOICE_DATA_ROOT/models/vosk/<name>.tar.gz
set -euo pipefail
ROOT="${TRUSTVOICE_DATA_ROOT:-$HOME/trustvoice-data}"
DEST="$ROOT/models/vosk"
mkdir -p "$DEST"
cd "$DEST"

fetch() {
  local name=$1 md5=$2 got
  if [ -f "$name.tar.gz" ]; then echo "$DEST/$name.tar.gz (already there)"; return; fi
  if [ ! -f "$name.zip" ]; then
    curl -fL "https://alphacephei.com/vosk/models/$name.zip" -o "$name.zip"
  fi
  if command -v md5sum >/dev/null; then got=$(md5sum "$name.zip" | cut -d' ' -f1); else got=$(md5 -q "$name.zip"); fi
  if [ "$got" != "$md5" ]; then
    echo "MD5 mismatch for $name.zip ($got)" >&2
    exit 1
  fi
  rm -rf "$name"
  unzip -q "$name.zip"
  tar -czf "$name.tar.gz" "$name"
  rm -rf "$name"
  echo "$DEST/$name.tar.gz"
}

fetch vosk-model-small-hi-0.22 80f1265262c9a8a515f2707498e1b485
fetch vosk-model-small-en-in-0.4 62fd085f33c8c5fc01a235030e2a1fe3
