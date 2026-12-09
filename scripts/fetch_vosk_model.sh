#!/usr/bin/env bash
# Downloads the official small Hindi Vosk model (vosk-model-small-hi-0.22, Apache-2.0, 42 MB) from
# alphacephei.com, checks its published MD5, and repacks it as the .tar.gz that vosk-browser loads.
# Output (outside Git): $TRUSTVOICE_DATA_ROOT/models/vosk/vosk-model-small-hi-0.22.tar.gz
set -euo pipefail
NAME=vosk-model-small-hi-0.22
MD5=80f1265262c9a8a515f2707498e1b485
ROOT="${TRUSTVOICE_DATA_ROOT:-$HOME/trustvoice-data}"
DEST="$ROOT/models/vosk"
mkdir -p "$DEST"
cd "$DEST"
if [ ! -f "$NAME.zip" ]; then
  curl -fL "https://alphacephei.com/vosk/models/$NAME.zip" -o "$NAME.zip"
fi
if command -v md5sum >/dev/null; then GOT=$(md5sum "$NAME.zip" | cut -d' ' -f1); else GOT=$(md5 -q "$NAME.zip"); fi
if [ "$GOT" != "$MD5" ]; then
  echo "MD5 mismatch for $NAME.zip ($GOT)" >&2
  exit 1
fi
rm -rf "$NAME"
unzip -q "$NAME.zip"
tar -czf "$NAME.tar.gz" "$NAME"
rm -rf "$NAME"
echo "$DEST/$NAME.tar.gz"
