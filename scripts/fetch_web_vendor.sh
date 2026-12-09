#!/usr/bin/env bash
# Downloads the web phone's in-browser libraries into backend/app/static/phone/vendor/ (gitignored):
#   ONNX Runtime Web 1.31.1 (MIT): runs the aasist5 AI-voice model
#   vosk-browser 0.0.8 (Apache-2.0): runs the Hindi speech recogniser for the scam-phrase check
# Pinned versions, checked against the npm registry's sha512 integrity values.
set -euo pipefail
DEST="$(cd "$(dirname "$0")/.." && pwd)/backend/app/static/phone/vendor"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$DEST"

fetch() {  # name version integrity
  curl -fsSL "https://registry.npmjs.org/$1/-/$1-$2.tgz" -o "$TMP/$1.tgz"
  GOT="$(openssl dgst -sha512 -binary "$TMP/$1.tgz" | base64 | tr -d '\n')"
  if [ "$GOT" != "$3" ]; then
    echo "integrity check failed for $1 $2" >&2
    exit 1
  fi
  mkdir -p "$TMP/$1" && tar -xzf "$TMP/$1.tgz" -C "$TMP/$1"
}

fetch onnxruntime-web 1.31.1 "5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw=="
cp "$TMP"/onnxruntime-web/package/dist/{ort.wasm.min.js,ort-wasm-simd-threaded.mjs,ort-wasm-simd-threaded.wasm} "$DEST/"

fetch vosk-browser 0.0.8 "df9MuChirUGKxP/+4k8tBV6hJOic8IRdJXv64+ET0Ue5CddOzLZINiHOWCka765gBzHJWNtQKgaYakS0FXZIJA=="
cp "$TMP"/vosk-browser/package/dist/vosk.js "$DEST/"

echo "web phone libraries -> $DEST"
