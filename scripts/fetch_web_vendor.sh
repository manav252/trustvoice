#!/usr/bin/env bash
# Downloads ONNX Runtime Web (MIT) for the web phone's in-browser AI-voice check into
# backend/app/static/phone/vendor/ (gitignored). Pinned version, checked against the npm
# registry's sha512 integrity value.
set -euo pipefail
VERSION=1.31.1
INTEGRITY="5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw=="
DEST="$(cd "$(dirname "$0")/.." && pwd)/backend/app/static/phone/vendor"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
curl -fsSL "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-${VERSION}.tgz" -o "$TMP/ort.tgz"
GOT="$(openssl dgst -sha512 -binary "$TMP/ort.tgz" | base64 | tr -d '\n')"
if [ "$GOT" != "$INTEGRITY" ]; then
  echo "integrity check failed for onnxruntime-web ${VERSION}" >&2
  exit 1
fi
mkdir -p "$DEST"
tar -xzf "$TMP/ort.tgz" -C "$TMP" package/dist/ort.wasm.min.js \
  package/dist/ort-wasm-simd-threaded.mjs package/dist/ort-wasm-simd-threaded.wasm
cp "$TMP"/package/dist/{ort.wasm.min.js,ort-wasm-simd-threaded.mjs,ort-wasm-simd-threaded.wasm} "$DEST/"
echo "onnxruntime-web ${VERSION} -> $DEST"
