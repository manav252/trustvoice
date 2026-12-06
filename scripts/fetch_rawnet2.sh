#!/usr/bin/env bash
# Clone the official ASVspoof 2021 baselines at the pinned commit into external/asvspoof2021
# (gitignored) and download + verify the pretrained DF RawNet2 into $TRUSTVOICE_DATA_ROOT/models.
# The commit and hashes must match research/models/antispoofing/rawnet2.py.
set -euo pipefail
# macOS has shasum, not sha256sum (same check-file format)
command -v sha256sum >/dev/null || sha256sum() { shasum -a 256 "$@"; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/external/asvspoof2021"
COMMIT=9b33f5eca887bd3bf629e3fb79428cd9bb7ac972
MODELS="${TRUSTVOICE_DATA_ROOT:?set TRUSTVOICE_DATA_ROOT}/models/rawnet2_df"
if [ ! -d "$DEST/.git" ]; then
  git clone https://github.com/asvspoof-challenge/2021 "$DEST"
fi
git -C "$DEST" fetch -q origin "$COMMIT" 2>/dev/null || true
git -C "$DEST" checkout -q "$COMMIT"
mkdir -p "$MODELS" && cd "$MODELS"
[ -f pre_trained_DF_RawNet2.zip ] || \
  curl -sS -L --fail -o pre_trained_DF_RawNet2.zip https://www.asvspoof.org/asvspoof2021/pre_trained_DF_RawNet2.zip
echo "db0f3e4ba6fdba23752e6e57e1507cd5b3de344d6a36c9699d4439be142dfbf5  pre_trained_DF_RawNet2.zip" | sha256sum -c -
unzip -q -n pre_trained_DF_RawNet2.zip
echo "52d8ad5f524a0f600c7c876d7a157a8f06c44a03504d0b2795c852f5e42c9127  pre_trained_DF_RawNet2.pth" | sha256sum -c -
echo "official RawNet2 ready: $DEST/DF/Baseline-RawNet2 ($COMMIT), weights in $MODELS"
