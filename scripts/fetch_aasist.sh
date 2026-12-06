#!/usr/bin/env bash
# Clone the official AASIST at the pinned commit into external/aasist (gitignored) and verify
# the pretrained weights. The commit and hashes must match research/models/antispoofing/aasist.py.
set -euo pipefail
# macOS has shasum, not sha256sum (same check-file format)
command -v sha256sum >/dev/null || sha256sum() { shasum -a 256 "$@"; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/external/aasist"
COMMIT=a04c9863f63d44471dde8a6abcb3b082b07cd1d1
if [ ! -d "$DEST/.git" ]; then
  git clone https://github.com/clovaai/aasist "$DEST"
fi
git -C "$DEST" fetch -q origin "$COMMIT" 2>/dev/null || true
git -C "$DEST" checkout -q "$COMMIT"
cd "$DEST/models/weights"
sha256sum -c - <<'EOF'
51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0  AASIST.pth
814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a  AASIST-L.pth
EOF
echo "official AASIST ready at $DEST ($COMMIT)"

# ASVspoof 5 organisers' AASIST baseline (trained on ASVspoof 5 train)
DEST5="$ROOT/external/asvspoof5"
COMMIT5=fe23d3053a0889b305d98c9e4cadf418c213d972
if [ ! -d "$DEST5/.git" ]; then
  git clone https://github.com/asvspoof-challenge/asvspoof5 "$DEST5"
fi
git -C "$DEST5" fetch -q origin "$COMMIT5" 2>/dev/null || true
git -C "$DEST5" checkout -q "$COMMIT5"
echo "8f10fe1d1ce3ac62c19f00b86dfaf79f86f464301d23e08726b16b02edbb601c  $DEST5/Baseline-AASIST/models/weights/AASIST/best.pth" | sha256sum -c -
echo "ASVspoof 5 AASIST baseline ready at $DEST5 ($COMMIT5)"
