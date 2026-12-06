#!/usr/bin/env bash
# Calibration / fusion probe on the speaker-disjoint ASVspoof 5 dev split (docs/fusion_spec.md).
# SASV part runs only when the AASIST-ASVspoof5 scores for the Track 2 subset exist.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${TRUSTVOICE_DATA_ROOT:-/home/user/data}"
B=experiments/baseline
SASV_CM=$B/aasist_asvspoof5_pretrained/asvspoof5_dev_sasv_subset/scores.txt
EXTRA=()
if [ -f "$SASV_CM" ]; then
  EXTRA=(--sasv-asv $B/ecapa_pretrained/asvspoof5_dev_sasv_subset/scores.tsv --sasv-cm "aasist5=$SASV_CM")
fi
python scripts/calibrate_fuse.py --protocol-dir "$DATA/ASVspoof5/protocols" \
  --cm aasist5=$B/aasist_asvspoof5_pretrained/asvspoof5_dev_subset10/scores.txt \
  --cm rawnet2=$B/rawnet2_pretrained/asvspoof5_dev_subset10/scores.txt \
  --cm aasist=$B/aasist_pretrained/asvspoof5_dev_subset10/scores.txt \
  --fuse aasist5+rawnet2 --fuse aasist5+rawnet2+aasist "${EXTRA[@]}" \
  --out experiments/fusion/asvspoof5_dev_probe/results.json
