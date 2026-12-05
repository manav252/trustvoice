#!/usr/bin/env python
"""Merge shard score files into one file in protocol order, checking completeness.

    python scripts/merge_scores.py --out scores.txt shard0.txt shard1.txt ...
Every shard's meta must agree except for the shard field; duplicate ids are an error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--expected", type=int, help="expected total number of trials")
    ap.add_argument("shards", type=Path, nargs="+")
    args = ap.parse_args()

    metas = [json.loads(Path(f"{s}.meta.json").read_text()) for s in args.shards]
    strip = [{k: v for k, v in m.items() if k not in ("shard", "env", "n_trials")} for m in metas]
    if any(m != strip[0] for m in strip):
        raise SystemExit("shard settings differ; refusing to merge")
    lines: dict[str, str] = {}
    for s in args.shards:
        for ln in s.read_text().splitlines():
            parts = ln.split()
            if len(parts) != 4:
                continue
            if parts[0] in lines:
                raise SystemExit(f"duplicate utterance {parts[0]} in {s}")
            lines[parts[0]] = ln
    expected = args.expected if args.expected is not None else sum(m["n_trials"] for m in metas)
    if len(lines) != expected:
        raise SystemExit(f"incomplete: {len(lines)} of {expected} scored")
    args.out.write_text("".join(lines[k] + "\n" for k in sorted(lines)))
    merged = {
        **strip[0],
        "shards": len(args.shards),
        "n_trials": len(lines),
        "env": metas[0].get("env"),
    }
    Path(f"{args.out}.meta.json").write_text(json.dumps(merged, indent=2) + "\n")
    print(f"merged {len(lines)} scores from {len(args.shards)} shards -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
