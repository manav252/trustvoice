#!/usr/bin/env python
"""Fine-tune the AASIST countermeasure on ASVspoof 5 train (resumable; GPU or CPU).

Starting point: the organisers' ASVspoof 5 AASIST baseline (``AASIST-ASVspoof5``, pinned and
hash-checked by ``OfficialAASIST``). The model code is imported unmodified from the pinned
clone. Training recipe from the official ``Baseline-AASIST/main.py`` and config:
  weighted cross-entropy [0.1 spoof, 0.9 bona fide], Adam (lr 1e-4, betas 0.9/0.999,
  weight decay 1e-4), per-step cosine decay to 5e-6, random 64,600-sample crops
  (official ``pad_random``), batch 24.
TrustVoice additions (ours, not part of the official recipe; off with ``--augment none``):
  simulated telephony (8 kHz G.711 mu-law round trip), random gain, white noise at a random
  SNR. These are simulations; ASVspoof 5 train/dev contain no codec conditions.
  ``--augment codecs`` adds real ffmpeg codec round trips (``research/preprocessing/codecs.py``):
  each crop goes through one of mu-law, GSM full rate or G.722 with probability ``P_CODEC``,
  then noise and gain as above. Opus is never used in training, so the Opus conditions of
  ``scripts/codec_eval.py`` stay an unseen-codec test. Needs ffmpeg with libgsm.

Optional second training corpus (``--train2019-*``): ASVspoof 2019 LA train (attacks A01-A06,
ODC-By), concatenated with ASVspoof 5 train. Without these flags the file list, and so the
checkpoint's file-list hash, is exactly what it was before this option existed.

Validation: a seeded, stratified subset of ``dev_calibration`` speakers only (``dev_report``
is never touched here), scored clean and through the simulated phone channel; the checkpoint
with the lowest mean official minDCF over the conditions is kept as best.pt, provided its clean
EER is no worse than the starting model's (``--no-clean-eer-guard`` turns this off; added after
the first Kaggle run, whose minDCF-best checkpoint had a clean EER 4.5 points worse). With
``la2019_dev`` in ``--val-conditions`` a seeded subset of ASVspoof 2019 LA dev joins the mean
(same attacks as 2019 train, so it measures fit to that corpus, not generalisation).

Resuming: ``last.pt`` (model, optimiser, scheduler, step, RNG states, best so far) is written
every ``--ckpt-every`` steps and at each epoch end; rerunning the *same* command continues
from it (the schedule length is restored from the checkpoint). Use this on Kaggle/Colab
sessions that can stop at any time.

    python -m research.training.finetune_cm --train-audio-dir <flac_T> \
        --train-protocol <ASVspoof5.train.tsv> --dev-audio-dir <flac_D> \
        --dev-protocol <ASVspoof5.dev.track_1.tsv> --out-dir runs/aasist5_ft
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from research.datasets.splits import stratified_subset
from research.evaluation import asvspoof5_metrics as a5
from research.models.antispoofing.aasist import NB_SAMP, OfficialAASIST
from research.preprocessing.degradation import mulaw_roundtrip

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "datasets" / "splits" / "asvspoof5_dev_speaker_split_seed1234.json"
SR = 16000


def read_protocol(path: Path) -> list[tuple[str, str, str, str]]:
    """ASVspoof 5 track-1 style protocol -> [(utt, speaker, attack, key)]."""
    rows = []
    for line in Path(path).read_text().splitlines():
        f = line.split()
        rows.append((f[1], f[0], f[7], f[8]))
    return rows


def read_protocol_la2019(path: Path) -> list[tuple[str, str, str, str]]:
    """ASVspoof 2019 LA CM protocol (``SPEAKER UTT - ATTACK KEY``) -> [(utt, speaker, attack,
    key)], with attack ``bonafide`` for bona fide rows as in ASVspoof 5."""
    rows = []
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if len(f) != 5 or f[4] not in ("bonafide", "spoof"):
            raise ValueError(f"{path}: unexpected line {line!r}")
        if (f[3] == "-") != (f[4] == "bonafide"):
            raise ValueError(f"{path}: attack/key mismatch in {line!r}")
        rows.append((f[1], f[0], "bonafide" if f[3] == "-" else f[3], f[4]))
    return rows


def pad_random(x: np.ndarray, n: int, rng: random.Random) -> np.ndarray:
    """Official ``pad_random``: tile if short, else a random crop of ``n`` samples."""
    if x.shape[0] >= n:
        s = rng.randint(0, x.shape[0] - n)
        return x[s : s + n]
    reps = int(n / x.shape[0]) + 1
    return np.tile(x, reps)[:n]


def augment(x: np.ndarray, rng: random.Random, p_tel: float, p_noise: float) -> np.ndarray:
    if rng.random() < p_tel:
        x = mulaw_roundtrip(x[None], SR)[0]
    if rng.random() < p_noise:
        snr_db = rng.uniform(10.0, 40.0)
        power = float(np.mean(x**2)) + 1e-12
        noise = np.random.default_rng(rng.getrandbits(32)).standard_normal(x.shape[0])
        x = x + noise * np.sqrt(power / 10 ** (snr_db / 10))
    x = x * 10 ** (rng.uniform(-6.0, 6.0) / 20)
    return np.clip(x, -1.0, 1.0)


TRAIN_CODECS = ("mulaw", "gsm_fr", "g722")  # Opus held out for testing
P_CODEC = 0.5


def augment_codecs(x: np.ndarray, rng: random.Random) -> np.ndarray:
    """One training codec (or none) on a crop, then noise and gain as in ``augment``."""
    if rng.random() < P_CODEC:
        codec = rng.choice(TRAIN_CODECS)
        if codec == "mulaw":
            x = mulaw_roundtrip(x[None], SR)[0]
        else:
            from research.preprocessing import codecs

            x = codecs.codec_roundtrip(x, SR, codec).astype(np.float64)
    return augment(x, rng, p_tel=0.0, p_noise=0.3)


def check_codecs() -> None:
    """Fail before training if ffmpeg cannot run every training codec."""
    from research.preprocessing import codecs

    x = 0.1 * np.sin(np.arange(SR) * 2 * np.pi * 440 / SR)
    for c in TRAIN_CODECS[1:]:
        codecs.codec_roundtrip(x, SR, c)


class TrainSet(Dataset):
    """``items``: (utt, label, audio_dir) triples, so corpora in different folders can mix."""

    def __init__(self, items, aug: str, seed: int):
        self.items, self.aug, self.seed = items, aug, seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        utt, label, audio_dir = self.items[i]
        rng = random.Random(hash((self.seed, self.epoch, i)) & 0xFFFFFFFF)
        x, sr = sf.read(str(Path(audio_dir) / f"{utt}.flac"), dtype="float32")
        if sr != SR or x.ndim != 1:
            raise ValueError(f"{utt}: expected 16 kHz mono, got {sr} Hz shape {x.shape}")
        if self.aug == "telephony":
            x = augment(x.astype(np.float64), rng, p_tel=0.3, p_noise=0.3)
        x = pad_random(x, NB_SAMP, rng)
        if self.aug == "codecs":  # on the 4 s crop: ffmpeg cost per item stays small
            x = augment_codecs(x.astype(np.float64), rng)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), label


class EvalSet(Dataset):
    def __init__(self, items, pad_fn, telephony: bool = False):
        self.items, self.pad_fn = items, pad_fn
        self.telephony = telephony

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        utt, label, audio_dir = self.items[i]
        x, _ = sf.read(str(Path(audio_dir) / f"{utt}.flac"))
        if self.telephony:  # deterministic simulated phone channel (8 kHz G.711 mu-law)
            x = mulaw_roundtrip(x[None], SR)[0]
        return torch.from_numpy(self.pad_fn(x).astype(np.float32)), label


def list_sha256(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def _present(rows, audio_dir: Path, fraction: float, seed: int) -> list:
    """Protocol rows whose audio exists, optionally a seeded subset stratified by key/attack."""
    have = {p.stem for p in Path(audio_dir).glob("*.flac")}
    rows = [r for r in rows if r[0] in have]
    if rows and fraction < 1.0:
        keep = set(stratified_subset(
            rows, stratum=lambda r: (r[3], r[2]), item_id=lambda r: r[0],
            fraction=fraction, seed=seed,
        ))  # fmt: skip
        rows = [r for r in rows if r[0] in keep]
    return rows


def build_items(args) -> tuple[list, list, dict]:
    lab = {"bonafide": 1, "spoof": 0}  # official: index 1 = bona fide
    train = _present(read_protocol(args.train_protocol), args.train_audio_dir,
                     args.train_fraction, args.seed)  # fmt: skip
    if not train:
        raise SystemExit(f"no protocol files found under {args.train_audio_dir}")
    tr = [(r[0], lab[r[3]], str(args.train_audio_dir)) for r in train]
    extra = {}
    if args.train2019_protocol:
        la = _present(read_protocol_la2019(args.train2019_protocol), args.train2019_audio_dir,
                      args.train2019_fraction, args.seed)  # fmt: skip
        if not la:
            raise SystemExit(f"no 2019 LA protocol files found under {args.train2019_audio_dir}")
        tr += [(r[0], lab[r[3]], str(args.train2019_audio_dir)) for r in la]
        extra = {
            "n_train_asvspoof5": len(train),
            "n_train_la2019": len(la),
            "n_train_la2019_bonafide": sum(r[3] == "bonafide" for r in la),
            "train_la2019_attacks": sorted({r[2] for r in la} - {"bonafide"}),
        }
    cal_speakers = set(
        json.loads(Path(args.split).read_text())["parts"]["dev_calibration"]["speakers"]
    )
    dev_present = {p.stem for p in Path(args.dev_audio_dir).glob("*.flac")}
    dev = [
        r for r in read_protocol(args.dev_protocol) if r[1] in cal_speakers and r[0] in dev_present
    ]
    if not dev:
        raise SystemExit(f"no dev_calibration files found under {args.dev_audio_dir}")
    keep = set(stratified_subset(
        dev, stratum=lambda r: (r[3], r[2]), item_id=lambda r: r[0],
        fraction=args.val_fraction, seed=args.seed,
    ))  # fmt: skip
    dev = [r for r in dev if r[0] in keep]
    dv = [(r[0], lab[r[3]], str(args.dev_audio_dir)) for r in dev]
    info = {
        "n_train": len(tr),
        "n_train_bonafide": sum(y for _, y, _ in tr),
        "train_ids_sha256": list_sha256(u for u, _, _ in tr),
        **extra,
        "n_val": len(dv),
        "val_ids_sha256": list_sha256(u for u, _, _ in dv),
        "val_source": "dev_calibration speakers (files present), stratified subset",
    }
    return tr, dv, info


def build_la2019_val(args) -> list:
    if not args.dev2019_protocol:
        raise SystemExit("la2019_dev validation needs --dev2019-audio-dir and --dev2019-protocol")
    rows = _present(read_protocol_la2019(args.dev2019_protocol), args.dev2019_audio_dir,
                    args.val_fraction, args.seed)  # fmt: skip
    if not rows:
        raise SystemExit(f"no 2019 LA dev files found under {args.dev2019_audio_dir}")
    lab = {"bonafide": 1, "spoof": 0}
    return [(r[0], lab[r[3]], str(args.dev2019_audio_dir)) for r in rows]


@torch.no_grad()
def _min_dcf(model, loader, device) -> dict:
    scores, labels = [], []
    for x, y in loader:
        _, out = model(x.to(device))
        scores.append(out[:, 1].float().cpu().numpy())
        labels.append(y.numpy())
    s, y = np.concatenate(scores), np.concatenate(labels)
    t1 = a5.track1(s[y == 1], s[y == 0])
    return {"min_dcf": round(t1["min_dcf"], 4), "eer_percent": round(100 * t1["eer"], 3)}


def validate(model, loaders: dict, device) -> dict:
    """Official minDCF/EER per validation condition; ``min_dcf`` is their mean (model selection)."""
    model.eval()
    res = {name: _min_dcf(model, ld, device) for name, ld in loaders.items()}
    model.train()
    return {"min_dcf": round(float(np.mean([r["min_dcf"] for r in res.values()])), 4), **res}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train-audio-dir", type=Path, required=True)
    ap.add_argument("--train-protocol", type=Path, required=True)
    ap.add_argument("--dev-audio-dir", type=Path, required=True)
    ap.add_argument("--dev-protocol", type=Path, required=True)
    ap.add_argument("--train2019-audio-dir", type=Path, help="ASVspoof2019_LA_train/flac")
    ap.add_argument("--train2019-protocol", type=Path, help="ASVspoof2019.LA.cm.train.trn.txt")
    ap.add_argument("--train2019-fraction", type=float, default=1.0)
    ap.add_argument("--dev2019-audio-dir", type=Path, help="ASVspoof2019_LA_dev/flac")
    ap.add_argument("--dev2019-protocol", type=Path, help="ASVspoof2019.LA.cm.dev.trl.txt")
    ap.add_argument("--split", type=Path, default=SPLIT)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--init", default="AASIST-ASVspoof5", choices=["AASIST-ASVspoof5", "AASIST"])
    ap.add_argument("--augment", default="telephony", choices=["telephony", "codecs", "none"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (0: off)")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-min", type=float, default=5e-6)
    ap.add_argument("--train-fraction", type=float, default=1.0)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument(
        "--val-conditions", default="clean,telephony",
        help="comma list of clean,telephony,la2019_dev; best.pt minimises the mean minDCF",
    )  # fmt: skip
    ap.add_argument(
        "--clean-eer-guard", action=argparse.BooleanOptionalAction, default=True,
        help="keep a checkpoint as best.pt only if its clean EER is no worse than the starting "
        "model's (step-0 validation)",
    )  # fmt: skip
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument(
        "--time-budget-h", type=float, default=0.0,
        help="stop cleanly (validate + checkpoint) after this many hours of training (0: off)",
    )  # fmt: skip
    ap.add_argument(
        "--resume-from", type=Path, default=None,
        help="folder with last.pt (and best.pt, metrics.jsonl) from an earlier session",
    )  # fmt: skip
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    if bool(args.train2019_audio_dir) != bool(args.train2019_protocol):
        ap.error("--train2019-audio-dir and --train2019-protocol go together")
    bad = set(args.val_conditions.split(",")) - {"clean", "telephony", "la2019_dev"}
    if bad:
        ap.error(f"unknown validation conditions {sorted(bad)}")

    if args.augment == "codecs":
        check_codecs()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    base = OfficialAASIST(args.init)
    model = base.model.to(device).train()
    tr, dv, info = build_items(args)
    train_set = TrainSet(tr, args.augment, args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    steps_per_epoch = len(tr) // args.batch_size
    total = steps_per_epoch * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(total, 1), eta_min=args.lr_min
    )
    crit = nn.CrossEntropyLoss(weight=torch.tensor([0.1, 0.9], device=device))
    state = {"step": 0, "epoch": 0, "best_min_dcf": float("inf"), "best_step": None, "total": total}

    last = out / "last.pt"
    if args.resume_from and not last.exists():
        import shutil

        for name in ("last.pt", "best.pt", "metrics.jsonl"):
            if (args.resume_from / name).exists():
                shutil.copy2(args.resume_from / name, out / name)
        print(f"copied checkpoint files from {args.resume_from}")
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        if ck["train_ids_sha256"] != info["train_ids_sha256"]:
            raise SystemExit("last.pt was trained on a different file list; use a new --out-dir")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
        if state.setdefault("total", total) != total:
            print(f"keeping the checkpoint's schedule: {state['total']} steps (args give {total})")
            total = state["total"]
        torch.set_rng_state(ck["torch_rng"])
        print(f"resumed at step {state['step']} (epoch {state['epoch']})")

    run_info = {
        **info, "init": args.init, "init_weights_sha256": base.weights_sha256,
        "augment": args.augment,
        "train_codecs": list(TRAIN_CODECS) if args.augment == "codecs" else [],
        "batch_size": args.batch_size, "lr": args.lr,
        "lr_min": args.lr_min, "epochs": args.epochs, "total_steps": total, "seed": args.seed,
        "val_conditions": args.val_conditions,
        "device": str(device), "torch": torch.__version__,
    }  # fmt: skip
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n")

    la_val = build_la2019_val(args) if "la2019_dev" in args.val_conditions.split(",") else []
    if la_val:
        run_info.update(n_val_la2019=len(la_val), val_la2019_ids_sha256=list_sha256(
            u for u, _, _ in la_val))  # fmt: skip
        (out / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n")
    val_loaders = {
        c: DataLoader(
            EvalSet(la_val if c == "la2019_dev" else dv, base.pad, telephony=c == "telephony"),
            batch_size=args.batch_size * 2,
            num_workers=args.num_workers,
        )  # fmt: skip
        for c in args.val_conditions.split(",")
    }

    def save_last():
        tmp = out / "last.pt.tmp"
        torch.save(
            {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
             "state": state, "torch_rng": torch.get_rng_state(),
             "train_ids_sha256": info["train_ids_sha256"]}, tmp,
        )  # fmt: skip
        tmp.replace(last)

    def log(rec):
        with open(out / "metrics.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec))

    def run_validation():
        v = validate(model, val_loaders, device)
        v.update(step=state["step"])
        clean = v.get("clean", {}).get("eer_percent")
        if state["step"] == 0 and clean is not None:
            state["start_clean_eer"] = clean  # the starting model's clean EER
        ref = state.get("start_clean_eer")
        if args.clean_eer_guard and ref is not None and clean is not None and clean > ref:
            v["clean_eer_worse_than_start"] = True  # never kept as best (run 1 lesson)
        elif v["min_dcf"] < state["best_min_dcf"]:
            state["best_min_dcf"], state["best_step"] = v["min_dcf"], state["step"]
            torch.save(model.state_dict(), out / "best.pt")
            v["new_best"] = True
        log({"val": v})

    if state["step"] == 0:
        run_validation()  # the starting checkpoint, on the same validation set

    t0 = time.time()
    budget_s = args.time_budget_h * 3600
    out_of_time = False
    while state["step"] < total and not out_of_time:
        train_set.epoch = state["epoch"]
        gen.manual_seed(args.seed + state["epoch"])
        order = torch.randperm(len(train_set), generator=gen).tolist()[
            : steps_per_epoch * args.batch_size
        ]
        done = state["step"] - state["epoch"] * steps_per_epoch  # batches done this epoch
        loader = DataLoader(
            train_set, batch_size=args.batch_size, sampler=order[done * args.batch_size :],
            drop_last=True, num_workers=args.num_workers, pin_memory=device.type == "cuda",
        )  # fmt: skip
        for x, y in loader:
            _, logits = model(x.to(device, non_blocking=True), Freq_aug=False)
            loss = crit(logits, y.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            state["step"] += 1
            if state["step"] % 50 == 0:
                lr = sched.get_last_lr()[0]
                log({"step": state["step"], "loss": round(loss.item(), 5), "lr": lr,
                     "elapsed_s": round(time.time() - t0, 1)})  # fmt: skip
            out_of_time = bool(budget_s) and time.time() - t0 > budget_s
            if state["step"] % args.val_every == 0 or state["step"] == total or out_of_time:
                run_validation()
            if state["step"] % args.ckpt_every == 0:
                save_last()
            if state["step"] >= total or out_of_time:
                break
        if state["step"] == (state["epoch"] + 1) * steps_per_epoch:
            state["epoch"] += 1
        save_last()
    if out_of_time:
        log({"stopped": "time budget", "step": state["step"], "of": total,
             "best_min_dcf": state["best_min_dcf"], "best_step": state["best_step"]})  # fmt: skip
        return
    log({"done": True, "best_min_dcf": state["best_min_dcf"], "best_step": state["best_step"]})


if __name__ == "__main__":
    main()
