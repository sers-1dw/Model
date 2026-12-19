"""Train and benchmark EEGNeX on BCI Competition IV 2a.

Protocols
---------
within  Per subject: train on session T, test on session E (the competition
        protocol). A stratified ``--val-fraction`` of session T is held out
        for checkpoint selection, so session E is never used for selection.
loso    Leave-one-subject-out: train on both sessions of the other 8
        subjects, test on both sessions of the held-out subject. The
        validation split is drawn from the training subjects.

Examples
--------
    python train.py                              # within-subject, all 9 subjects
    python train.py --subjects 1 2 --epochs 50   # quick run
    python train.py --protocol loso --variant braindecode
    python train.py --resample 128 --h-freq 38   # EEGNet-style 128 Hz input

Outputs (in ``runs/<run-name>/``): ``config.json``, ``summary.csv``, and per
subject ``subject_XX/model.pt``, ``metrics.json`` and ``history.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score, confusion_matrix

import bci2a
from eegnex import EEGNeX, VARIANTS, build_model

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------- #
# Reproducibility and data splits
# ---------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def stratified_split(y: np.ndarray, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-class random split; returns (train_idx, val_idx)."""
    if fraction <= 0:
        return np.arange(len(y)), np.array([], dtype=np.int64)
    rng = np.random.default_rng(seed)
    val = []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        val.append(idx[: int(round(fraction * len(idx)))])
    val = np.sort(np.concatenate(val))
    return np.setdiff1d(np.arange(len(y)), val), val


def get_splits(protocol: str, subject: int, cfg: bci2a.PreprocessConfig,
               data_dir: Path, val_fraction: float, seed: int,
               drop_artifacts: bool = False) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {"train", "val", "test"} -> (X, y). Deterministic given the arguments."""
    def keep(ep: bci2a.Epochs) -> bci2a.Epochs:
        if not drop_artifacts:
            return ep
        m = ~ep.artifact
        return bci2a.Epochs(ep.X[m], ep.y[m], ep.artifact[m], ep.run[m],
                            ep.subject, ep.session, ep.sfreq)

    if protocol == "within":
        train_eps = [keep(bci2a.load_session(subject, "T", cfg, data_dir))]
        test_eps = [bci2a.load_session(subject, "E", cfg, data_dir)]
    elif protocol == "loso":
        train_eps = [keep(bci2a.load_session(s, sess, cfg, data_dir))
                     for s in bci2a.SUBJECTS if s != subject for sess in bci2a.SESSIONS]
        test_eps = [bci2a.load_session(subject, sess, cfg, data_dir) for sess in bci2a.SESSIONS]
    else:
        raise ValueError(f"unknown protocol {protocol!r}")

    X, y = bci2a.concat(train_eps)
    tr, va = stratified_split(y, val_fraction, seed)
    return {"train": (X[tr], y[tr]), "val": (X[va], y[va]), "test": bci2a.concat(test_eps)}


# ---------------------------------------------------------------------- #
# Training and evaluation
# ---------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model: nn.Module, X: np.ndarray, y: np.ndarray, device: torch.device,
             batch_size: int = 256) -> dict:
    if len(y) == 0:
        return {}
    model.eval()
    logits = torch.cat([
        model(torch.as_tensor(X[i : i + batch_size], device=device)).cpu()
        for i in range(0, len(X), batch_size)
    ])
    yt = torch.as_tensor(y)
    pred = logits.argmax(1).numpy()
    return {
        "loss": nn.functional.cross_entropy(logits, yt).item(),
        "acc": float((pred == y).mean()),
        "kappa": float(cohen_kappa_score(y, pred)),
        "confusion": confusion_matrix(y, pred, labels=range(len(bci2a.CLASSES))).tolist(),
    }


def train_model(model: EEGNeX, splits: dict, args, device: torch.device, log_prefix: str = ""):
    Xtr, ytr = splits["train"]
    Xva, yva = splits["val"]
    g = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.as_tensor(Xtr), torch.as_tensor(ytr)),
        batch_size=args.batch_size, shuffle=True, generator=g, drop_last=False,
    )
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
             if args.cosine else None)
    loss_fn = nn.CrossEntropyLoss()

    history, best = [], {"val_loss": float("inf"), "epoch": 0, "state": None}
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot_loss, tot_correct, n = 0.0, 0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            model.apply_max_norm()
            tot_loss += loss.item() * len(yb)
            tot_correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
        if sched:
            sched.step()

        row = {"epoch": epoch, "train_loss": tot_loss / n, "train_acc": tot_correct / n}
        if len(yva):
            v = evaluate(model, Xva, yva, device)
            row.update(val_loss=v["loss"], val_acc=v["acc"])
            if v["loss"] < best["val_loss"]:
                best.update(val_loss=v["loss"], val_acc=v["acc"], epoch=epoch,
                            state={k: t.detach().clone() for k, t in model.state_dict().items()})
        history.append(row)

        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            msg = f"{log_prefix}epoch {epoch:4d}  loss {row['train_loss']:.4f}  acc {row['train_acc']:.3f}"
            if len(yva):
                msg += f"  | val loss {row['val_loss']:.4f}  acc {row['val_acc']:.3f}  (best ep {best['epoch']})"
            print(f"{msg}  [{time.time() - t0:.0f}s]", flush=True)
        if args.patience and len(yva) and epoch - best["epoch"] >= args.patience:
            print(f"{log_prefix}early stop at epoch {epoch} (best {best['epoch']})")
            break

    if best["state"] is not None:  # restore best-validation weights
        model.load_state_dict(best["state"])
    else:  # no validation split: keep the last epoch
        best.update(epoch=len(history), val_loss=float("nan"), val_acc=float("nan"))
    return history, best


# ---------------------------------------------------------------------- #
# Checkpoints (used by evaluate_attacks.py)
# ---------------------------------------------------------------------- #
def save_checkpoint(path: Path, model: EEGNeX, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_config": model.config, "state_dict": model.state_dict(), **meta}, path)


def load_checkpoint(path: Path, device: torch.device = torch.device("cpu")) -> tuple[EEGNeX, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


# ---------------------------------------------------------------------- #
def _portable(v):
    """Paths are stored relative to the project folder so results carry no machine paths."""
    if not isinstance(v, Path):
        return v
    try:
        return v.resolve().relative_to(HERE).as_posix()
    except ValueError:
        return v.name


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--protocol", choices=("within", "loso"), default="within")
    p.add_argument("--subjects", type=int, nargs="+", default=list(bci2a.SUBJECTS))
    p.add_argument("--variant", choices=VARIANTS, default="original")
    # preprocessing
    p.add_argument("--l-freq", type=float, default=4.0)
    p.add_argument("--h-freq", type=float, default=40.0)
    p.add_argument("--resample", type=float, default=None, help="Hz (default: keep 250)")
    p.add_argument("--tmin", type=float, default=0.0, help="s after cue")
    p.add_argument("--tmax", type=float, default=4.0, help="s after cue")
    p.add_argument("--drop-artifacts", action="store_true",
                   help="drop expert-marked artifact trials from training data")
    # optimisation
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--cosine", action="store_true", help="cosine learning-rate schedule")
    p.add_argument("--val-fraction", type=float, default=0.2, help="0 = keep last epoch")
    p.add_argument("--patience", type=int, default=0, help="early stopping; 0 = off")
    p.add_argument("--seed", type=int, default=2024)
    # io
    p.add_argument("--device", default="auto")
    p.add_argument("--data-dir", type=Path, default=bci2a.DEFAULT_DATA_DIR)
    p.add_argument("--out-dir", type=Path, default=HERE / "runs")
    p.add_argument("--run-name", default=None, help="default: <protocol>_<variant>_seed<seed>")
    p.add_argument("--log-every", type=int, default=25)
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    device = get_device(args.device)
    cfg = bci2a.PreprocessConfig(l_freq=args.l_freq, h_freq=args.h_freq, resample=args.resample,
                                 tmin=args.tmin, tmax=args.tmax)
    run_dir = args.out_dir / (args.run_name or f"{args.protocol}_{args.variant}_seed{args.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump({"args": {k: _portable(v) for k, v in vars(args).items()},
                   "preprocess": asdict(cfg), "torch": torch.__version__, "device": str(device)},
                  f, indent=2)
    print(f"Run dir: {run_dir}\nDevice: {device} | protocol {args.protocol} | variant {args.variant} "
          f"| input 22 x {cfg.n_times} @ {cfg.sfreq:g} Hz")

    rows = []
    for subject in args.subjects:
        set_seed(args.seed + subject)
        splits = get_splits(args.protocol, subject, cfg, args.data_dir, args.val_fraction,
                            args.seed + subject, args.drop_artifacts)
        model = EEGNeX(n_chans=len(bci2a.EEG_CHANNELS), n_times=cfg.n_times,
                       n_outputs=len(bci2a.CLASSES), variant=args.variant).to(device)
        model.standardizer.fit(torch.as_tensor(splits["train"][0]))
        print(f"\n=== Subject {subject} | train {len(splits['train'][1])}  val {len(splits['val'][1])}  "
              f"test {len(splits['test'][1])} | {model.n_parameters():,} params ===")

        history, best = train_model(model, splits, args, device, log_prefix=f"[S{subject}] ")
        test = evaluate(model, *splits["test"], device)
        print(f"[S{subject}] best epoch {best['epoch']}  val acc {best['val_acc']:.3f}  "
              f"TEST acc {test['acc']:.4f}  kappa {test['kappa']:.4f}")

        sub_dir = run_dir / f"subject_{subject:02d}"
        meta = {
            "subject": subject, "protocol": args.protocol, "preprocess": asdict(cfg),
            "seed": args.seed + subject, "val_fraction": args.val_fraction,
            "drop_artifacts": args.drop_artifacts, "best_epoch": best["epoch"],
            "test_metrics": {k: test[k] for k in ("acc", "kappa", "loss")},
        }
        model.cpu()
        save_checkpoint(sub_dir / "model.pt", model, meta)
        model.to(device)
        with open(sub_dir / "metrics.json", "w") as f:
            json.dump({**meta, "test": test, "best_val_loss": best["val_loss"],
                       "best_val_acc": best["val_acc"]}, f, indent=2)
        with open(sub_dir / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)
        rows.append({"subject": subject, "n_train": len(splits["train"][1]),
                     "n_val": len(splits["val"][1]), "n_test": len(splits["test"][1]),
                     "best_epoch": best["epoch"], "val_acc": round(best["val_acc"], 4),
                     "test_acc": round(test["acc"], 4), "test_kappa": round(test["kappa"], 4)})

    with open(run_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        if len(rows) > 1:
            acc = np.array([r["test_acc"] for r in rows])
            kap = np.array([r["test_kappa"] for r in rows])
            w.writerow({"subject": "mean", "test_acc": round(acc.mean(), 4),
                        "test_kappa": round(kap.mean(), 4)})
            w.writerow({"subject": "std", "test_acc": round(acc.std(ddof=1), 4),
                        "test_kappa": round(kap.std(ddof=1), 4)})
    print("\nSummary:")
    for r in rows:
        print(f"  S{r['subject']}: acc {r['test_acc']:.4f}  kappa {r['test_kappa']:.4f}")
    if len(rows) > 1:
        print(f"  mean acc {np.mean([r['test_acc'] for r in rows]):.4f}  "
              f"kappa {np.mean([r['test_kappa'] for r in rows]):.4f}")
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
