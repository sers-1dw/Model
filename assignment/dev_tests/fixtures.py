"""Shared fixtures for the attack tests (development and evaluation tests).

The target model is the project's own EEGNeX (``eegnex.EEGNeX``, variant
"original", 22 channels x 1000 samples, 4 classes).

make_model(train=True)
    EEGNeX on CPU, in eval mode, taking per-channel standardized input.
    train=True: the subject-1 checkpoint from the project's GPU training run
    (fixture_model.pt = runs/within_original_seed2024/subject_01/model.pt,
    trained on session T only). The checkpoint's built-in standardizer
    statistics are applied by fixed_batch() instead, and the model's
    standardizer is set to identity. The model computes the same function;
    only the input scale changes (z-scores instead of microvolts).
    train=False: untrained EEGNeX from a fixed seed (fast; for input checks).

fixed_batch(n)
    n trials of subject 1, session E (never seen in training), in a fixed
    class-balanced order (left, right, feet, tongue, left, ...), standardized
    with the checkpoint's statistics. Returns new tensors on every call:
    x float32 [n, 22, 1000], y int64 [n].

acc(model, x, y)
    Accuracy in [0, 1], computed in eval mode without gradients. The model's
    previous train/eval mode is restored.

The data comes from the local BCI IV 2a files (downloaded by bci2a.py if
missing).
"""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bci2a  # noqa: E402
from eegnex import EEGNeX  # noqa: E402
from train import load_checkpoint  # noqa: E402

N_CHANS, N_OUTPUTS, N_TIMES = 22, 4, 1000
CKPT = HERE / "fixture_model.pt"


@lru_cache(maxsize=1)
def _checkpoint():
    model, ck = load_checkpoint(CKPT, torch.device("cpu"))
    mean = model.standardizer.mean.clone()  # (1, C, 1)
    std = model.standardizer.std.clone()
    return model.state_dict(), ck, mean, std


def make_model(train: bool = True, seed: int = 0) -> torch.nn.Module:
    torch.manual_seed(seed)
    model = EEGNeX(N_CHANS, N_TIMES, N_OUTPUTS, variant="original")
    if train:
        state, _, _, _ = _checkpoint()
        model.load_state_dict(state)
    model.set_standardization(torch.zeros(N_CHANS), torch.ones(N_CHANS))  # input is z-scored
    for p in model.parameters():
        p.grad = None
    return model.eval()


@lru_cache(maxsize=1)
def _session_e():
    _, ck, mean, std = _checkpoint()
    cfg = bci2a.PreprocessConfig(**ck["preprocess"])
    ep = bci2a.load_session(1, "E", cfg)
    z = ((torch.as_tensor(ep.X) - mean) / std).numpy().astype(np.float32)
    # Fixed class-balanced order: k-th trial of each class, classes interleaved.
    rank = np.zeros(len(ep.y), dtype=np.int64)
    for c in range(N_OUTPUTS):
        idx = np.flatnonzero(ep.y == c)
        rank[idx] = np.arange(len(idx))
    order = np.lexsort((ep.y, rank))
    return z[order], ep.y[order]


def fixed_batch(n: int, seed=None):
    """n trials of subject 1, session E, as (x [n, 22, 1000], y [n]).

    seed=None: the first n trials in the fixed class-balanced order.
    seed set: a reproducible permutation of all session-E trials, then the
    first n, so different seeds give different (overlapping) batches.
    """
    z, y = _session_e()
    if not 1 <= n <= len(y):
        raise ValueError(f"n must be in 1..{len(y)}")
    if seed is None:
        idx = np.arange(n)
    else:
        idx = np.random.default_rng(seed).permutation(len(y))[:n]
    return torch.tensor(z[idx]), torch.tensor(y[idx], dtype=torch.long)


@torch.no_grad()
def acc(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    was_training = model.training
    model.eval()
    try:
        return (model(x).argmax(1) == y).float().mean().item()
    finally:
        model.train(was_training)
