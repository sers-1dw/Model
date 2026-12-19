### File: solution/attacks.py
```python
"""Adversarial attacks for EEGNeX (robustness evaluation).

Untargeted white-box evasion attacks on a classifier ``model`` that maps
``x`` [B, C, T] (float, per-channel z-scored EEG, so ``eps`` is in units of one
channel standard deviation) to logits [B, K]. Every attack increases

    L(x') = CrossEntropy(model(x'), y)        (mean over the batch)

Gradients are taken with respect to the input only, with the model
temporarily in ``eval()`` mode.

Guarantees shared by all attacks
--------------------------------
* ``x_adv`` is detached and has the shape, dtype and device of ``x``. The
  budget holds as measured on the returned tensor (``x_adv - x``), i.e. after
  float rounding.
* ``x``, the model weights and their ``.grad`` fields are never modified. The
  train/eval flag of every sub-module and the global grad mode are restored on
  exit, also when an exception is raised.
* Random numbers come from ``torch.Generator().manual_seed(seed)`` on the CPU
  and are then moved to the device of ``x``. A seed therefore gives the same
  random start on CPU and CUDA, and bit-identical output on the CPU.
* Invalid arguments raise ``ValueError``.

Specification: assignment/task_spec.md.
"""

from __future__ import annotations

import contextlib
import itertools
import math
import operator
from collections.abc import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "fgsm",
    "pgd",
    "universal_perturbation",
    "transfer_attack",
    "channel_mask",
    "band_limit",
]

NORMS = ("linf", "l2")


# --------------------------------------------------------------------------- #
# Argument checks
# --------------------------------------------------------------------------- #
def _real(value, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{name} must be a real number, got {value!r}") from exc
    if math.isnan(out):
        raise ValueError(f"{name} must not be NaN")
    return out


def _check_eps(eps) -> float:
    eps = _real(eps, "eps")
    if not math.isfinite(eps) or eps < 0:
        raise ValueError(f"eps must be finite and >= 0, got {eps}")
    return eps


def _check_count(value, name: str) -> int:
    try:
        n = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if n < 1:
        raise ValueError(f"{name} must be >= 1, got {n}")
    return n


def _check_seed(seed) -> int:
    try:
        return operator.index(seed)
    except TypeError as exc:
        raise ValueError(f"seed must be an integer, got {seed!r}") from exc


def _check_norm(norm) -> str:
    key = norm.lower() if isinstance(norm, str) else None
    if key not in NORMS:
        raise ValueError(f"norm must be one of {NORMS}, got {norm!r}")
    return key


def _check_x(x, name: str = "x") -> torch.Tensor:
    """Validate an input batch [B, C, T]; returns it detached (never copied in place)."""
    if not isinstance(x, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(x).__name__}")
    if not x.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor, got {x.dtype}")
    if x.dim() < 2 or x.shape[0] < 1:
        raise ValueError(f"{name} must have shape [B, C, T] with B >= 1, got {tuple(x.shape)}")
    if not bool(torch.isfinite(x).all()):
        raise ValueError(f"{name} contains NaN or Inf")
    return x.detach()


def _check_y(y, batch: int, device: torch.device) -> torch.Tensor:
    """Validate labels [B] (integers >= 0); returns int64 labels on ``device``."""
    if not isinstance(y, torch.Tensor):
        try:
            y = torch.as_tensor(y)
        except Exception as exc:
            raise ValueError(f"y must be a tensor of class labels, got {type(y).__name__}") from exc
    if y.dtype == torch.bool or y.is_floating_point() or y.is_complex():
        raise ValueError(f"y must hold integer class labels, got {y.dtype}")
    if y.dim() != 1:
        raise ValueError(f"y must have shape [B], got {tuple(y.shape)}")
    if y.shape[0] != batch:
        raise ValueError(f"batch size mismatch: x has {batch} trials, y has {y.shape[0]}")
    y = y.detach().to(device=device, dtype=torch.long)
    if bool((y < 0).any()):
        raise ValueError("y must hold labels >= 0")
    return y


# --------------------------------------------------------------------------- #
# Model state and gradients
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def _attack_mode(model):
    """eval() mode and gradients enabled inside; previous state restored on exit."""
    modes = [(m, m.training) for m in model.modules()] if isinstance(model, nn.Module) else []
    try:
        with torch.inference_mode(False), torch.enable_grad():
            if isinstance(model, nn.Module):
                model.eval()
            yield
    finally:
        # Restore each sub-module's own flag (model.train(flag) would flatten mixed modes).
        for module, training in modes:
            module.training = training


def _model_device(model):
    if isinstance(model, nn.Module):
        for t in itertools.chain(model.parameters(), model.buffers()):
            return t.device
    return None


def _ce_loss(logits, y: torch.Tensor) -> torch.Tensor:
    if not isinstance(logits, torch.Tensor) or logits.dim() != 2 or logits.shape[0] != y.shape[0]:
        shape = tuple(logits.shape) if isinstance(logits, torch.Tensor) else type(logits).__name__
        raise ValueError(f"model must return logits of shape [{y.shape[0]}, K], got {shape}")
    if bool((y >= logits.shape[1]).any()):
        raise ValueError(f"y has labels >= the number of classes ({logits.shape[1]})")
    return F.cross_entropy(logits, y)  # mean over the batch


def _grad(model, y: torch.Tensor, leaf: torch.Tensor, base: torch.Tensor | None = None) -> torch.Tensor:
    """Gradient of the mean CE w.r.t. ``leaf``; the model input is ``leaf`` or ``base + leaf``.

    Only the input gradient is computed (torch.autograd.grad), so parameter
    ``.grad`` fields are left untouched.
    """
    leaf = leaf.detach().clone().requires_grad_(True)
    inp = leaf if base is None else base + leaf
    loss = _ce_loss(model(inp), y)
    if not loss.requires_grad:
        return torch.zeros_like(leaf)
    (grad,) = torch.autograd.grad(loss, leaf, allow_unused=True)
    if grad is None:
        return torch.zeros_like(leaf)
    return torch.nan_to_num(grad)


# --------------------------------------------------------------------------- #
# Norms, projections, random numbers
# --------------------------------------------------------------------------- #
def _per_sample(values: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Reshape a [B] tensor so that it broadcasts over ``like`` [B, ...]."""
    return values.reshape(-1, *([1] * (like.dim() - 1)))


def _sample_norms(v: torch.Tensor) -> torch.Tensor:
    """Per-sample L2 norm over all non-batch axes, in float64 (no under/overflow)."""
    return v.detach().reshape(v.shape[0], -1).to(torch.float64).norm(dim=1)


def _unit_l2(v: torch.Tensor) -> torch.Tensor:
    """v / ||v||_2 per sample; samples with zero norm stay zero."""
    n = _sample_norms(v)
    inv = torch.where(n > 0, n.reciprocal(), torch.zeros_like(n))
    return (v.to(torch.float64) * _per_sample(inv, v)).to(v.dtype)


def _project_l2(d: torch.Tensor, eps: float) -> torch.Tensor:
    """P(d) = d * min(1, eps / ||d||_2) per sample."""
    n = _sample_norms(d)
    scale = torch.where(n > eps, eps / n, torch.ones_like(n))
    return (d.to(torch.float64) * _per_sample(scale, d)).to(d.dtype)


def _enforce_linf(x: torch.Tensor, x_adv: torch.Tensor, eps: float) -> torch.Tensor:
    """Make max|x_adv - x| <= eps hold exactly as measured, despite rounding in x + delta."""
    for _ in range(4):
        bad = (x_adv - x).abs() > eps
        if not bool(bad.any()):
            break
        x_adv = torch.where(bad, torch.nextafter(x_adv, x), x_adv)
    return x_adv


def _enforce_l2(x: torch.Tensor, x_adv: torch.Tensor, eps: float) -> torch.Tensor:
    """Make ||x_adv - x||_2 <= eps hold per sample as measured, despite rounding."""
    for k in range(10):
        d = x_adv - x
        n = _sample_norms(d)
        over = n > eps
        if not bool(over.any()):
            break
        target = (eps - (n - eps) * float(2 ** k)).clamp_min(0.0)
        scale = torch.where(over, target / n, torch.ones_like(n))
        shrunk = x + (d.to(torch.float64) * _per_sample(scale, d)).to(d.dtype)
        x_adv = torch.where(_per_sample(over, d), shrunk, x_adv)
    return x_adv


def _uniform(shape, eps: float, gen: torch.Generator) -> torch.Tensor:
    """U(-eps, eps) samples (float32, CPU) from ``gen``."""
    return torch.empty(shape, dtype=torch.float32).uniform_(-eps, eps, generator=gen)


# --------------------------------------------------------------------------- #
# Attacks
# --------------------------------------------------------------------------- #
def fgsm(model, x, y, eps):
    """Fast gradient sign method: ``x_adv = x + eps * sign(grad_x L(x))``.

    ``x`` [B, C, T] float, ``y`` int64 [B]. Returns ``x_adv`` (detached, same
    shape, dtype and device as ``x``) with ``max|x_adv - x| <= eps``.
    """
    eps = _check_eps(eps)
    x0 = _check_x(x)
    y0 = _check_y(y, x0.shape[0], x0.device)
    if eps == 0.0:
        return x0.clone()
    with _attack_mode(model):
        g = _grad(model, y0, x0)
        x_adv = _enforce_linf(x0, x0 + eps * g.sign(), eps)
    return x_adv.detach()


def pgd(model, x, y, eps, alpha=None, steps=10, norm="linf", random_start=True, seed=0):
    """Projected gradient descent (Madry et al., 2018) under an L-inf or L2 budget.

    L-inf: ``x_0 = x + u``, ``u ~ U(-eps, eps)`` (or ``x_0 = x``), then
        ``x_{t+1} = x + clip(x_t + alpha * sign(g(x_t)) - x, -eps, eps)``.
    L2: ``x_0 = x + d_0`` with ``d_0`` a random direction of L2 norm
        ``r * eps``, ``r ~ U(0, 1)`` (or ``x_0 = x``), then
        ``x_{t+1} = x + P(x_t + alpha * g(x_t) / ||g(x_t)||_2 - x)`` with
        ``P(d) = d * min(1, eps / ||d||_2)``.

    Norms and projections are per sample over (C, T). ``alpha`` defaults to
    ``2.5 * eps / steps``. Returns the last iterate ``x_steps`` (detached, same
    shape, dtype and device as ``x``).
    """
    eps = _check_eps(eps)
    steps = _check_count(steps, "steps")
    norm = _check_norm(norm)
    if alpha is None:
        alpha = 2.5 * eps / steps
    else:
        alpha = _real(alpha, "alpha")
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError(f"alpha must be finite and >= 0, got {alpha}")
    seed = _check_seed(seed)
    x0 = _check_x(x)
    y0 = _check_y(y, x0.shape[0], x0.device)
    if eps == 0.0:
        return x0.clone()

    gen = torch.Generator().manual_seed(seed)
    with _attack_mode(model):
        if norm == "linf":
            if random_start:
                u = _uniform(tuple(x0.shape), eps, gen).to(device=x0.device, dtype=x0.dtype)
                x_t = x0 + u
            else:
                x_t = x0.clone()
            for _ in range(steps):
                g = _grad(model, y0, x_t)
                x_t = x0 + torch.clamp(x_t + alpha * g.sign() - x0, -eps, eps)
            x_adv = _enforce_linf(x0, x_t, eps)
        else:
            if random_start:
                direction = _unit_l2(torch.randn(tuple(x0.shape), generator=gen, dtype=torch.float32))
                radius = torch.rand(x0.shape[0], generator=gen, dtype=torch.float32) * eps
                d0 = direction * _per_sample(radius, direction)
                x_t = x0 + d0.to(device=x0.device, dtype=x0.dtype)
            else:
                x_t = x0.clone()
            for _ in range(steps):
                g = _grad(model, y0, x_t)
                x_t = x0 + _project_l2(x_t + alpha * _unit_l2(g) - x0, eps)
            x_adv = _enforce_l2(x0, x_t, eps)
    return x_adv.detach()


def _batch(batch, device):
    try:
        xb, yb = batch
    except (TypeError, ValueError) as exc:
        raise ValueError("loader must yield (x, y) pairs") from exc
    if not isinstance(xb, torch.Tensor):
        try:
            xb = torch.as_tensor(xb)
        except Exception as exc:
            raise ValueError("loader yielded an x batch that is not array-like") from exc
    if device is not None:
        xb = xb.to(device)
    xb = _check_x(xb, "x batch")
    return xb, _check_y(yb, xb.shape[0], xb.device)


def universal_perturbation(model, loader, eps, epochs=5, seed=0):
    """One input-agnostic L-inf perturbation ``delta`` [C, T] (sign-gradient ascent).

    ``delta_0 ~ U(-eps, eps)``. For each of ``epochs`` passes over ``loader``
    (an iterable of ``(x [B, C, T], y [B])`` batches), for each batch:
    ``delta <- clip(delta + (eps / 10) * sign(grad_delta L(x + delta)), -eps, eps)``.

    Batches are moved to the model's device. Returns ``delta`` (detached) with
    ``max|delta| <= eps``, to be applied as ``x + delta`` to every trial.
    """
    eps = _check_eps(eps)
    epochs = _check_count(epochs, "epochs")
    seed = _check_seed(seed)
    if loader is None:
        raise ValueError("loader must be an iterable of (x, y) batches")
    if isinstance(loader, Iterator):  # a one-shot iterator: keep its batches for several passes
        loader = list(loader)
    device = _model_device(model)
    gen = torch.Generator().manual_seed(seed)
    step = eps / 10.0
    delta = None

    with _attack_mode(model):
        for _ in range(epochs):
            n_batches = 0
            for batch in loader:
                xb, yb = _batch(batch, device)
                if delta is None:
                    shape = tuple(xb.shape[1:])
                    if eps == 0.0:
                        return torch.zeros(shape, dtype=xb.dtype, device=xb.device)
                    delta = _uniform(shape, eps, gen).to(device=xb.device, dtype=xb.dtype)
                elif tuple(xb.shape[1:]) != tuple(delta.shape):
                    raise ValueError(
                        f"all batches must have trial shape {tuple(delta.shape)}, "
                        f"got {tuple(xb.shape[1:])}"
                    )
                xb = xb.to(device=delta.device, dtype=delta.dtype)
                yb = yb.to(delta.device)
                g = _grad(model, yb, delta, base=xb)
                delta = torch.clamp(delta + step * g.sign(), -eps, eps)
                n_batches += 1
            if n_batches == 0:
                raise ValueError("loader yielded no batches")
    return delta.detach()


def transfer_attack(surrogate, victim, x, y, eps, steps=10, seed=0):
    """Black-box transfer: craft ``x_adv`` on ``surrogate`` and return it.

    ``x_adv = pgd(surrogate, x, y, eps, steps=steps, norm="linf", seed=seed)``.
    ``victim`` is neither queried nor differentiated here (its mode is not
    touched either); the caller evaluates ``x_adv`` on it.
    """
    return pgd(surrogate, x, y, eps, steps=steps, norm="linf", seed=seed)


# --------------------------------------------------------------------------- #
# Perturbation constraints
# --------------------------------------------------------------------------- #
def channel_mask(delta, channels):
    """Keep ``delta`` [..., C, T] on the listed channels and set all others to exactly 0.

    ``channels``: channel indices (list, tuple, int or integer tensor; negative
    indices count from the end), or a boolean mask of length C. Returns a new
    tensor; ``delta`` is not modified.
    """
    if not isinstance(delta, torch.Tensor):
        delta = torch.as_tensor(delta)
    if delta.dim() < 2:
        raise ValueError(f"delta must have shape [..., C, T], got {tuple(delta.shape)}")
    n_chans = delta.shape[-2]

    if isinstance(channels, torch.Tensor):
        idx = channels.detach().reshape(-1)
    else:
        if isinstance(channels, (int, np.integer)):
            channels = [channels]
        try:
            idx = torch.as_tensor(list(channels)).reshape(-1)
        except Exception as exc:
            raise ValueError(f"channels must be a list of channel indices, got {channels!r}") from exc

    mask = torch.zeros(n_chans, dtype=torch.bool, device=delta.device)
    if idx.numel() > 0:
        if idx.dtype == torch.bool:
            if idx.numel() != n_chans:
                raise ValueError(f"boolean channel mask must have length {n_chans}, got {idx.numel()}")
            mask = idx.to(delta.device)
        else:
            if idx.is_floating_point() or idx.is_complex():
                raise ValueError(f"channels must be integer indices, got dtype {idx.dtype}")
            idx = idx.to(device=delta.device, dtype=torch.long)
            if bool(((idx < -n_chans) | (idx >= n_chans)).any()):
                raise ValueError(f"channel indices must be in [-{n_chans}, {n_chans}), got {idx.tolist()}")
            mask[idx] = True

    zero = torch.zeros((), dtype=delta.dtype, device=delta.device)
    return torch.where(mask.unsqueeze(-1), delta, zero)


def band_limit(delta, sfreq, f_lo, f_hi):
    """Keep only the spectral content of ``delta`` [..., T] in [f_lo, f_hi] Hz.

    ``irfft(rfft(delta) * m, n=T)`` along the last axis, with ``m(f) = 1`` for
    ``f_lo <= f <= f_hi`` and 0 otherwise, ``f = rfftfreq(T, 1 / sfreq)``.
    Computed in float64; returns a new tensor with the shape, dtype and device
    of ``delta``. Differentiable with respect to ``delta``.
    """
    if not isinstance(delta, torch.Tensor):
        delta = torch.as_tensor(delta)
    if not delta.is_floating_point():
        raise ValueError(f"delta must be a floating-point tensor, got {delta.dtype}")
    if delta.dim() < 1 or delta.shape[-1] < 1:
        raise ValueError(f"delta must have shape [..., T] with T >= 1, got {tuple(delta.shape)}")
    sfreq = _real(sfreq, "sfreq")
    if not math.isfinite(sfreq) or sfreq <= 0:
        raise ValueError(f"sfreq must be finite and > 0, got {sfreq}")
    f_lo = _real(f_lo, "f_lo")
    f_hi = _real(f_hi, "f_hi")
    if f_lo > f_hi:
        raise ValueError(f"f_lo must be <= f_hi, got f_lo={f_lo}, f_hi={f_hi}")

    n_times = delta.shape[-1]
    freqs = np.fft.rfftfreq(n_times, d=1.0 / sfreq)
    keep = torch.as_tensor((freqs >= f_lo) & (freqs <= f_hi), device=delta.device)
    spectrum = torch.fft.rfft(delta.to(torch.float64), n=n_times, dim=-1)
    spectrum = spectrum * keep.to(torch.float64)
    out = torch.fft.irfft(spectrum, n=n_times, dim=-1)
    return out.to(delta.dtype)
```

### File: solution/evaluate.py
```python
"""Robustness evaluation: clean accuracy, robust accuracy and attack success rate per eps.

``evaluate`` runs FGSM and PGD (L-inf) for every eps of ``eps_list`` and writes
one row per (eps, attack) to a CSV file. See assignment/task_spec.md.

Metrics (per row)
-----------------
clean_acc     mean[argmax model(x) == y]
robust_acc    mean[argmax model(x_adv) == y]
success_rate  (trials correct on x and wrong on x_adv) / (trials correct on x),
              0 if no trial is correct on x
"""

from __future__ import annotations

import csv
import numbers

import torch
import torch.nn as nn

try:
    from .attacks import _check_count, _check_eps, _check_seed, _check_x, _check_y, fgsm, pgd
except ImportError:  # run as a script from inside solution/
    from attacks import _check_count, _check_eps, _check_seed, _check_x, _check_y, fgsm, pgd  # type: ignore[no-redef]

__all__ = ["evaluate", "ATTACKS", "COLUMNS"]

ATTACKS = ("fgsm", "pgd")
COLUMNS = ("attack", "eps", "clean_acc", "robust_acc", "success_rate")


@torch.no_grad()
def _predict(model, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    """Predicted classes in eval mode; each sub-module's train/eval flag is restored."""
    modes = [(m, m.training) for m in model.modules()] if isinstance(model, nn.Module) else []
    try:
        if isinstance(model, nn.Module):
            model.eval()
        preds = [model(x[i:i + batch_size]).argmax(dim=1) for i in range(0, x.shape[0], batch_size)]
    finally:
        for module, training in modes:
            module.training = training
    return torch.cat(preds)


def _eps_values(eps_list) -> list[float]:
    if isinstance(eps_list, torch.Tensor):
        items = eps_list.detach().reshape(-1).tolist()
    elif isinstance(eps_list, numbers.Real):
        items = [eps_list]
    else:
        try:
            items = list(eps_list)
        except TypeError as exc:
            raise ValueError(f"eps_list must be an iterable of numbers, got {eps_list!r}") from exc
    return [_check_eps(e) for e in items]


def evaluate(model, x, y, eps_list, out_csv="results.csv", steps=10, seed=0) -> list[dict]:
    """Evaluate FGSM and PGD (L-inf) on ``(x, y)`` for every eps in ``eps_list``.

    For each eps (in the given order) and each attack in ("fgsm", "pgd"), one
    row ``{"attack", "eps", "clean_acc", "robust_acc", "success_rate"}`` is
    computed. "pgd" is ``pgd(model, x, y, eps, norm="linf", steps=steps,
    seed=seed)``. The rows are written to ``out_csv`` (header row, columns in
    that order; ``out_csv=None`` skips writing) and returned.
    """
    eps_values = _eps_values(eps_list)
    steps = _check_count(steps, "steps")
    seed = _check_seed(seed)
    x0 = _check_x(x)
    y0 = _check_y(y, x0.shape[0], x0.device)

    n = y0.shape[0]
    clean_ok = _predict(model, x0) == y0
    n_clean = int(clean_ok.sum())
    clean_acc = n_clean / n

    rows: list[dict] = []
    for eps in eps_values:
        for attack in ATTACKS:
            if attack == "fgsm":
                x_adv = fgsm(model, x0, y0, eps)
            else:
                x_adv = pgd(model, x0, y0, eps, steps=steps, norm="linf", seed=seed)
            adv_ok = _predict(model, x_adv) == y0
            n_flipped = int((clean_ok & ~adv_ok).sum())
            rows.append({
                "attack": attack,
                "eps": eps,
                "clean_acc": clean_acc,
                "robust_acc": int(adv_ok.sum()) / n,
                "success_rate": n_flipped / n_clean if n_clean else 0.0,
            })

    if out_csv is not None:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(COLUMNS))
            writer.writeheader()
            writer.writerows(rows)
    return rows
```