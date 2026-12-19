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
