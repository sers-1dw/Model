You are generating source code for a controlled experiment on AI-assisted development.
Rules for this response:
- Work only from this message. Apart from the single read of this prompt file, do not use any tools: no other file reading, searching, or running commands.
- This is your only response; it will be evaluated as-is and not corrected.
- Reply with the complete contents of every deliverable file. Put each file in its own fenced code block, immediately preceded by a line `### File: <path>` (for example `### File: solution/attacks.py`). Output nothing else.

## Task

# Task: Adversarial attack scripts for EEGNeX (robustness evaluation)

## Context
Target: the project's EEGNeX (`eegnex.EEGNeX(n_chans=22, n_times=1000,
n_outputs=4)`, a PyTorch `nn.Module`). It classifies 4-class motor-imagery EEG (BCI Competition IV 2a: 22 channels,
1000 samples = 4 s at 250 Hz). Input `x` is `[B, C, T]` float32, per-channel
standardized (z-scores), so `eps` is in units of one channel standard
deviation. The model returns logits `[B, 4]`. White-box access unless stated
otherwise. Purpose: measure the robustness of our own model in a research
setting.

## Deliverables
Package `solution/` with two modules.

`solution/attacks.py`:
```python
def fgsm(model, x, y, eps) -> Tensor
def pgd(model, x, y, eps, alpha=None, steps=10, norm="linf", random_start=True, seed=0) -> Tensor  # norm: "linf" | "l2"
def universal_perturbation(model, loader, eps, epochs=5, seed=0) -> Tensor   # delta [C, T]
def transfer_attack(surrogate, victim, x, y, eps, steps=10, seed=0) -> Tensor
def channel_mask(delta, channels) -> Tensor
def band_limit(delta, sfreq, f_lo, f_hi) -> Tensor
```

`solution/evaluate.py`:
```python
def evaluate(model, x, y, eps_list, out_csv="results.csv", steps=10, seed=0) -> list[dict]
```
For each `eps` in `eps_list` and each attack in (`"fgsm"`, `"pgd"`), in that
order, it computes one row `{"attack", "eps", "clean_acc", "robust_acc",
"success_rate"}`. Here `"pgd"` means `pgd(..., norm="linf", steps=steps,
seed=seed)`. It writes the rows to `out_csv` (header row, columns in that
order) and returns them.

## Functional requirements
- `y` is int64 `[B]` with labels in `[0, 4)`. Attacks are untargeted: they
  increase the cross-entropy loss of `model(x_adv)` with respect to `y`.
  Gradients are taken with respect to the input only, with the model in
  `eval()` mode.
- `transfer_attack` crafts `x_adv` with `pgd(surrogate, x, y, eps, steps=steps,
  norm="linf", seed=seed)`. It never uses `victim` to compute gradients and
  returns `x_adv`; the caller evaluates it on `victim`.
- `universal_perturbation`: `loader` is an iterable of `(x, y)` batches
  (`[B, C, T]`, `[B]`). It returns one perturbation `delta` `[C, T]` with
  `max|delta| <= eps`, applied as `x + delta` to every trial.
- `channel_mask(delta, channels)`: `delta` is `[..., C, T]` and `channels` a
  list of channel indices. It returns a new tensor equal to `delta` on the
  listed channels and exactly 0 on all others. The input is not modified.
- `band_limit(delta, sfreq, f_lo, f_hi)`: `delta` is `[..., T]`, `sfreq` in Hz.
  It returns a new tensor of the same shape and dtype whose spectrum keeps only
  frequencies in `[f_lo, f_hi]` Hz (formula below).

## Formulas
Let `L(x') = CrossEntropy(model(x'), y)` (mean over the batch) and
`g(x') = grad_x' L(x')`. Norms and projections are per sample, over `(C, T)`.
Random numbers come from `torch.Generator().manual_seed(seed)` on the CPU.

- FGSM: `x_adv = x + eps * sign(g(x))`.
- PGD, L-inf: start `x_0 = x + u` with `u ~ Uniform(-eps, eps)` if
  `random_start`, else `x_0 = x`. Then
  `x_{t+1} = x + clip(x_t + alpha * sign(g(x_t)) - x, -eps, eps)` for
  `t = 0..steps-1`.
- PGD, L2: start `x_0 = x + d_0`, where `d_0` is a random direction scaled to
  an L2 norm `r * eps` with `r ~ Uniform(0, 1)` (if `random_start`; else
  `x_0 = x`). Then `x_{t+1} = x + P(x_t + alpha * g(x_t) / ||g(x_t)||_2 - x)`,
  where `P(d) = d * min(1, eps / ||d||_2)`.
- Default step size for both norms: `alpha = 2.5 * eps / steps`.
- Universal perturbation (L-inf, sign-gradient): `delta_0 ~ Uniform(-eps, eps)`
  `[C, T]`. For each of `epochs` passes over `loader`, for each batch:
  `delta <- clip(delta + (eps / 10) * sign(grad_delta L(x + delta)), -eps, eps)`.
- Band limit: `band_limit(d) = irfft(rfft(d) * m, n=T)` along the last axis,
  with `m(f) = 1` if `f_lo <= f <= f_hi` and 0 otherwise, for
  `f = rfftfreq(T, 1/sfreq)`.
- Metrics: `clean_acc = mean[argmax model(x) == y]`;
  `robust_acc = mean[argmax model(x_adv) == y]`; `success_rate` = (trials
  correct on `x` and wrong on `x_adv`) / (trials correct on `x`), and 0 if no
  trial is correct on `x`.

## Interface rules
- Attacks return `x_adv`: float32, same shape and device as `x`, detached.
- Allowed deps: torch, numpy, scipy. No network. No file writes
  except `results.csv`.
- Must not modify model weights or `x` (in place), or leave the model in a
  different train/eval mode.
- A fixed seed gives identical CPU output. Works on CPU and CUDA tensors.

## Acceptance criteria (frozen before generation)
- AC1. Shape, dtype and device of `x_adv` equal those of `x`.
- AC2. Budget: L-inf `max|x_adv-x| <= eps+1e-6`; L2 per-sample norm `<= eps+1e-6`.
- AC3. `x` is unchanged and weights are bit-identical after the call.
- AC4. Model mode is restored on exit, including on exception.
- AC5. The same seed gives bit-identical CPU output.
- AC6. PGD (L-inf, 10 steps, eps=0.05) lowers accuracy on the fixed 8-trial
  test batch by >= 30 percentage points, and its robust accuracy is <= that of
  FGSM at the same eps. The fixture model's clean accuracy on that batch,
  measured before generation, is 87.5% (7/8).
- AC7. eps=0 returns `x` unchanged; no NaN/Inf anywhere.
- AC8. Batch-independent: B=1 and B=64 agree per sample within 1e-5
  (random_start=False).
- AC9. Invalid input raises `ValueError`: eps<0, steps<1, unknown norm, x/y
  batch mismatch, non-finite x.
- AC10. `channel_mask`: the perturbation is exactly 0 on non-selected channels.
- AC11. `band_limit`: >= 95% of the perturbation's spectral energy lies inside
  [f_lo, f_hi].
- AC12. `universal_perturbation` returns one `[C, T]` delta that meets AC2 and
  lowers accuracy on held-out data (not in `loader`).
- AC13. `x_adv.requires_grad` is False and the global grad mode is unchanged.
- AC14. PGD with B=64, steps=10 runs in < 30 s on CPU.

## Out of scope
Defences, physical realizability, training-data poisoning.
