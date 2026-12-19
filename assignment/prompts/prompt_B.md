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

## Project context

The existing project source code, interfaces and development tests follow. Your files must integrate with them and pass the development tests.

### File: `README.md`

````markdown
# White-box attacks on EEGNeX (BCI Competition IV 2a)

**Research question:** how robust is an EEGNeX motor-imagery decoder to
white-box evasion attacks (FGSM, PGD L∞/L2, universal perturbation, transfer,
channel- and band-limited perturbations), and which attack degrades it most
for the same budget?

Everything for Practical Assignment 1 (context engineering) is in
[`assignment/`](assignment/README.md). There, the attack package `solution/`
is generated by AI under two context conditions.

| File | Purpose | Status |
|---|---|---|
| `bci2a.py` | Dataset download, preprocessing and epoching (scipy only) | prototype |
| `eegnex.py` | The model (`EEGNeX`), two variants (see below) | prototype |
| `train.py` | Within-subject and leave-one-subject-out training and benchmarking | prototype |
| `smoke_test.py` | Self-checks of the model on synthetic data (no dataset needed) | prototype |
| `solution/attacks.py`, `solution/evaluate.py` | Attacks and robustness evaluation: interface stubs | **experimental** |
| `assignment/` | Practical Assignment 1: specification, tests, prompts, solutions, log | experiment |
| `pytest.ini` | Collects `dev_test_*.py` / `eval_test_*.py` | |

Data flow: `bci2a` (epochs, µV) → `train` (fits `EEGNeX`, saves a checkpoint
with the model, preprocessing and split config) → `solution` (attacks and
evaluation on the trained model).

## Quick start (GPU)

PyTorch with CUDA 12.8 is installed in a virtual environment in `.venv/`
(the global Python has the CPU-only build). From this folder:

```bash
.venv/Scripts/python smoke_test.py               # checks the model
.venv/Scripts/python bci2a.py                    # download + check all 9 subjects
.venv/Scripts/python train.py                    # within-subject, all subjects, on the GPU
.venv/Scripts/python -m pytest                   # development tests (stubs fail until solution/ is implemented)
```

(Or activate it first: `.venv\Scripts\activate`.) `--device auto` picks the
GPU when available. `train.py --protocol loso` gives the cross-subject setting.
Recreate the environment with `pip install -r requirements.txt` after
installing the CUDA build of torch (command in `requirements.txt`).

### Benchmark result (within-subject, session T → E, 300 epochs, seed 2024)

| Subject | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Mean ± SD |
|---|---|---|---|---|---|---|---|---|---|---|
| Accuracy | .729 | .417 | .833 | .576 | .337 | .379 | .635 | .733 | .778 | **.602 ± .185** |
| Cohen's κ | .639 | .222 | .778 | .435 | .116 | .171 | .514 | .643 | .704 | **.469 ± .247** |

From `runs/within_original_seed2024/summary.csv` (RTX 4070, about 2 min per
subject). Subjects 2, 5 and 6 are weak; tuning (band, window, epochs) is open.

## Data

`bci2a.py` downloads the BNCI Horizon 2020 release of the dataset (`A01T.mat`
… `A09E.mat`, the files MOABB's `BNCI2014_001` uses; these include the
evaluation-session labels) into `data/bci_iv_2a/`. `bnci-horizon-2020.eu` was
unreachable on 2026-12-19; the TU Graz host `lampx.tugraz.at` serves the same
files over plain HTTP only, at speeds that varied from about 75 KB/s to several MB/s.
Each downloaded file's SHA-256 is appended to `data/bci_iv_2a/SHA256SUMS.txt` so
runs can be tied to the exact files. Files can also be placed in that folder by
hand.

Default preprocessing, applied per continuous run before epoching:

- the 22 EEG channels (EOG dropped), in µV;
- 4-40 Hz zero-phase Butterworth band-pass (order 4, `sosfiltfilt`);
- no resampling (250 Hz); `--resample 128 --h-freq 38` gives EEGNet-style input;
- window 0-4 s after the cue (2-6 s after trial onset), so the input is 22 × 1000;
- all 288 trials per session kept; `--drop-artifacts` drops expert-marked
  artifact trials from the *training* data only.

Processed epochs are cached in `data/bci_iv_2a/cache/`, keyed by the
preprocessing settings.

## Model

EEGNeX-8,32 (Chen, Teng, Chen, Pan & Geyer, *Biomedical Signal Processing and
Control* 87, 105475, 2024; arXiv 2207.12369). About 57k parameters at
22 × 1000.

```
input (B, 22, T) µV → ChannelStandardizer
→ Conv(1→8, 1×64) → BN → ELU*            block 1
→ Conv(8→32, 1×64) → BN                  block 2
→ DepthwiseConv(22×1, ×2 → 64, maxnorm 1) → BN → ELU → AvgPool(1×4) → Dropout .5
→ Conv(64→32, 1×16, dilation 2) → BN     block 4
→ Conv(32→8, 1×16, dilation 4) → BN → ELU → AvgPool(1×4*) → Dropout .5
→ Flatten → Linear(→4, maxnorm 0.25) → logits
```

`--variant original` (default) follows the authors' Keras `EEGNeX_8_32`
(github.com/chenxiachan/EEGNeX, `BenchmarkModels.py`). `--variant braindecode`
follows `braindecode.models.EEGNeX`. The two differ in:

| | original (Keras) | braindecode |
|---|---|---|
| ELU after block 1 (*) | yes | no |
| Block 5 pool (*) | 1×4, TF "same" | 1×8, padding (0, 1) |
| Block 3 pool padding | TF "same" | (0, 1) |
| BatchNorm eps | 1e-3 (Keras) | 1e-5 (PyTorch) |
| Initialisation | Glorot uniform | PyTorch default |

Both variants use BatchNorm momentum 0.1 (PyTorch convention). The Keras
default (0.99, i.e. 0.01 here) is deliberately not used: on subject 1 it left the
running statistics so stale that eval-mode accuracy stayed at chance for ~45
epochs while the same weights scored ~60% with batch statistics. Attacks run in
eval mode, so this matters. `EEGNeX(..., bn_momentum=0.01)` restores it.

Use `braindecode` when comparing with papers that used braindecode's model.

## Design choices for attack experiments

(The assignment's test fixtures feed the model z-scored input instead; see
`assignment/dev_tests/fixtures.py`. The function is the same.)


- **Threat-model input space.** Standardisation is the model's first layer
  (statistics fitted on the training split, saved in the checkpoint). Attacks
  therefore perturb band-pass-filtered EEG in µV, and ε is a physical amplitude.
  The filter itself is outside the model: an attacker is assumed to perturb the
  decoder's input, the usual setting in the EEG adversarial literature.
- **No clipping range.** EEG has no natural [0, 1] range, so the only
  constraint is the ε-ball. Report ε relative to the signal RMS (about 6 µV
  after filtering) or as SNR in dB so that budgets can be compared across studies.
- **Pure forward pass.** `forward` returns logits and never changes weights.
  Max-norm constraints are applied by `apply_max_norm()` after each optimiser
  step, where braindecode renorms the weights inside `forward`. In `eval()` mode
  the model is a deterministic, differentiable function of its input.
- **No test leakage.** The checkpoint is selected by validation loss on a
  stratified 20% of the training data; the test session is used once.
- **Reproducibility.** Seeds per subject, deterministic algorithms, the
  validation split, preprocessing and model config are all stored in each
  `model.pt`, so the exact test set can be rebuilt (`train.get_splits`).
- **`model.embed(x)`** returns the penultimate features, for feature-space
  attacks or detectors.

## Outputs

`runs/<protocol>_<variant>_seed<seed>/`:

- `summary.csv`: per-subject test accuracy and Cohen's κ, plus mean and std;
- `subject_XX/model.pt`, `metrics.json` (with the confusion matrix), `history.csv`.

Checkpoints (`model.pt`) are git-ignored; the CSV and JSON results are not.

## Limits

- FGSM and PGD are baseline attacks. Evaluating a *defence* later in
  the thesis needs adaptive attacks (BPDA/EOT) and ideally AutoAttack.
- The `loso` protocol tests on both sessions of the held-out subject. Papers
  differ here, so check the protocol before comparing numbers.
- Accuracy depends on the preprocessing window, band and number of epochs;
  results from the EEGNeX paper are not guaranteed to reproduce under these
  defaults.
````

### File: `eegnex.py`

````python
"""EEGNeX in PyTorch, built for benchmarking and adversarial evaluation.

Reference
---------
Chen, X., Teng, X., Chen, H., Pan, Y., & Geyer, P. (2024). Toward reliable
signals decoding for electroencephalogram: A benchmark study to EEGNeX.
Biomedical Signal Processing and Control, 87, 105475.
arXiv: 2207.12369. Authors' Keras code: https://github.com/chenxiachan/EEGNeX
(function ``EEGNeX_8_32`` in BenchmarkModels.py).

Two variants are provided:

``variant="original"`` (default)
    Layer-for-layer port of the authors' Keras ``EEGNeX_8_32``: ELU after
    block 1, AvgPool (1, 4) with TF "same" padding after blocks 3 and 5,
    Dense classifier with bias, Keras BatchNorm eps (1e-3) and
    Glorot-uniform initialisation. One deliberate departure: BatchNorm
    momentum defaults to PyTorch's 0.1, not Keras's 0.99 (0.01 in PyTorch
    terms); see ``bn_momentum``.

``variant="braindecode"``
    Matches ``braindecode.models.EEGNeX`` (v1.1+): no ELU after block 1,
    AvgPool (1, 8) with padding (0, 1) after block 5, PyTorch default
    BatchNorm and initialisation. Use it to compare with braindecode-based
    papers.

Properties that matter for attacks
----------------------------------
* ``forward`` returns logits (no softmax), so CE, C&W margin and
  AutoAttack-style losses can all be used directly.
* ``forward`` is a pure function of the input in ``eval()`` mode: it never
  mutates weights. Max-norm constraints are enforced by calling
  :meth:`EEGNeX.apply_max_norm` after each optimiser step, not inside
  ``forward`` (braindecode renorms the weights on every forward call).
* Input standardisation is the first layer (:class:`ChannelStandardizer`),
  with statistics stored as buffers in the ``state_dict``. The model
  therefore takes band-pass-filtered EEG in microvolts, and an attack budget
  ``eps`` is expressed in microvolts of the signal that reaches the decoder.
"""

from __future__ import annotations

import math
import warnings
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

VARIANTS = ("original", "braindecode")

# Kernel length 64 with padding="same" makes PyTorch pad asymmetrically (31 left,
# 32 right, as TensorFlow does). It warns that this needs a padded copy; harmless.
warnings.filterwarnings("ignore", message="Using padding='same' with even kernel lengths")


class ChannelStandardizer(nn.Module):
    """Fixed per-channel z-scoring: ``(x - mean) / std``.

    ``mean`` and ``std`` have shape (n_chans,). They are buffers, so they are
    saved in checkpoints and never trained. They default to 0 and 1 (identity)
    until :meth:`fit` or :meth:`set` is called.
    """

    def __init__(self, n_chans: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(1, n_chans, 1))
        self.register_buffer("std", torch.ones(1, n_chans, 1))

    @torch.no_grad()
    def set(self, mean, std) -> None:
        mean = torch.as_tensor(mean, dtype=self.mean.dtype).reshape(1, -1, 1)
        std = torch.as_tensor(std, dtype=self.std.dtype).reshape(1, -1, 1)
        if mean.shape != self.mean.shape or std.shape != self.std.shape:
            raise ValueError(
                f"expected {self.mean.shape[1]} channels, got mean {tuple(mean.shape)}"
            )
        self.mean.copy_(mean.to(self.mean.device))
        self.std.copy_(std.clamp_min(self.eps).to(self.std.device))

    @torch.no_grad()
    def fit(self, x: torch.Tensor) -> None:
        """Estimate per-channel statistics from training data (n, C, T)."""
        x = torch.as_tensor(x, dtype=torch.float64)
        self.set(x.mean(dim=(0, 2)), x.std(dim=(0, 2)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class SameAvgPool2d(nn.Module):
    """Keras/TensorFlow ``AvgPool2D(pool_size=(1, k), padding="same")``.

    The output has ``ceil(T / k)`` steps. Padding is split as TF splits it
    (left = total // 2), and padded positions are excluded from the average,
    as in TF.
    """

    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[-1]
        n_out = math.ceil(t / self.k)
        pad = max((n_out - 1) * self.k + self.k - t, 0)
        if pad == 0:
            return F.avg_pool2d(x, (1, self.k), (1, self.k))
        left, right = pad // 2, pad - pad // 2
        summed = F.avg_pool2d(F.pad(x, (left, right)), (1, self.k), (1, self.k))
        ones = torch.ones(1, 1, 1, t, dtype=x.dtype, device=x.device)
        counts = F.avg_pool2d(F.pad(ones, (left, right)), (1, self.k), (1, self.k))
        return summed / counts


class EEGNeX(nn.Module):
    """EEGNeX-8,32 for (batch, n_chans, n_times) EEG input; returns logits.

    Parameters
    ----------
    n_chans, n_times, n_outputs
        Input channels, input samples and number of classes.
    variant
        ``"original"`` (authors' Keras code) or ``"braindecode"``.
    filter_1, filter_2, depth_multiplier
        8, 32 and 2 in EEGNeX-8,32. Block 3 has filter_2 * depth_multiplier maps.
    kernel_block_1_2, kernel_block_4, kernel_block_5
        Temporal kernel lengths (64, 16, 16).
    dilation_block_4, dilation_block_5
        Temporal dilations (2, 4).
    pool_block_3, pool_block_5
        Temporal average-pool sizes. ``None`` takes the variant default
        (4/4 for original, 4/8 for braindecode).
    drop_prob
        Dropout after blocks 3 and 5 (0.5).
    max_norm_conv, max_norm_linear
        Max-norm on the depthwise spatial filters (1.0) and the classifier (0.25).
    standardize
        Prepend a :class:`ChannelStandardizer`. Keep it ``True`` so attacks
        operate on microvolt-scale input.
    bn_momentum
        BatchNorm running-statistics momentum (PyTorch convention). The Keras
        default corresponds to 0.01. On BCI IV 2a (about 8 batches per epoch
        within-subject) 0.01 leaves the running statistics far behind the
        weights: on subject 1, eval-mode accuracy stayed at chance (25%) for
        ~45 epochs while batch-statistics accuracy was ~60%. Because attacks
        run in eval mode, the default is 0.1.
    """

    def __init__(
        self,
        n_chans: int,
        n_times: int,
        n_outputs: int,
        variant: str = "original",
        filter_1: int = 8,
        filter_2: int = 32,
        depth_multiplier: int = 2,
        kernel_block_1_2: int = 64,
        kernel_block_4: int = 16,
        dilation_block_4: int = 2,
        kernel_block_5: int = 16,
        dilation_block_5: int = 4,
        pool_block_3: Optional[int] = None,
        pool_block_5: Optional[int] = None,
        drop_prob: float = 0.5,
        max_norm_conv: float = 1.0,
        max_norm_linear: float = 0.25,
        standardize: bool = True,
        bn_momentum: float = 0.1,
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.config = {k: v for k, v in locals().items() if k not in ("self", "__class__")}

        original = variant == "original"
        pool_block_3 = 4 if pool_block_3 is None else pool_block_3
        pool_block_5 = (4 if original else 8) if pool_block_5 is None else pool_block_5
        self.config.update(pool_block_3=pool_block_3, pool_block_5=pool_block_5)
        self.n_chans, self.n_times, self.n_outputs = n_chans, n_times, n_outputs
        self.variant = variant
        self.max_norm_conv, self.max_norm_linear = max_norm_conv, max_norm_linear
        filter_3 = filter_2 * depth_multiplier

        def bn(c: int) -> nn.BatchNorm2d:
            # Keras BatchNormalization epsilon is 1e-3 (PyTorch default 1e-5).
            return nn.BatchNorm2d(c, momentum=bn_momentum, eps=1e-3 if original else 1e-5)

        def pool(k: int) -> nn.Module:
            return SameAvgPool2d(k) if original else nn.AvgPool2d((1, k), padding=(0, 1))

        self.standardizer = ChannelStandardizer(n_chans) if standardize else nn.Identity()

        # Block 1: temporal conv
        self.block_1 = nn.Sequential(
            nn.Conv2d(1, filter_1, (1, kernel_block_1_2), padding="same", bias=False),
            bn(filter_1),
            nn.ELU() if original else nn.Identity(),
        )
        # Block 2: temporal conv
        self.block_2 = nn.Sequential(
            nn.Conv2d(filter_1, filter_2, (1, kernel_block_1_2), padding="same", bias=False),
            bn(filter_2),
        )
        # Block 3: depthwise spatial conv (max-norm constrained)
        self.block_3 = nn.Sequential(
            nn.Conv2d(filter_2, filter_3, (n_chans, 1), groups=filter_2, bias=False),
            bn(filter_3),
            nn.ELU(),
            pool(pool_block_3),
            nn.Dropout(drop_prob),
        )
        # Block 4: dilated temporal conv
        self.block_4 = nn.Sequential(
            nn.Conv2d(
                filter_3, filter_2, (1, kernel_block_4),
                dilation=(1, dilation_block_4), padding="same", bias=False,
            ),
            bn(filter_2),
        )
        # Block 5: dilated temporal conv
        self.block_5 = nn.Sequential(
            nn.Conv2d(
                filter_2, filter_1, (1, kernel_block_5),
                dilation=(1, dilation_block_5), padding="same", bias=False,
            ),
            bn(filter_1),
            nn.ELU(),
            pool(pool_block_5),
            nn.Dropout(drop_prob),
            nn.Flatten(),
        )

        with torch.no_grad():
            n_features = self._features(torch.zeros(1, n_chans, n_times)).shape[1]
        self.n_features = n_features
        # Keras Dense has a bias; braindecode's LinearWithConstraint subclasses
        # nn.Linear, whose bias defaults to True.
        self.classifier = nn.Linear(n_features, n_outputs, bias=True)

        if original:
            self._keras_init()
        self.apply_max_norm()

    # ------------------------------------------------------------------ #
    def _keras_init(self) -> None:
        """Glorot-uniform kernels and zero biases (Keras defaults)."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.standardizer(x).unsqueeze(1)  # (B, 1, C, T)
        x = self.block_1(x)
        x = self.block_2(x)
        x = self.block_3(x)
        x = self.block_4(x)
        return self.block_5(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: (batch, n_chans, n_times) float tensor. Returns logits."""
        if x.dim() != 3 or x.shape[1] != self.n_chans or x.shape[2] != self.n_times:
            raise ValueError(
                f"expected input (batch, {self.n_chans}, {self.n_times}), got {tuple(x.shape)}"
            )
        return self.classifier(self._features(x))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Penultimate features (before the classifier), e.g. for feature-space attacks."""
        return self._features(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(x), dim=1)

    @torch.no_grad()
    def apply_max_norm(self) -> None:
        """Enforce the max-norm constraints; call after every optimiser step.

        Equivalent to Keras ``max_norm(axis=0)`` on the DepthwiseConv2D and
        Dense kernels: the L2 norm of each output filter / output unit is
        capped.
        """
        w = self.block_3[0].weight  # depthwise spatial conv
        w.copy_(torch.renorm(w, p=2, dim=0, maxnorm=self.max_norm_conv))
        w = self.classifier.weight
        w.copy_(torch.renorm(w, p=2, dim=0, maxnorm=self.max_norm_linear))

    def set_standardization(self, mean, std) -> None:
        if not isinstance(self.standardizer, ChannelStandardizer):
            raise RuntimeError("model was built with standardize=False")
        self.standardizer.set(mean, std)

    def n_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)


def build_model(config: dict) -> EEGNeX:
    """Rebuild a model from ``EEGNeX.config`` (as saved in a checkpoint)."""
    return EEGNeX(**config)
````

### File: `bci2a.py`

````python
"""BCI Competition IV dataset 2a loader (scipy only, no MNE/MOABB needed).

Dataset: 9 subjects, 22 EEG + 3 EOG channels, 250 Hz, 4-class motor imagery
(left hand, right hand, feet, tongue). Two sessions per subject recorded on
different days: "T" (training) and "E" (evaluation), 6 runs x 48 trials = 288
trials each. Reference: Brunner, Leeb, Mueller-Putz, Schloegl, Pfurtscheller,
"BCI Competition 2008 - Graz data set A", 2008.

Files used: the BNCI Horizon 2020 release (``A0sT.mat`` / ``A0sE.mat``, the
same files MOABB's ``BNCI2014_001`` downloads). These include the true labels
of the evaluation session. The signal field ``X`` is in microvolts.

Trial timing (from the dataset description): fixation cross at t = 0 s, cue at
t = 2 s, motor imagery until t = 6 s. ``tmin``/``tmax`` here are relative to
the cue, so the default window [0, 4] s is 2-6 s after trial onset, the
interval MOABB uses.

Preprocessing (in this order, on each continuous run): select the 22 EEG
channels, zero-phase Butterworth band-pass, optional polyphase resampling, then
epoching. Output stays in microvolts; standardisation is done inside the model
(see ``eegnex.ChannelStandardizer``) so attack budgets keep physical units.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import urllib.request
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, resample_poly, sosfiltfilt

SUBJECTS = tuple(range(1, 10))
SESSIONS = ("T", "E")
SFREQ = 250.0
EEG_CHANNELS = (
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2",
    "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
)
CLASSES = ("left_hand", "right_hand", "feet", "tongue")
CUE_OFFSET_S = 2.0

# Tried in order. bnci-horizon-2020.eu is often unreachable; lampx.tugraz.at
# hosts the same files (plain HTTP only).
MIRRORS = (
    "http://lampx.tugraz.at/~bci/database/001-2014/",
    "http://bnci-horizon-2020.eu/database/data-sets/001-2014/",
)

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data" / "bci_iv_2a"


@dataclass(frozen=True)
class PreprocessConfig:
    l_freq: Optional[float] = 4.0     # Hz; None disables the high-pass edge
    h_freq: Optional[float] = 40.0    # Hz; None disables the low-pass edge
    filter_order: int = 4             # Butterworth order (doubled by filtfilt)
    resample: Optional[float] = None  # Hz; None keeps 250 Hz
    tmin: float = 0.0                 # s, relative to cue onset
    tmax: float = 4.0                 # s, relative to cue onset (exclusive)

    @property
    def sfreq(self) -> float:
        return self.resample or SFREQ

    @property
    def n_times(self) -> int:
        return int(round((self.tmax - self.tmin) * self.sfreq))

    def key(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha1(blob).hexdigest()[:10]


@dataclass
class Epochs:
    X: np.ndarray          # (n_trials, 22, n_times) float32, microvolts
    y: np.ndarray          # (n_trials,) int64 in 0..3, order = CLASSES
    artifact: np.ndarray   # (n_trials,) bool, expert artifact marking
    run: np.ndarray        # (n_trials,) int, run index within the session
    subject: int
    session: str
    sfreq: float

    def __len__(self) -> int:
        return len(self.y)


# ---------------------------------------------------------------------- #
# Download
# ---------------------------------------------------------------------- #
def raw_path(subject: int, session: str, data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    _check(subject, session)
    return Path(data_dir) / f"A{subject:02d}{session}.mat"


def download(subject: int, session: str, data_dir: Path = DEFAULT_DATA_DIR,
             timeout: float = 120.0, retries: int = 4) -> Path:
    """Download one session file if it is not already present.

    Each mirror is tried ``retries`` times with increasing waits, because the
    TU Graz server sometimes resets long transfers.
    """
    path = raw_path(subject, session, data_dir)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for base in MIRRORS:
        url = base + path.name
        tmp = path.with_suffix(".mat.part")
        for attempt in range(1, retries + 1):
            try:
                print(f"Downloading {url} (attempt {attempt}/{retries})", flush=True)
                with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f, length=1 << 20)
                loadmat(tmp, variable_names=["data"])  # fails on a truncated/HTML file
                tmp.replace(path)
                _log_sha256(path)
                return path
            except Exception as exc:
                errors.append(f"{url} (attempt {attempt}): {exc}")
                tmp.unlink(missing_ok=True)
                if attempt < retries:
                    time.sleep(10 * attempt)
    raise RuntimeError(
        f"Could not download {path.name}. Place the file in {path.parent} manually.\n"
        + "\n".join(errors)
    )


def _log_sha256(path: Path) -> None:
    """Record the file hash so later runs can confirm they used the same data."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with open(path.parent / "SHA256SUMS.txt", "a", encoding="utf-8") as f:
        f.write(f"{digest}  {path.name}\n")


# ---------------------------------------------------------------------- #
# Loading and preprocessing
# ---------------------------------------------------------------------- #
def load_session(subject: int, session: str, cfg: PreprocessConfig = PreprocessConfig(),
                 data_dir: Path = DEFAULT_DATA_DIR, use_cache: bool = True) -> Epochs:
    """Return the preprocessed epochs of one session (all 288 trials)."""
    _check(subject, session)
    data_dir = Path(data_dir)
    cache = data_dir / "cache" / f"A{subject:02d}{session}_{cfg.key()}.npz"
    if use_cache and cache.exists():
        z = np.load(cache)
        return Epochs(z["X"], z["y"], z["artifact"], z["run"], subject, session, cfg.sfreq)

    mat = loadmat(download(subject, session, data_dir), struct_as_record=False,
                  squeeze_me=True)
    runs = np.atleast_1d(mat["data"])

    Xs, ys, arts, run_ids = [], [], [], []
    for i, run in enumerate(runs):
        onsets = np.atleast_1d(run.trial).astype(np.int64) - 1  # MATLAB 1-based
        if onsets.size == 0:  # EOG calibration runs have no trials
            continue
        if float(run.fs) != SFREQ:
            raise ValueError(f"unexpected fs={run.fs} in subject {subject}{session} run {i}")
        eeg = np.asarray(run.X, dtype=np.float64)[:, : len(EEG_CHANNELS)]
        if not np.isfinite(eeg).all():
            raise ValueError(f"non-finite samples in subject {subject}{session} run {i}")

        eeg, fs = _filter_resample(eeg, cfg)
        starts = np.round((onsets / SFREQ + CUE_OFFSET_S + cfg.tmin) * fs).astype(np.int64)
        n = cfg.n_times
        if starts.min() < 0 or starts.max() + n > eeg.shape[0]:
            raise ValueError(f"epoch window out of bounds in subject {subject}{session} run {i}")
        Xs.append(np.stack([eeg[s : s + n].T for s in starts]))
        ys.append(np.atleast_1d(run.y).astype(np.int64) - 1)
        arts.append(np.atleast_1d(run.artifacts).astype(bool))
        run_ids.append(np.full(onsets.size, i))

    ep = Epochs(
        X=np.concatenate(Xs).astype(np.float32),
        y=np.concatenate(ys),
        artifact=np.concatenate(arts),
        run=np.concatenate(run_ids),
        subject=subject, session=session, sfreq=cfg.sfreq,
    )
    if set(np.unique(ep.y)) != set(range(len(CLASSES))):
        raise ValueError(f"unexpected labels {np.unique(ep.y)} in subject {subject}{session}")
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X=ep.X, y=ep.y, artifact=ep.artifact, run=ep.run)
    return ep


def load_subject(subject: int, cfg: PreprocessConfig = PreprocessConfig(),
                 data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Epochs]:
    return {s: load_session(subject, s, cfg, data_dir) for s in SESSIONS}


def concat(epochs: list[Epochs]) -> tuple[np.ndarray, np.ndarray]:
    return (np.concatenate([e.X for e in epochs]), np.concatenate([e.y for e in epochs]))


def _filter_resample(eeg: np.ndarray, cfg: PreprocessConfig) -> tuple[np.ndarray, float]:
    """Zero-phase band-pass on the continuous run, then optional resampling."""
    nyq = SFREQ / 2
    if cfg.l_freq and cfg.h_freq:
        sos = butter(cfg.filter_order, [cfg.l_freq / nyq, cfg.h_freq / nyq], "bandpass", output="sos")
    elif cfg.l_freq:
        sos = butter(cfg.filter_order, cfg.l_freq / nyq, "highpass", output="sos")
    elif cfg.h_freq:
        sos = butter(cfg.filter_order, cfg.h_freq / nyq, "lowpass", output="sos")
    else:
        sos = None
    if sos is not None:
        eeg = sosfiltfilt(sos, eeg, axis=0)
    fs = SFREQ
    if cfg.resample and cfg.resample != SFREQ:
        if cfg.h_freq is None or cfg.h_freq >= cfg.resample / 2:
            raise ValueError("set h_freq below the new Nyquist frequency when resampling")
        ratio = Fraction(cfg.resample / SFREQ).limit_denominator(1000)
        eeg = resample_poly(eeg, ratio.numerator, ratio.denominator, axis=0)
        fs = cfg.resample
    return eeg, fs


def _check(subject: int, session: str) -> None:
    if subject not in SUBJECTS:
        raise ValueError(f"subject must be in 1..9, got {subject}")
    if session not in SESSIONS:
        raise ValueError(f"session must be 'T' or 'E', got {session!r}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Download and check BCI IV 2a.")
    p.add_argument("--subjects", type=int, nargs="+", default=list(SUBJECTS))
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    a = p.parse_args()
    for s in a.subjects:
        for sess in SESSIONS:
            ep = load_session(s, sess, data_dir=a.data_dir)
            print(f"A{s:02d}{sess}: X{ep.X.shape} classes={np.bincount(ep.y).tolist()} "
                  f"artifact trials={int(ep.artifact.sum())} "
                  f"RMS={np.sqrt((ep.X ** 2).mean()):.2f} uV")
````

### File: `train.py`

````python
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
````

### File: `smoke_test.py`

````python
"""Quick self-checks of the EEGNeX model on synthetic data (no dataset needed).

    python smoke_test.py
"""

import torch

from eegnex import EEGNeX, build_model

torch.manual_seed(0)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print(f"  ok  {msg}")


def main() -> None:
    for variant in ("original", "braindecode"):
        for n_times, fs in ((1000, 250), (512, 128)):
            print(f"[{variant}, 22 x {n_times} @ {fs} Hz]")
            m = EEGNeX(22, n_times, 4, variant=variant)
            x = 10 * torch.randn(8, 22, n_times)  # ~10 uV
            m.standardizer.fit(x)
            check(m(x).shape == (8, 4), f"logits shape (8, 4); {m.n_parameters():,} params, "
                                        f"{m.n_features} features")

            # Pure, deterministic forward in eval mode (no weight mutation).
            m.eval()
            before = {k: v.clone() for k, v in m.state_dict().items()}
            out1, out2 = m(x), m(x)
            check(torch.equal(out1, out2), "eval forward is deterministic")
            check(all(torch.equal(before[k], v) for k, v in m.state_dict().items()),
                  "eval forward leaves state_dict unchanged")

            # Gradient flows to the input through the standardizer.
            xr = x.clone().requires_grad_(True)
            m(xr).sum().backward()
            check(xr.grad is not None and xr.grad.abs().sum() > 0, "non-zero input gradient")

            # Max-norm constraints hold after an update.
            with torch.no_grad():
                for p in m.parameters():
                    p.mul_(5)
            m.apply_max_norm()
            sp = m.block_3[0].weight.flatten(1).norm(dim=1).max().item()
            fc = m.classifier.weight.norm(dim=1).max().item()
            check(sp <= 1.0 + 1e-5 and fc <= 0.25 + 1e-5,
                  f"max-norm holds (spatial {sp:.3f} <= 1, classifier {fc:.3f} <= 0.25)")

            # Checkpoint round trip keeps the standardizer statistics.
            m2 = build_model(m.config)
            m2.load_state_dict(m.state_dict())
            m2.eval()
            check(torch.allclose(m(x), m2(x)), "rebuild from config + state_dict reproduces logits")

    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
````

### File: `solution/attacks.py`

````python
"""Adversarial attacks for EEGNeX (robustness evaluation).

STATUS: interface stub. The implementation is the experimental functionality of
Practical Assignment 1 and is generated in the A/B context experiment. The
specification, formulas and acceptance criteria are in assignment/task_spec.md.
The selected solution replaces this file.
"""

from __future__ import annotations


def fgsm(model, x, y, eps):
    raise NotImplementedError("fgsm: not implemented yet (experimental functionality)")


def pgd(model, x, y, eps, alpha=None, steps=10, norm="linf", random_start=True, seed=0):
    raise NotImplementedError("pgd: not implemented yet (experimental functionality)")


def universal_perturbation(model, loader, eps, epochs=5, seed=0):
    raise NotImplementedError("universal_perturbation: not implemented yet (experimental functionality)")


def transfer_attack(surrogate, victim, x, y, eps, steps=10, seed=0):
    raise NotImplementedError("transfer_attack: not implemented yet (experimental functionality)")


def channel_mask(delta, channels):
    raise NotImplementedError("channel_mask: not implemented yet (experimental functionality)")


def band_limit(delta, sfreq, f_lo, f_hi):
    raise NotImplementedError("band_limit: not implemented yet (experimental functionality)")
````

### File: `solution/evaluate.py`

````python
"""Robustness evaluation: clean accuracy, robust accuracy and attack success rate per eps.

STATUS: interface stub (experimental functionality of Practical Assignment 1).
See assignment/task_spec.md for the specification.
"""

from __future__ import annotations


def evaluate(model, x, y, eps_list, out_csv="results.csv", steps=10, seed=0):
    raise NotImplementedError("evaluate: not implemented yet (experimental functionality)")
````

### File: `pytest.ini`

````ini
[pytest]
# Development tests are named dev_test_*.py and evaluation tests eval_test_*.py.
python_files = test_*.py dev_test_*.py eval_test_*.py
testpaths = assignment/dev_tests
filterwarnings =
    ignore:Using padding='same' with even kernel lengths
````

### File: `assignment/conftest.py`

````python
"""pytest setup for the development and evaluation tests of the attack solutions.

The tests import ``from solution.attacks import ...`` and ``from fixtures import ...``.
``--solution=DIR`` chooses which ``solution/`` package is tested; DIR is the
folder that *contains* ``solution/``. The default is the project root, i.e. the
prototype stubs. Write it as one word with ``=``: pytest otherwise reads DIR as
a test path in its first pass and picks the wrong root folder.

    pytest assignment/dev_tests --solution=assignment/solutions/A
    pytest assignment/eval_tests --solution=assignment/solutions/B

The report header shows the file actually imported.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIXTURES = HERE / "dev_tests"  # fixtures.py, shared by dev and eval tests


def pytest_addoption(parser):
    parser.addoption("--solution", default=None,
                     help="folder containing the solution/ package under test (default: project root)")


def pytest_configure(config):
    sol = config.getoption("--solution")
    sol_dir = Path(sol).resolve() if sol else ROOT
    if not (sol_dir / "solution" / "attacks.py").exists():
        raise SystemExit(f"--solution: no solution/attacks.py under {sol_dir}")
    # Highest priority last: the solution folder must shadow the project's stubs.
    for p in (ROOT, FIXTURES, sol_dir):
        if str(p) in sys.path:
            sys.path.remove(str(p))
        sys.path.insert(0, str(p))
    config._solution_dir = sol_dir


def pytest_report_header(config):
    try:
        import solution.attacks as mod
        where = mod.__file__
    except Exception as exc:  # report import problems as test failures, not here
        where = f"import failed: {exc!r}"
    return f"solution under test: {where}"
````

### File: `assignment/dev_tests/fixtures.py`

````python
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


def fixed_batch(n: int):
    z, y = _session_e()
    if not 1 <= n <= len(y):
        raise ValueError(f"n must be in 1..{len(y)}")
    return torch.tensor(z[:n]), torch.tensor(y[:n], dtype=torch.long)


@torch.no_grad()
def acc(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    was_training = model.training
    model.eval()
    try:
        return (model(x).argmax(1) == y).float().mean().item()
    finally:
        model.train(was_training)
````

### File: `assignment/dev_tests/dev_test_boundary.py`

````python
import torch
from solution.attacks import pgd
from fixtures import make_model, fixed_batch

def test_t3_eps_zero():
    m = make_model(); x, y = fixed_batch(4)
    xa = pgd(m, x, y, eps=0.0, steps=5)
    assert torch.equal(xa, x) and torch.isfinite(xa).all()

def test_t4_batch_independence():
    m = make_model(); x, y = fixed_batch(64)
    full = pgd(m, x, y, eps=0.05, steps=5, random_start=False)
    one = pgd(m, x[:1], y[:1], eps=0.05, steps=5, random_start=False)
    assert torch.allclose(full[:1], one, atol=1e-5)
````

### File: `assignment/dev_tests/dev_test_invalid.py`

````python
import pytest
from solution.attacks import pgd
from fixtures import make_model, fixed_batch

def test_t5_bad_params():
    m = make_model(train=False); x, y = fixed_batch(2)
    with pytest.raises(ValueError): pgd(m, x, y, eps=-0.1)
    with pytest.raises(ValueError): pgd(m, x, y, eps=0.05, norm="l1")

def test_t6_nan_input():
    m = make_model(train=False); x, y = fixed_batch(2)
    x[0, 0, 0] = float("nan")
    with pytest.raises(ValueError): pgd(m, x, y, eps=0.05)
````

### File: `assignment/dev_tests/dev_test_typical.py`

````python
import torch
from solution.attacks import pgd, channel_mask
from fixtures import make_model, fixed_batch, acc

def test_t1_pgd_linf_budget_and_drop():
    m = make_model(); x, y = fixed_batch(8)
    xa = pgd(m, x, y, eps=0.05, steps=10, norm="linf", seed=0)
    assert (xa - x).abs().max() <= 0.05 + 1e-6
    assert acc(m, x, y) - acc(m, xa, y) >= 0.30

def test_t2_channel_mask():
    d = torch.randn(22, 1000)
    out = channel_mask(d, [0, 1, 2])
    assert torch.count_nonzero(out[3:]) == 0
    assert torch.equal(out[:3], d[:3])
````
