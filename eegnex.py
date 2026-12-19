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
