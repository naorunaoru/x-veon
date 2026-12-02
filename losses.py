# SPDX-License-Identifier: MIT
# Copyright (c) 2024-present X-Veon contributors
"""
Loss and metric for demosaicing training.

Both work on encoded values: each patch is divided by its own target mean and passed
through a power curve. The loss therefore does not change when a patch is made brighter
or darker (while its target mean stays at or above MEAN_FLOOR), and every patch weighs
the same.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

GAMMA = 1.0 / 2.2
TOE = 0.02          # gives the curve a finite slope at black
MEAN_FLOOR = 1e-4   # patches darker than this are scored on a fixed scale


def _gaussian_kernel_1d(size: int, sigma: float) -> torch.Tensor:
    """Create 1D Gaussian kernel."""
    x = torch.arange(size).float() - size // 2
    kernel = torch.exp(-x.pow(2) / (2 * sigma ** 2))
    return kernel / kernel.sum()


def _gaussian_kernel_2d(size: int, sigma: float, channels: int) -> torch.Tensor:
    """Create 2D Gaussian kernel for conv2d (used by the OLPF augmentation)."""
    kernel_1d = _gaussian_kernel_1d(size, sigma)
    kernel_2d = kernel_1d.outer(kernel_1d)
    kernel_2d = kernel_2d / kernel_2d.sum()
    return kernel_2d.view(1, 1, size, size).repeat(channels, 1, 1, 1)


def encode(values: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Power curve on values / scale, continued as a straight line below zero.

    Written without a branch: the power is only ever taken of a non-negative number.
    (A torch.where between two branches evaluates the power for negative inputs too
    and returns NaN gradients there.)
    """
    u = values.float() / scale
    p = u.clamp(min=0.0)
    encoded: torch.Tensor = torch.pow(p + TOE, GAMMA) - TOE ** GAMMA + GAMMA * TOE ** (GAMMA - 1.0) * (u - p)
    return encoded


def encode_pair(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode prediction and target with the target patch's own mean as the scale."""
    target = target.float()
    scale = target.mean(dim=(1, 2, 3), keepdim=True).clamp(min=MEAN_FLOOR)
    return encode(pred, scale), encode(target, scale)


class EncodedPSNR:
    """PSNR on encoded values, pooled over a whole pass.

    Squared error and element count are summed over every batch and the logarithm is
    taken once, so the score does not depend on how predictions are grouped in batches.
    """

    def __init__(self) -> None:
        self.sse: torch.Tensor | None = None
        self.count = 0

    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        enc_pred, enc_target = encode_pair(pred.detach(), target)
        sse = ((enc_pred - enc_target) ** 2).sum()
        self.sse = sse if self.sse is None else self.sse + sse
        self.count += enc_pred.numel()

    def value(self) -> float:
        if self.sse is None or self.count == 0:
            return float("nan")
        mse = (self.sse / self.count).clamp(min=1e-10)
        return float(-10.0 * torch.log10(mse))


class FFTMagnitudeLoss(nn.Module):
    """L1 between the magnitude spectra of encoded prediction and target, DC excluded.

    When `hann_window=True`, multiplies by an RMS-normalised 2D Hann window before `rfft2`
    to eliminate periodic patch-boundary wrap-around leakage on diagonal lines.
    """

    def __init__(self, hann_window: bool = False) -> None:
        super().__init__()
        self.hann_window = hann_window
        self._win_cache: dict[tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}

    def _get_window(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (h, w, device, dtype)
        win = self._win_cache.get(key)
        if win is None:
            wy = torch.hann_window(h, periodic=False, device=device, dtype=torch.float32)
            wx = torch.hann_window(w, periodic=False, device=device, dtype=torch.float32)
            w2d = wy.unsqueeze(1) * wx.unsqueeze(0)
            rms = torch.sqrt((w2d * w2d).mean().clamp(min=1e-12))
            win = (w2d / rms).view(1, 1, h, w).to(dtype=dtype)
            self._win_cache[key] = win
        return win

    def forward(self, enc_pred: torch.Tensor, enc_target: torch.Tensor) -> torch.Tensor:
        p32 = enc_pred.float()
        t32 = enc_target.float()
        if self.hann_window:
            win = self._get_window(p32.shape[-2], p32.shape[-1], p32.device, p32.dtype)
            p32 = p32 * win
            t32 = t32 * win

        def magnitude(x: torch.Tensor) -> torch.Tensor:
            f = torch.fft.rfft2(x, norm="ortho")
            return torch.sqrt(f.real ** 2 + f.imag ** 2 + 1e-12)

        diff = (magnitude(p32) - magnitude(t32)).abs()
        not_dc = torch.ones_like(diff[:1, :1])
        not_dc[..., 0, 0] = 0.0
        loss: torch.Tensor = (diff * not_dc).mean()
        return loss


class DirectionalGradientLoss(nn.Module):
    """Phase-preserving multi-directional finite-difference L1 loss on encoded RGB.

    Supervises signed spatial derivatives across 8 orientations:
    cardinal (0, 90 deg), diagonal (45, 135 deg), and X-Trans knight's-move axes (26.6, 63.4, 116.6, 153.4 deg),
    normalised by Euclidean step length so stairstep phase jogs along any diagonal pay a direct penalty.
    """

    DIRS: tuple[tuple[int, int, float], ...] = (
        (0, 1, 1.0),
        (1, 0, 1.0),
        (1, 1, 1.0 / (2.0 ** 0.5)),
        (-1, 1, 1.0 / (2.0 ** 0.5)),
        (1, 2, 1.0 / (5.0 ** 0.5)),
        (-1, 2, 1.0 / (5.0 ** 0.5)),
        (2, 1, 1.0 / (5.0 ** 0.5)),
        (-2, 1, 1.0 / (5.0 ** 0.5)),
    )

    def forward(self, enc_pred: torch.Tensor, enc_target: torch.Tensor) -> torch.Tensor:
        err = enc_pred.float() - enc_target.float()
        total = err.new_zeros(())
        _, _, h, w = err.shape
        for dy, dx, inv_len in self.DIRS:
            y0 = max(0, -dy)
            y1 = h - max(0, dy)
            x0 = max(0, -dx)
            x1 = w - max(0, dx)
            diff = (err[:, :, y0 + dy : y1 + dy, x0 + dx : x1 + dx] - err[:, :, y0:y1, x0:x1]).abs() * inv_len
            total = total + diff.mean()
        loss: torch.Tensor = total * (1.0 / len(self.DIRS))
        return loss


class ColorBiasLoss(nn.Module):
    """Penalize systematic color shift (DC bias) between prediction and target."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_mean = pred.mean(dim=(2, 3))    # (B, 3)
        target_mean = target.mean(dim=(2, 3))
        return F.l1_loss(pred_mean, target_mean)


class DemosaicLoss(nn.Module):
    """L1 (or Huber) between encoded prediction and encoded target, plus optional
    magnitude-spectrum and 8-direction phase-preserving gradient terms on the same encoded values.
    """

    def __init__(
        self,
        l1_weight: float = 1.0,
        color_bias_weight: float = 0.0,
        use_huber: bool = False,
        huber_delta: float = 1.0,
        recon_only: bool = False,
        known_pixel_weight: float = 0.1,
        fft_weight: float = 0.0,
        fft_hann: bool = False,
        grad_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.l1_weight = l1_weight
        self.color_bias_weight = color_bias_weight
        self.use_huber = use_huber
        self.huber_delta = huber_delta
        self.recon_only = recon_only
        self.known_pixel_weight = known_pixel_weight
        self.color_bias = ColorBiasLoss() if color_bias_weight > 0 else None
        self.fft_weight = fft_weight
        self.fft_hann = fft_hann
        self.fft = FFTMagnitudeLoss(hann_window=fft_hann) if fft_weight > 0 else None
        self.grad_weight = grad_weight
        self.grad = DirectionalGradientLoss() if grad_weight > 0 else None

    def _elementwise(self, enc_pred: torch.Tensor, enc_target: torch.Tensor) -> torch.Tensor:
        if self.use_huber:
            return F.huber_loss(enc_pred, enc_target, delta=self.huber_delta, reduction="none")
        return (enc_pred - enc_target).abs()

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor,
        channel_masks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        components: dict[str, torch.Tensor] = {}
        name = "huber" if self.use_huber else "l1"
        enc_pred, enc_target = encode_pair(pred, target)
        elem = self._elementwise(enc_pred, enc_target)

        if self.recon_only and channel_masks is not None:
            known = channel_masks.to(elem.dtype).expand_as(elem)
            unknown = 1.0 - known
            recon = (elem * unknown).sum() / unknown.sum().clamp(min=1)
            kept = (elem * known).sum() / known.sum().clamp(min=1)
            pixel_loss = recon + self.known_pixel_weight * kept
            components[f"{name}_recon"] = recon.detach()
            components[f"{name}_known"] = kept.detach()
        else:
            pixel_loss = elem.mean()
        components[name] = pixel_loss.detach()
        total = self.l1_weight * pixel_loss

        if self.fft is not None:
            fft = self.fft(enc_pred, enc_target)
            components["fft"] = fft.detach()
            total = total + self.fft_weight * fft
        if self.grad is not None:
            grad = self.grad(enc_pred, enc_target)
            components["grad8"] = grad.detach()
            total = total + self.grad_weight * grad
        if self.color_bias is not None:
            cb = self.color_bias(pred.float(), target.float())
            components["color_bias"] = cb.detach()
            total = total + self.color_bias_weight * cb

        components["total"] = total.detach()
        return total, components
