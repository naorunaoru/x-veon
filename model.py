# SPDX-License-Identifier: MIT
# Copyright (c) 2024-present X-Veon contributors
"""
Unified CFA-decoupled demosaicing network (architecture v8).

- Input: 7 channels [S_R, S_G, S_B, W_R, W_G, W_B, clip], produced by 2x2 sub-pixel forward
  splatting of any sparse CFA mosaic (Bayer, X-Trans, arbitrary phase, or lateral-CA shifted).
- Stage 1 (`g_net`): parameter-free 8-direction pure-Green homogeneity anchor (`dir8`) plus
  coherence-gated cross-channel R/B -> G innovations (`coh_gated`), refined at 1/2, 1/4, 1/8,
  and 1x full resolution.
- Stage 2 (`rb_net`): Green-guided comb-free chroma anchor guided by Stage 1's neural Green,
  refined into aligned linear camera (R, B).
- Exposure equivariant down to `MEAN_FLOOR` (`1e-4`), with zero normalisation layers.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ARCHITECTURE_TAG = "v8"
DEFAULT_BASE_WIDTH = 18

# Tiles whose mean sample brightness is below this are processed on a fixed scale.
MEAN_FLOOR = 1e-4
ANCHOR_TAU_SCALE = 0.10
DIR_EPS_SCALE = 0.020


def v8_packed_channels(base_width: int) -> int:
    """v8 base channels at 1/2 resolution (joint mode):
    w12 -> 40 (XS), w16 -> 56, w18 -> 64 (S), w20 -> 72, w32 -> 112 (M), w64 -> 224 (L).
    """
    table = {12: 40, 16: 56, 18: 64, 20: 72, 32: 112, 64: 224}
    if base_width in table:
        return table[base_width]
    return ((base_width * 7 + 7) // 16) * 8


def v8_split_channels(base_width: int) -> tuple[int, int]:
    """(c_green, c_chroma) channels for two-stage Green->Chroma decomposition."""
    table = {12: (28, 30), 16: (38, 42), 18: (44, 48), 20: (50, 52), 32: (78, 82)}
    if base_width in table:
        return table[base_width]
    c = v8_packed_channels(base_width)
    cg = max(16, int(round(c * 0.69 / 2.0)) * 2)
    crb = max(16, int(round(c * 0.75 / 2.0)) * 2)
    return cg, crb


class _ResBlock(nn.Module):
    """Two 3x3 convolutions with residual identity skip on the second conv (fused Add+Relu in ORT WebGPU)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.c2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.c1(x), inplace=True)
        out: torch.Tensor = F.relu(h + self.c2(h), inplace=True)
        return out


def _make_tent_2d(weights_1d: list[float], channels: int) -> torch.Tensor:
    k1 = torch.tensor(weights_1d, dtype=torch.float32)
    k2 = k1.outer(k1)
    return k2.view(1, 1, len(weights_1d), len(weights_1d)).repeat(channels, 1, 1, 1)


def _make_dir8_green_kernels() -> torch.Tensor:
    """8 one-sided 5x5 kernels [m_0..3, p_0..3] for H (0,1), V (1,0), \\ (1,1), / (-1,1)."""
    dirs = [(0, 1), (1, 0), (1, 1), (-1, 1)]
    k = torch.zeros((8, 1, 5, 5), dtype=torch.float32)
    for d, (dy, dx) in enumerate(dirs):
        k[d, 0, 2 - dy, 2 - dx] = 2.0
        k[d, 0, 2 - 2 * dy, 2 - 2 * dx] = 1.0
        k[4 + d, 0, 2 + dy, 2 + dx] = 2.0
        k[4 + d, 0, 2 + 2 * dy, 2 + 2 * dx] = 1.0
    return k


def _make_step8_diff_kernels() -> torch.Tensor:
    """8 3x3 finite-difference kernels [plus_0..3, minus_0..3]."""
    dirs = [(0, 1), (1, 0), (1, 1), (-1, 1)]
    k = torch.zeros((8, 1, 3, 3), dtype=torch.float32)
    for d, (dy, dx) in enumerate(dirs):
        k[d, 0, 1 + dy, 1 + dx] = 1.0
        k[d, 0, 1, 1] = -1.0
        k[4 + d, 0, 1, 1] = 1.0
        k[4 + d, 0, 1 - dy, 1 - dx] = -1.0
    return k


def _make_dir16_green_kernels() -> tuple[torch.Tensor, torch.Tensor]:
    """16 one-sided 9x9 Green half-ray kernels [m_0..7, p_0..7] and Euclidean distance-moment kernels
    across 8 directions: H (0,1), V (1,0), \\ (1,1), / (-1,1), and knight's-move axes (±1,2), (±2,1).
    """
    vecs = [(0, 1), (1, 2), (1, 1), (2, 1), (1, 0), (2, -1), (1, -1), (-1, 2)]
    k_w = torch.zeros((16, 1, 9, 9), dtype=torch.float32)
    k_t = torch.zeros((16, 1, 9, 9), dtype=torch.float32)
    wts = {1: 8.0, 2: 2.0, 3: 0.5}
    for d, (vy, vx) in enumerate(vecs):
        norm = math.hypot(vy, vx)
        max_s = 3 if max(abs(vy), abs(vx)) == 1 else 2
        for s in range(1, max_s + 1):
            w = wts[s]
            k_w[d, 0, 4 - s * vy, 4 - s * vx] = w
            k_t[d, 0, 4 - s * vy, 4 - s * vx] = w * s * norm
            k_w[8 + d, 0, 4 + s * vy, 4 + s * vx] = w
            k_t[8 + d, 0, 4 + s * vy, 4 + s * vx] = w * s * norm
    return k_w, k_t


class _SubUNet(nn.Module):
    """2x2-packed antialiased U-Net with 1x full-resolution 3x3 post-PixelShuffle refinement."""

    def __init__(self, stem_ch: int, c: int, out_ch: int, stages: int, c_1x: int) -> None:
        super().__init__()
        self.factor = 2
        self.enc = _ResBlock(stem_ch * (self.factor ** 2), c)
        self.downs = nn.ModuleList()
        self.down_blocks = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.up_blocks = nn.ModuleList()

        ch = c
        for _ in range(stages - 1):
            self.downs.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))
            self.down_blocks.append(_ResBlock(ch, ch * 2))
            ch *= 2
        for _ in range(stages - 1):
            dw = nn.Conv2d(ch // 2, ch // 2, 3, padding=1, groups=ch // 2, bias=False)
            dw.weight.data.copy_(_make_tent_2d([0.25, 0.5, 0.25], ch // 2))
            self.ups.append(nn.Sequential(nn.Conv2d(ch, ch * 2, 1), nn.PixelShuffle(2), dw))
            self.up_blocks.append(_ResBlock(ch, ch // 2))
            ch //= 2

        self.pre_head = nn.Conv2d(c, c_1x * (self.factor ** 2), 3, padding=1)
        self.refine_1x = _ResBlock(c_1x + stem_ch, c_1x)
        self.head = nn.Conv2d(c_1x, out_ch, 3, padding=1)
        nn.init.normal_(self.head.weight, mean=0.0, std=1e-3)
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)

    def forward(self, stem: torch.Tensor) -> torch.Tensor:
        x = self.enc(F.pixel_unshuffle(stem, self.factor))
        skips: list[torch.Tensor] = []
        for down, block in zip(self.downs, self.down_blocks):
            skips.append(x)
            x = block(down(x))
        for up, block in zip(self.ups, self.up_blocks):
            x = block(torch.cat([up(x), skips.pop()], dim=1))
        f_1x = F.pixel_shuffle(self.pre_head(x), self.factor)
        out: torch.Tensor = self.head(self.refine_1x(torch.cat([f_1x, stem], dim=1)))
        return out


class SparseRGBUNet(nn.Module):
    """Unified CFA-decoupled U-Net (architecture v8).

    Takes [S_R, S_G, S_B, W_R, W_G, W_B, clip] (7 channels) for any sparse or sub-pixel
    CA-splatted R/G/B sampling pattern (Bayer, X-Trans, arbitrary phase, or continuous splats).

    Supports three decomposition modes (`decomp_mode`):
      - 'coh_gated' (default): Stage 1 reconstructs G from the 8-direction pure-Green anchor plus
        cross-channel R/B -> G innovations gated by 4th-power local guided colour-ratio coherence;
        Stage 2 reconstructs (R, B) guided by Stage 1's refined neural Green.
      - 'green_first': Stage 1 reconstructs G strictly from Green samples; Stage 2 reconstructs (R, B).
      - 'joint': Single shared RGB U-Net over [anchor_n, innov_n, W_RGB, clip].
    """

    tent3_1ch: torch.Tensor
    tent3_4ch: torch.Tensor
    tent5_2ch: torch.Tensor
    tent5_8ch: torch.Tensor
    dir8_1ch: torch.Tensor
    step8_1ch: torch.Tensor
    dir16_w_1ch: torch.Tensor
    dir16_t_1ch: torch.Tensor

    def __init__(
        self,
        base_width: int = DEFAULT_BASE_WIDTH,
        stages: int = 3,
        gain_jitter_stops: float = 0.0,
        anchor_mode: str = "dir8",
        refine_head: bool = True,
        decomp_mode: str = "coh_gated",
    ) -> None:
        super().__init__()
        if stages < 2:
            raise ValueError("stages must be at least 2 (the 2x2 packing and at least one halving)")
        if decomp_mode not in ("joint", "green_first", "coh_gated"):
            raise ValueError(f"Unsupported decomp_mode: {decomp_mode}")
        self.base_width = base_width
        self.stages = stages
        self.gain_jitter_stops = gain_jitter_stops
        self.anchor_mode = anchor_mode
        self.refine_head = refine_head
        self.decomp_mode = decomp_mode
        self.factor = 2
        self.stem_channels = 10  # [anchor_n(3), innov_n(3), w_rgb(3), clip(1)]

        k16_w, k16_t = _make_dir16_green_kernels()
        self.register_buffer("tent3_1ch", _make_tent_2d([1.0, 2.0, 1.0], 1), persistent=False)
        self.register_buffer("tent3_4ch", _make_tent_2d([1.0, 2.0, 1.0], 4), persistent=False)
        self.register_buffer("tent5_2ch", _make_tent_2d([1.0, 2.0, 3.0, 2.0, 1.0], 2), persistent=False)
        self.register_buffer("tent5_8ch", _make_tent_2d([1.0, 2.0, 3.0, 2.0, 1.0], 8), persistent=False)
        self.register_buffer("dir8_1ch", _make_dir8_green_kernels(), persistent=False)
        self.register_buffer("step8_1ch", _make_step8_diff_kernels(), persistent=False)
        self.register_buffer("dir16_w_1ch", k16_w, persistent=False)
        self.register_buffer("dir16_t_1ch", k16_t, persistent=False)

        if decomp_mode == "joint":
            self.g_net: _SubUNet | None = None
            self.rb_net: _SubUNet | None = None
            c = v8_packed_channels(base_width)
            self.enc: nn.Module | None = _ResBlock(self.stem_channels * (self.factor ** 2), c)
            self.downs: nn.ModuleList | None = nn.ModuleList()
            self.down_blocks: nn.ModuleList | None = nn.ModuleList()
            self.ups: nn.ModuleList | None = nn.ModuleList()
            self.up_blocks: nn.ModuleList | None = nn.ModuleList()

            ch = c
            for _ in range(stages - 1):
                if refine_head:
                    self.downs.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))
                else:
                    self.downs.append(nn.Conv2d(ch, ch, 2, stride=2))
                self.down_blocks.append(_ResBlock(ch, ch * 2))
                ch *= 2
            for _ in range(stages - 1):
                if refine_head:
                    dw = nn.Conv2d(ch // 2, ch // 2, 3, padding=1, groups=ch // 2, bias=False)
                    dw.weight.data.copy_(_make_tent_2d([0.25, 0.5, 0.25], ch // 2))
                    self.ups.append(nn.Sequential(nn.Conv2d(ch, ch * 2, 1), nn.PixelShuffle(2), dw))
                else:
                    self.ups.append(nn.Sequential(nn.Conv2d(ch, ch * 2, 1), nn.PixelShuffle(2)))
                self.up_blocks.append(_ResBlock(ch, ch // 2))
                ch //= 2

            if refine_head:
                c_1x = max(16, ((base_width + 1) // 2) * 2)
                self.pre_head: nn.Module | None = nn.Conv2d(c, c_1x * (self.factor ** 2), 3, padding=1)
                self.refine_1x: nn.Module | None = _ResBlock(c_1x + self.stem_channels, c_1x)
                self.head: nn.Conv2d | None = nn.Conv2d(c_1x, 3, 3, padding=1)
            else:
                self.pre_head = None
                self.refine_1x = None
                self.head = nn.Conv2d(c, 3 * (self.factor ** 2), 1)
            nn.init.normal_(self.head.weight, mean=0.0, std=1e-3)
            if self.head.bias is not None:
                nn.init.zeros_(self.head.bias)
        else:
            self.enc = None
            self.downs = None
            self.down_blocks = None
            self.ups = None
            self.up_blocks = None
            self.pre_head = None
            self.refine_1x = None
            self.head = None
            cg, crb = v8_split_channels(base_width)
            g_stem_ch = 4 if decomp_mode == "green_first" else 8
            rb_stem_ch = 11  # [rb_anchor_n(2), g_pred_n(1), innov_rb_n(2), rb_w(2), w_g(1), w_coh(2), clip(1)]
            c_1x_g = max(10, (cg // 4) * 2)
            c_1x_rb = max(12, ((crb + 2) // 4) * 2)
            self.g_net = _SubUNet(g_stem_ch, cg, 1, stages, c_1x_g)
            self.rb_net = _SubUNet(rb_stem_ch, crb, 2, stages, c_1x_rb)

    def _compute_green_anchor(
        self,
        s_g: torch.Tensor,
        w_g: torch.Tensor,
        ref_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (g_anchor, g_tilde) strictly from Green samples (s_g, w_g, ref_scale)."""
        g_num_iso = F.conv2d(s_g, self.tent3_1ch, padding=1)
        g_den_iso = F.conv2d(w_g, self.tent3_1ch, padding=1).clamp(min=1e-6)
        g_iso = g_num_iso / g_den_iso
        local_scale = torch.maximum(g_iso.clamp(min=0.0), 0.10 * ref_scale)

        if self.anchor_mode == "dir8":
            s_rays = F.conv2d(s_g, self.dir16_w_1ch, padding=4)
            w_rays = F.conv2d(w_g, self.dir16_w_1ch, padding=4)
            t_rays = F.conv2d(w_g, self.dir16_t_1ch, padding=4)

            num_m, num_p = s_rays[:, 0:8], s_rays[:, 8:16]
            den_m, den_p = w_rays[:, 0:8], w_rays[:, 8:16]
            tm = t_rays[:, 0:8] / den_m.clamp(min=1e-6)
            tp = t_rays[:, 8:16] / den_p.clamp(min=1e-6)
            both_valid = ((den_m > 1e-3) & (den_p > 1e-3)).float()

            g_m = num_m / den_m.clamp(min=1e-6)
            g_p = num_p / den_p.clamp(min=1e-6)
            g_dir = (tp * g_m + tm * g_p) / (tm + tp).clamp(min=1e-6)

            g_meas = s_g / w_g.clamp(min=1e-6)
            valid_w = (w_g > 1e-3).float()
            has_g3 = F.max_pool2d(valid_w, kernel_size=3, stride=1, padding=1)
            big_env = 100.0 * local_scale
            g_max3 = F.max_pool2d(valid_w * g_meas - (1.0 - valid_w) * big_env, kernel_size=3, stride=1, padding=1)
            g_min3 = -F.max_pool2d(-(valid_w * g_meas + (1.0 - valid_w) * big_env), kernel_size=3, stride=1, padding=1)
            g_dir_clamped = has_g3 * torch.minimum(torch.maximum(g_dir, g_min3), g_max3) + (1.0 - has_g3) * g_dir

            ridge_err = (s_g - w_g * g_dir).abs()
            span_pen = 1.0 + 0.20 * (tm + tp - 2.0).clamp(min=0.0)
            raw_cost = ((g_p - g_m).abs() + 2.0 * ridge_err) * span_pen * both_valid
            cost_den = F.conv2d(both_valid, self.tent5_8ch, padding=2, groups=8).clamp(min=1e-6)
            grad_d = F.conv2d(raw_cost, self.tent5_8ch, padding=2, groups=8) / cost_den

            big_cost = 10.0 * local_scale
            grad_valid = grad_d + (1.0 - both_valid) * big_cost
            grad_min = grad_valid.amin(dim=1, keepdim=True)
            rel_u = (grad_valid - grad_min) / (0.020 * local_scale)
            u2 = rel_u * rel_u
            w_d = both_valid / (1.0 + u2 + u2 * u2)

            w_sum = w_d.sum(dim=1, keepdim=True)
            any_valid = (w_sum > 1e-6).float()
            g_tilde_dir = (w_d * g_dir_clamped).sum(dim=1, keepdim=True) / w_sum.clamp(min=1e-6)
            u_corner = grad_min / (0.10 * local_scale)
            w_line = (1.0 / (1.0 + u_corner * u_corner)) * any_valid
            g_tilde = w_line * g_tilde_dir + (1.0 - w_line) * g_iso
        elif self.anchor_mode == "dir4":
            s_rays = F.conv2d(s_g, self.dir8_1ch, padding=2)
            w_rays = F.conv2d(w_g, self.dir8_1ch, padding=2)
            num_m, num_p = s_rays[:, 0:4], s_rays[:, 4:8]
            den_m, den_p = w_rays[:, 0:4], w_rays[:, 4:8]
            both_valid = ((den_m > 1e-3) & (den_p > 1e-3)).float()

            g_m = num_m / den_m.clamp(min=1e-6)
            g_p = num_p / den_p.clamp(min=1e-6)
            g_dir = (num_m + num_p) / (den_m + den_p).clamp(min=1e-6)

            g_iso_anchored = s_g + (1.0 - w_g) * g_iso
            step_diffs = F.conv2d(g_iso_anchored, self.step8_1ch, padding=1).abs()
            step_var = step_diffs[:, 0:4] + step_diffs[:, 4:8]
            raw_cost = (g_p - g_m).abs() * both_valid + step_var
            grad_d = F.conv2d(raw_cost, self.tent3_4ch, padding=1, groups=4) * (1.0 / 16.0)

            u_d = grad_d / (DIR_EPS_SCALE * local_scale)
            u2 = u_d * u_d
            w_d = both_valid / (1.0 + u2 * u2)
            g_tilde = ((w_d * g_dir).sum(dim=1, keepdim=True) + 1e-3 * g_iso) / (w_d.sum(dim=1, keepdim=True) + 1e-3)
        else:
            g_tilde = g_iso

        g_anchor = s_g + (1.0 - w_g) * g_tilde
        return g_anchor, g_tilde

    def _compute_rb_anchor(
        self,
        rb_s: torch.Tensor,
        rb_w: torch.Tensor,
        g_ref: torch.Tensor,
        clip: torch.Tensor,
        s_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (rb_anchor, rb_tilde, rb_guided, rb_scale, err_g, w_coh) guided by `g_ref`."""
        tau = ANCHOR_TAU_SCALE * s_base
        g_pos = g_ref.clamp(min=0.0) + tau

        ratio_w = (rb_s + tau * rb_w) / g_pos
        r_num = F.conv2d(ratio_w, self.tent5_2ch, padding=2, groups=2)
        r_den = F.conv2d(rb_w, self.tent5_2ch, padding=2, groups=2).clamp(min=1e-6)
        rb_guided = g_pos * (r_num / r_den) - tau

        d_num = F.conv2d(rb_s, self.tent5_2ch, padding=2, groups=2)
        rb_direct = d_num / r_den
        err_g = F.conv2d((rb_s - rb_w * rb_guided).abs(), self.tent5_2ch, padding=2, groups=2) / r_den
        err_d = F.conv2d((rb_s - rb_w * rb_direct).abs(), self.tent5_2ch, padding=2, groups=2) / r_den
        rb_scale = torch.maximum(rb_direct.clamp(min=0.0), 0.05 * s_base)
        u_inc = (err_g - err_d).clamp(min=0.0) / (0.012 * rb_scale)
        w_coh = 1.0 / (1.0 + u_inc * u_inc)

        clip_smooth = (F.conv2d(clip, self.tent3_1ch, padding=1) * (1.0 / 16.0)).clamp(0.0, 1.0)
        w_use_guided = w_coh * (1.0 - clip_smooth)
        rb_tilde = rb_direct + (rb_guided - rb_direct) * w_use_guided
        rb_anchor = rb_s + (1.0 - rb_w) * rb_tilde
        return rb_anchor, rb_tilde, rb_guided, rb_scale, err_g, w_use_guided

    def _compute_anchor(
        self,
        s_rgb: torch.Tensor,
        w_rgb: torch.Tensor,
        clip: torch.Tensor,
        s_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (anchor_raw, tilde_raw) in raw [0..1] units with exact scale equivariance."""
        g_anchor, g_tilde = self._compute_green_anchor(s_rgb[:, 1:2], w_rgb[:, 1:2], s_base)
        rb_s = torch.cat([s_rgb[:, 0:1], s_rgb[:, 2:3]], dim=1)
        rb_w = torch.cat([w_rgb[:, 0:1], w_rgb[:, 2:3]], dim=1)
        rb_anchor, rb_tilde, _, _, _, _ = self._compute_rb_anchor(rb_s, rb_w, g_anchor, clip, s_base)
        anchor_raw = torch.cat([rb_anchor[:, 0:1], g_anchor, rb_anchor[:, 1:2]], dim=1)
        tilde_raw = torch.cat([rb_tilde[:, 0:1], g_tilde, rb_tilde[:, 1:2]], dim=1)
        return anchor_raw, tilde_raw

    def body(
        self,
        anchor_n: torch.Tensor,
        innov_n: torch.Tensor,
        w_rgb: torch.Tensor,
        clip: torch.Tensor,
    ) -> torch.Tensor:
        """Full-resolution learned residual refinement over the Green-guided anchor (joint mode)."""
        assert self.enc is not None and self.downs is not None and self.down_blocks is not None
        assert self.ups is not None and self.up_blocks is not None and self.head is not None
        stem = torch.cat([anchor_n, innov_n, w_rgb, clip], dim=1)
        x = self.enc(F.pixel_unshuffle(stem, self.factor))
        skips: list[torch.Tensor] = []
        for down, block in zip(self.downs, self.down_blocks):
            skips.append(x)
            x = block(down(x))
        for up, block in zip(self.ups, self.up_blocks):
            x = block(torch.cat([up(x), skips.pop()], dim=1))
        if self.refine_head:
            assert self.pre_head is not None and self.refine_1x is not None
            f_1x = F.pixel_shuffle(self.pre_head(x), self.factor)
            out_r: torch.Tensor = self.head(self.refine_1x(torch.cat([f_1x, stem], dim=1)))
            return out_r
        out_p: torch.Tensor = F.pixel_shuffle(self.head(x), self.factor)
        return out_p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Exposure, density normalisation, and Green-guided anchor stay in float32 outside autocast.
        x = x.float()
        s_rgb, w_rgb, clip = x[:, 0:3], x[:, 3:6], x[:, 6:7]
        inv_hw = 1.0 / float(x.shape[2] * x.shape[3])
        denom = w_rgb.mean(dim=(2, 3), keepdim=True).sum(dim=1, keepdim=True).clamp(min=inv_hw)
        s_base = (s_rgb.mean(dim=(2, 3), keepdim=True).sum(dim=1, keepdim=True) / denom).clamp(min=MEAN_FLOOR)

        gain_mult: torch.Tensor | None = None
        if self.training and self.gain_jitter_stops > 0:
            gain_mult = torch.pow(2.0, (torch.rand_like(s_base) * 2.0 - 1.0) * self.gain_jitter_stops)

        if self.decomp_mode == "joint":
            anchor_raw, tilde_raw = self._compute_anchor(s_rgb, w_rgb, clip, s_base)
            s = s_base * gain_mult if gain_mult is not None else s_base
            inv_s = 1.0 / s
            anchor_n = anchor_raw * inv_s
            innov_n = (s_rgb - w_rgb * tilde_raw) * inv_s
            delta = self.body(anchor_n, innov_n, w_rgb, clip).float()
            return (anchor_n + delta) * s

        assert self.g_net is not None and self.rb_net is not None
        s_g, w_g = s_rgb[:, 1:2], w_rgb[:, 1:2]
        rb_s = torch.cat([s_rgb[:, 0:1], s_rgb[:, 2:3]], dim=1)
        rb_w = torch.cat([w_rgb[:, 0:1], w_rgb[:, 2:3]], dim=1)

        # Stage 1: Green reconstruction using pure-Green scale s_g_base
        g_denom = w_g.mean(dim=(2, 3), keepdim=True).clamp(min=inv_hw)
        s_g_base = (s_g.mean(dim=(2, 3), keepdim=True) / g_denom).clamp(min=MEAN_FLOOR)
        g_anchor, g_tilde = self._compute_green_anchor(s_g, w_g, s_g_base)

        sg = s_g_base * gain_mult if gain_mult is not None else s_g_base
        inv_sg = 1.0 / sg
        g_anchor_n = g_anchor * inv_sg
        innov_g_n = (s_g - w_g * g_tilde) * inv_sg
        clip_g = F.max_pool2d(clip * (w_g > 1e-3).float(), kernel_size=3, stride=1, padding=1)

        if self.decomp_mode == "green_first":
            g_stem = torch.cat([g_anchor_n, innov_g_n, w_g, clip_g], dim=1)
        else:
            # Coherence-gated ('coh_gated'): gate cross-channel R/B -> G innovation by 4th-power guided ratio fit
            _, _, rb_guided0, rb_scale0, err_g0, _ = self._compute_rb_anchor(rb_s, rb_w, g_anchor, clip, s_base)
            rel_err_g = err_g0 / rb_scale0
            u_coh = rel_err_g / 0.035
            u_coh2 = u_coh * u_coh
            clip_smooth = (F.conv2d(clip, self.tent3_1ch, padding=1) * (1.0 / 16.0)).clamp(0.0, 1.0)
            g_coh = (1.0 / (1.0 + u_coh2 * u_coh2)) * (1.0 - clip_smooth)
            if self.training:
                keep_gate = (torch.rand((x.shape[0], 2, 1, 1), device=x.device, dtype=x.dtype) >= 0.15).float()
                g_coh = g_coh * keep_gate
            tau0 = ANCHOR_TAU_SCALE * s_base
            g_pos0 = g_anchor.clamp(min=0.0) + tau0
            rb_to_g_n = g_coh * ((rb_s - rb_w * rb_guided0) * (g_pos0 / (rb_scale0 + tau0))) * inv_sg
            rb_w_gated = g_coh * rb_w
            g_stem = torch.cat([g_anchor_n, innov_g_n, w_g, clip_g, rb_to_g_n, rb_w_gated], dim=1)

        delta_g = self.g_net(g_stem).float()
        g_pred = (g_anchor_n + delta_g) * sg

        # Stage 2: Chroma (R, B) reconstruction guided by Stage 1's refined neural Green `g_pred`
        rb_anchor, rb_tilde, _, _, _, w_use_guided = self._compute_rb_anchor(rb_s, rb_w, g_pred, clip, s_base)
        s = s_base * gain_mult if gain_mult is not None else s_base
        inv_s = 1.0 / s
        rb_anchor_n = rb_anchor * inv_s
        g_pred_n = g_pred * inv_s
        innov_rb_n = (rb_s - rb_w * rb_tilde) * inv_s
        rb_stem = torch.cat([rb_anchor_n, g_pred_n, innov_rb_n, rb_w, w_g, w_use_guided, clip], dim=1)
        delta_rb = self.rb_net(rb_stem).float()
        rb_pred = (rb_anchor_n + delta_rb) * s

        return torch.cat([rb_pred[:, 0:1], g_pred, rb_pred[:, 1:2]], dim=1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for bw, label in ((12, "XS"), (18, "S"), (32, "M")):
        m = SparseRGBUNet(base_width=bw, stages=3)
        y = m(torch.rand(1, 7, 288, 288))
        print(f"v8 unified {label} (w{bw}, stages=3): {count_parameters(m):,} parameters, output {tuple(y.shape)}")
