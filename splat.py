# SPDX-License-Identifier: MIT
# Copyright (c) 2024-present X-Veon contributors
"""
Lock-free 2x2 sub-pixel forward splatting and GPU optical-CA batch synthesizer for v8.

Sign convention (identical to shared/src/renderer/lens-table.ts & raw-ca-correct.ts):
- Output (scene / Green-aligned) pixel q = (x, y) corresponds to sensor coordinate:
      s_c(q) = q + delta_c(q)
  where delta_c = (dx_c, dy_c) = (m_c(rho) - 1) * (q - c_opt).
- Equivalently, a sensor photosite at integer pixel k = (ix, iy) measured scene coordinate:
      p_c(k) = k - delta_c(k)
  and splats its raw sample onto the enclosing 2x2 integer scene pixels around p_c(k) with
  bilinear partition-of-unity weights w(p_c(k); q) = max(0, 1 - |p_x - x|) * max(0, 1 - |p_y - y|).

Because same-colour R (and B) sites in both Bayer (2x2) and X-Trans (6x6) satisfy ||k1 - k2||_inf >= 2,
at most one R site and at most one B site ever contributes non-zero weight to any target pixel q, so
the lock-free 4x4 gather formulation equals exact forward scatter splatting without atomics.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from cfa import BAYER_PATTERN, XTRANS_PATTERN


def _base_grid(
    h: int, w: int, device: torch.device, dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Integer coordinate grids (xs, ys) of shape (1, 1, H, W)."""
    ys = torch.arange(h, device=device, dtype=dtype).view(1, 1, h, 1).expand(1, 1, h, w)
    xs = torch.arange(w, device=device, dtype=dtype).view(1, 1, 1, w).expand(1, 1, h, w)
    return xs, ys


def _same_phase_coord(k: torch.Tensor, size: int, period: int) -> torch.Tensor:
    """Map out-of-bounds integer coordinates to the nearest in-bounds index with identical CFA phase."""
    if size < period:
        return k.clamp(0, max(size - 1, 0))
    low = torch.remainder(k, period)
    last = size - 1
    high_shift = torch.remainder(period - torch.remainder(k - last, period), period)
    high = last - high_shift
    return torch.where(k < 0, low, torch.where(k >= size, high, k))


def splat_raw_cfa_gather(
    cfa: torch.Tensor,
    color_idx: torch.Tensor,
    delta_r: torch.Tensor | None = None,
    delta_b: torch.Tensor | None = None,
    clips: tuple[float, float, float] = (1.0, 1.0, 1.0),
    *,
    same_phase_border: bool = False,
    period: int | None = None,
) -> torch.Tensor:
    """Lock-free gather twin of forward 2x2 bilinear sub-pixel splatting (matches WGSL shader).

    Args:
        cfa:               (B, 1, H, W) normalised raw mosaic (1.0 = clip).
        color_idx:         (B, H, W) or (H, W) int64 colour index in {0=R, 1=G, 2=B}.
        delta_r:           (B, 2, H, W) [dx_r, dy_r] sensor shift for Red, or None for zero shift.
        delta_b:           (B, 2, H, W) [dx_b, dy_b] sensor shift for Blue, or None for zero shift.
        clips:             Per-channel clip thresholds (1.0 in training, 0.96 in app).
        same_phase_border: When True (requires `period`), out-of-bounds sensor sites repeat the
                           nearest in-bounds pixel with the same CFA phase, matching SHADER_EXTRACT.

    Returns:
        (B, 7, H, W) float32 tensor: [S_R, S_G, S_B, W_R, W_G, W_B, clip].
    """
    b, _, h, w = cfa.shape
    device = cfa.device
    cfa_f = cfa.float()
    if color_idx.dim() == 2:
        color_idx = color_idx.unsqueeze(0)
    color_idx = color_idx.expand(b, h, w)

    # Fast exact path when both CA shifts are absent
    if delta_r is None and delta_b is None:
        mr = (color_idx == 0).unsqueeze(1).float()
        mg = (color_idx == 1).unsqueeze(1).float()
        mb = (color_idx == 2).unsqueeze(1).float()
        sr = cfa_f * mr
        sg = cfa_f * mg
        sb = cfa_f * mb
        cl = mr * clips[0] + mg * clips[1] + mb * clips[2]
        ratio = ((cfa_f / cl).clamp(0.0, 1.0) * 2.0 - 1.0).clamp(0.0, 1.0)
        return torch.cat([sr, sg, sb, mr, mg, mb, ratio], dim=1)

    if same_phase_border and period is None:
        raise ValueError("period is required when same_phase_border=True")

    xs, ys = _base_grid(h, w, device)  # (1, 1, H, W)

    # Green (c = 1) is unshifted on its exact integer lattice
    mg = (color_idx == 1).unsqueeze(1).float()
    sg = cfa_f * mg
    clip_g = (((cfa_f / clips[1]).clamp(0.0, 1.0) * 2.0 - 1.0).clamp(0.0, 1.0)) * mg

    def _gather_channel(
        ch: int, delta: torch.Tensor | None, clip_val: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if delta is None:
            mc = (color_idx == ch).unsqueeze(1).float()
            sc = cfa_f * mc
            cc = (((cfa_f / clip_val).clamp(0.0, 1.0) * 2.0 - 1.0).clamp(0.0, 1.0)) * mc
            return sc, mc, cc

        dx_q = delta[:, 0:1]  # (B, 1, H, W)
        dy_q = delta[:, 1:2]
        # One fixed-point step s = q + delta(clamp(round(q + delta(q)))) + 4x4 window [floor(s)-1 .. floor(s)+2]
        kx_init = torch.round(xs + dx_q).long().clamp(0, w - 1)
        ky_init = torch.round(ys + dy_q).long().clamp(0, h - 1)
        init_flat = (ky_init * w + kx_init).view(b, 1, h * w)
        dx_ref = torch.gather(dx_q.view(b, 1, h * w), 2, init_flat).view(b, 1, h, w)
        dy_ref = torch.gather(dy_q.view(b, 1, h * w), 2, init_flat).view(b, 1, h, w)

        kx_base = torch.floor(xs + dx_ref).long() - 1
        ky_base = torch.floor(ys + dy_ref).long() - 1

        s_acc = torch.zeros_like(cfa_f)
        w_acc = torch.zeros_like(cfa_f)
        c_acc = torch.zeros_like(cfa_f)

        # Inspect 4x4 integer sensor neighbourhood [floor(s)-1 .. floor(s)+2]
        for oy in range(4):
            ky = ky_base + oy
            if same_phase_border:
                assert period is not None
                valid_y = torch.ones_like(ky, dtype=torch.bool)
                ky_src = _same_phase_coord(ky, h, period)
            else:
                valid_y = (ky >= 0) & (ky < h)
                ky_src = ky.clamp(0, h - 1)
            ky_delta = ky.clamp(0, h - 1)

            for ox in range(4):
                kx = kx_base + ox
                if same_phase_border:
                    assert period is not None
                    valid = valid_y
                    kx_src = _same_phase_coord(kx, w, period)
                else:
                    valid = valid_y & (kx >= 0) & (kx < w)
                    kx_src = kx.clamp(0, w - 1)
                kx_delta = kx.clamp(0, w - 1)

                src_flat = ky_src * w + kx_src  # (B, 1, H, W)
                delta_flat = ky_delta * w + kx_delta

                k_col = torch.gather(color_idx.view(b, h * w), 1, src_flat.view(b, h * w)).view(b, 1, h, w)
                is_ch = valid & (k_col == ch)

                # Forward scene position of sensor site k: p(k) = k - delta(k)
                dk_x = torch.gather(dx_q.view(b, 1, h * w), 2, delta_flat.view(b, 1, h * w)).view(b, 1, h, w)
                dk_y = torch.gather(dy_q.view(b, 1, h * w), 2, delta_flat.view(b, 1, h * w)).view(b, 1, h, w)
                px_k = kx.float() - dk_x
                py_k = ky.float() - dk_y

                wx = (1.0 - (px_k - xs).abs()).clamp(min=0.0)
                wy = (1.0 - (py_k - ys).abs()).clamp(min=0.0)
                wt = wx * wy * is_ch.float()

                val_k = torch.gather(cfa_f.view(b, 1, h * w), 2, src_flat.view(b, 1, h * w)).view(b, 1, h, w)
                ratio_k = ((val_k / clip_val).clamp(0.0, 1.0) * 2.0 - 1.0).clamp(0.0, 1.0)

                s_acc = s_acc + wt * val_k
                w_acc = w_acc + wt
                c_acc = c_acc + wt * ratio_k

        return s_acc, w_acc, c_acc

    sr, wr, clip_r = _gather_channel(0, delta_r, clips[0])
    sb, wb, clip_b = _gather_channel(2, delta_b, clips[2])
    clip_out = torch.maximum(clip_g, torch.maximum(clip_r, clip_b))
    return torch.cat([sr, sg, sb, wr, mg, wb, clip_out], dim=1)


def splat_raw_cfa_scatter(
    cfa: torch.Tensor,
    color_idx: torch.Tensor,
    delta_r: torch.Tensor | None = None,
    delta_b: torch.Tensor | None = None,
    clips: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> torch.Tensor:
    """Reference forward-scatter implementation of 2x2 bilinear splatting (for parity & CUDA speed)."""
    b, _, h, w = cfa.shape
    device = cfa.device
    cfa_f = cfa.float()
    if color_idx.dim() == 2:
        color_idx = color_idx.unsqueeze(0)
    color_idx = color_idx.expand(b, h, w)
    xs, ys = _base_grid(h, w, device)

    mg = (color_idx == 1).unsqueeze(1).float()
    sg = cfa_f * mg
    clip_g = (((cfa_f / clips[1]).clamp(0.0, 1.0) * 2.0 - 1.0).clamp(0.0, 1.0)) * mg

    def _scatter_channel(
        ch: int, delta: torch.Tensor | None, clip_val: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if delta is None:
            mc = (color_idx == ch).unsqueeze(1).float()
            sc = cfa_f * mc
            cc = (((cfa_f / clip_val).clamp(0.0, 1.0) * 2.0 - 1.0).clamp(0.0, 1.0)) * mc
            return sc, mc, cc

        is_ch = (color_idx == ch).unsqueeze(1).float()
        px = xs - delta[:, 0:1]
        py = ys - delta[:, 1:2]
        x0 = torch.floor(px).long()
        y0 = torch.floor(py).long()
        fx = px - x0.float()
        fy = py - y0.float()

        ratio_k = ((cfa_f / clip_val).clamp(0.0, 1.0) * 2.0 - 1.0).clamp(0.0, 1.0)

        s_flat = torch.zeros((b, h * w), device=device, dtype=torch.float32)
        w_flat = torch.zeros((b, h * w), device=device, dtype=torch.float32)
        c_flat = torch.zeros((b, h * w), device=device, dtype=torch.float32)

        corners = [
            (x0, y0, (1.0 - fx) * (1.0 - fy)),
            (x0 + 1, y0, fx * (1.0 - fy)),
            (x0, y0 + 1, (1.0 - fx) * fy),
            (x0 + 1, y0 + 1, fx * fy),
        ]
        for tx, ty, wt_raw in corners:
            valid = (tx >= 0) & (tx < w) & (ty >= 0) & (ty < h)
            wt = (wt_raw * is_ch * valid.float()).view(b, h * w)
            idx = (ty.clamp(0, h - 1) * w + tx.clamp(0, w - 1)).view(b, h * w)
            s_flat.scatter_add_(1, idx, wt * cfa_f.view(b, h * w))
            w_flat.scatter_add_(1, idx, wt)
            c_flat.scatter_add_(1, idx, wt * ratio_k.view(b, h * w))

        return s_flat.view(b, 1, h, w), w_flat.view(b, 1, h, w), c_flat.view(b, 1, h, w)

    sr, wr, clip_r = _scatter_channel(0, delta_r, clips[0])
    sb, wb, clip_b = _scatter_channel(2, delta_b, clips[2])
    clip_out = torch.maximum(clip_g, torch.maximum(clip_r, clip_b))
    return torch.cat([sr, sg, sb, wr, mg, wb, clip_out], dim=1)


def warp_rgb_optical_ca(
    rgb: torch.Tensor,
    delta_r: torch.Tensor,
    delta_b: torch.Tensor,
) -> torch.Tensor:
    """Simulate optical lateral CA before sensor mosaicing.

    Sensor pixel k = (x, y) captures scene radiance from p_c(k) = k - delta_c(k).
    Green is unshifted. Bicubic interpolation is clamped to >= 0 before noise/clipping.
    """
    _, _, h, w = rgb.shape
    xs, ys = _base_grid(h, w, rgb.device, rgb.dtype)

    def _sample_ch(ch_plane: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        px = xs - delta[:, 0:1]
        py = ys - delta[:, 1:2]
        gx = (px / max(w - 1, 1)) * 2.0 - 1.0
        gy = (py / max(h - 1, 1)) * 2.0 - 1.0
        grid = torch.stack([gx.squeeze(1), gy.squeeze(1)], dim=-1)
        sampled = F.grid_sample(ch_plane, grid, mode="bicubic", padding_mode="border", align_corners=True)
        return sampled.clamp(min=0.0)

    r_warped = _sample_ch(rgb[:, 0:1], delta_r)
    g_exact = rgb[:, 1:2]
    b_warped = _sample_ch(rgb[:, 2:3], delta_b)
    return torch.cat([r_warped, g_exact, b_warped], dim=1)


def apply_optical_loca(
    rgb_pad: torch.Tensor,
    *,
    prob: float | torch.Tensor,
    max_sigma: float = 2.2,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Simulate optical longitudinal CA / spherochromatism (LoCA) on sensor irradiance.

    Green stays 100% untouched (razor-sharp best focus). On `prob` (scalar or (B,) tensor) fraction of patches,
    Red and/or Blue receives a fast-lens core+halo isotropic Gaussian PSF (sigma in [0.90, max_sigma],
    halo_mix in [0.60, 1.0]). Applied BEFORE target cropping so mosaic == gather(target) has
    zero deconvolution mismatch.
    """
    if max_sigma <= 0.1:
        return rgb_pad
    if isinstance(prob, (int, float)) and prob <= 0.0:
        return rgb_pad
    b, _, h, w = rgb_pad.shape
    dev = rgb_pad.device
    p_vec = prob.view(b) if isinstance(prob, torch.Tensor) else prob
    active = torch.rand((b,), device=dev, generator=generator) < p_vec
    if not active.any():
        return rgb_pad

    idx = active.nonzero(as_tuple=True)[0]
    k = idx.numel()
    rb = rgb_pad[idx][:, [0, 2]]  # (k, 2, h, w)

    # 50% both R & B defocused (purple/magenta fringe), 25% B only, 25% R only
    mode = torch.randint(0, 12, (k,), device=dev, generator=generator)
    blur_r = (mode < 6) | (mode >= 9)
    blur_b = mode < 9

    min_s = min(0.90, max_sigma)
    sig_r = torch.where(
        blur_r,
        min_s + (max_sigma - min_s) * torch.rand((k,), device=dev, generator=generator),
        torch.zeros((k,), device=dev, dtype=torch.float32),
    )
    sig_b = torch.where(
        blur_b,
        min_s + (max_sigma - min_s) * torch.rand((k,), device=dev, generator=generator),
        torch.zeros((k,), device=dev, dtype=torch.float32),
    )
    sig = torch.stack([sig_r, sig_b], dim=1).reshape(k * 2, 1)  # (2k, 1)

    rad = 6
    coords = torch.arange(-rad, rad + 1, device=dev, dtype=torch.float32).view(1, 2 * rad + 1)
    is_blur = sig > 0.05
    sig_safe = sig.clamp(min=0.25)
    w1 = torch.exp(-0.5 * (coords / sig_safe) ** 2)
    dirac = (coords == 0.0).float()
    w1 = torch.where(is_blur, w1 / w1.sum(dim=1, keepdim=True), dirac)  # (2k, 13)

    x_flat = rb.reshape(1, k * 2, h, w)
    h_out = F.conv2d(F.pad(x_flat, (rad, rad, 0, 0), mode="reflect"), w1.view(k * 2, 1, 1, 2 * rad + 1), groups=k * 2)
    v_out = F.conv2d(F.pad(h_out, (0, 0, rad, rad), mode="reflect"), w1.view(k * 2, 1, 2 * rad + 1, 1), groups=k * 2)
    rb_blur = v_out.reshape(k, 2, h, w)

    halo_mix = 0.60 + 0.40 * torch.rand((k, 2, 1, 1), device=dev, generator=generator)
    rb_out = ((1.0 - halo_mix) * rb + halo_mix * rb_blur).clamp(0.0, 1.0)

    out = rgb_pad.clone()
    out[idx, 0] = rb_out[:, 0]
    out[idx, 2] = rb_out[:, 1]
    return out


def apply_uncompensated_chromatic_shift(
    rgb_pad: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    max_shift_px: float = 2.5,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Shift R and B relative to untouched G for `active_mask` (B, 1, 1, 1) bool patches."""
    if max_shift_px <= 0.0 or not active_mask.any():
        return rgb_pad
    b, _, h, w = rgb_pad.shape
    dev = rgb_pad.device
    xs, ys = _base_grid(h, w, dev, rgb_pad.dtype)

    use_int = torch.rand((b, 1, 1, 1), device=dev, generator=generator) < 0.40

    dx_ri = torch.randint(-2, 3, (b, 1, 1, 1), device=dev, generator=generator).float()
    dy_ri = torch.randint(-2, 3, (b, 1, 1, 1), device=dev, generator=generator).float()
    opp_int = torch.rand((b, 1, 1, 1), device=dev, generator=generator) < 0.50
    dx_bi_rand = torch.randint(-2, 3, (b, 1, 1, 1), device=dev, generator=generator).float()
    dy_bi_rand = torch.randint(-2, 3, (b, 1, 1, 1), device=dev, generator=generator).float()
    dx_bi = torch.where(opp_int, (-dx_ri).clamp(-2.0, 2.0), dx_bi_rand)
    dy_bi = torch.where(opp_int, (-dy_ri).clamp(-2.0, 2.0), dy_bi_rand)
    all_zero = (dx_ri == 0) & (dy_ri == 0) & (dx_bi == 0) & (dy_bi == 0)
    dx_ri = torch.where(all_zero, torch.ones_like(dx_ri), dx_ri)

    def _shift_nearest(ch_plane: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
        px = (xs - dx).clamp(0.0, float(w - 1))
        py = (ys - dy).clamp(0.0, float(h - 1))
        gx = (px / max(w - 1, 1)) * 2.0 - 1.0
        gy = (py / max(h - 1, 1)) * 2.0 - 1.0
        grid = torch.stack([gx.squeeze(1), gy.squeeze(1)], dim=-1)
        return F.grid_sample(ch_plane, grid, mode="nearest", padding_mode="border", align_corners=True)

    rgb_int = torch.cat(
        [
            _shift_nearest(rgb_pad[:, 0:1], dx_ri, dy_ri),
            rgb_pad[:, 1:2],
            _shift_nearest(rgb_pad[:, 2:3], dx_bi, dy_bi),
        ],
        dim=1,
    )

    min_px = min(0.30, max_shift_px)
    ang_r = 2.0 * np.pi * torch.rand((b, 1, 1, 1), device=dev, generator=generator)
    mag_r = min_px + (max_shift_px - min_px) * torch.rand((b, 1, 1, 1), device=dev, generator=generator)
    use_dispersive = torch.rand((b, 1, 1, 1), device=dev, generator=generator) < 0.65
    ang_b_opp = ang_r + np.pi + 0.30 * torch.randn((b, 1, 1, 1), device=dev, generator=generator).clamp(-1.0, 1.0)
    ang_b_ind = 2.0 * np.pi * torch.rand((b, 1, 1, 1), device=dev, generator=generator)
    ang_b = torch.where(use_dispersive, ang_b_opp, ang_b_ind)
    mag_b = min_px + (max_shift_px - min_px) * torch.rand((b, 1, 1, 1), device=dev, generator=generator)

    keep_r0 = torch.rand((b, 1, 1, 1), device=dev, generator=generator) < 0.12
    keep_b0 = (~keep_r0) & (torch.rand((b, 1, 1, 1), device=dev, generator=generator) < 0.14)
    mag_r = torch.where(keep_r0, torch.zeros_like(mag_r), mag_r)
    mag_b = torch.where(keep_b0, torch.zeros_like(mag_b), mag_b)

    dr_sub = torch.cat([mag_r * torch.cos(ang_r), mag_r * torch.sin(ang_r)], dim=1).expand(b, 2, h, w)
    db_sub = torch.cat([mag_b * torch.cos(ang_b), mag_b * torch.sin(ang_b)], dim=1).expand(b, 2, h, w)
    rgb_sub = warp_rgb_optical_ca(rgb_pad, dr_sub, db_sub)

    shifted = torch.where(use_int, rgb_int, rgb_sub)
    return torch.where(active_mask, shifted, rgb_pad)


class BatchCASynthesizer:
    """Fast GPU synthesizer producing 7-ch sub-pixel splatted inputs + clean RGB targets."""

    def __init__(
        self,
        patch_size: int,
        margin: int,
        device: torch.device,
        *,
        ca_prob: float = 0.36,
        ca_max_px: float = 4.8,
        ca_jitter_px: float = 0.04,
        uncomp_ca_prob: float = 0.18,
        uncomp_ca_max_px: float = 2.4,
        loca_prob: float = 0.12,
        loca_max_sigma: float = 2.2,
        random_cfa_prob: float = 0.02,
        chroma_decouple_prob: float = 0.0,
        noise_sigma: tuple[float, float] = (0.0, 0.0),
        shot_noise: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.patch_size = patch_size
        self.margin = margin
        self.full_size = patch_size + 2 * margin
        self.device = device
        self.ca_prob = ca_prob
        self.ca_max_px = ca_max_px
        self.ca_jitter_px = ca_jitter_px
        self.uncomp_ca_prob = uncomp_ca_prob
        self.uncomp_ca_max_px = uncomp_ca_max_px
        self.loca_prob = loca_prob
        self.loca_max_sigma = loca_max_sigma
        self.random_cfa_prob = random_cfa_prob
        self.chroma_decouple_prob = chroma_decouple_prob
        self.noise_sigma = noise_sigma
        self.shot_noise = shot_noise

        fs = self.full_size
        m = self.margin
        xtrans_phases = []
        for dy in range(6):
            for dx in range(6):
                ry = (dy + m) % 6
                rx = (dx + m) % 6
                rolled = np.roll(np.roll(XTRANS_PATTERN, ry, axis=0), rx, axis=1)
                tiled = np.tile(rolled, ((fs + 5) // 6, (fs + 5) // 6))[:fs, :fs]
                xtrans_phases.append(tiled)
        bayer_phases = []
        for dy in range(2):
            for dx in range(2):
                ry = (dy + m) % 2
                rx = (dx + m) % 2
                rolled = np.roll(np.roll(BAYER_PATTERN, ry, axis=0), rx, axis=1)
                tiled = np.tile(rolled, ((fs + 1) // 2, (fs + 1) // 2))[:fs, :fs]
                bayer_phases.append(tiled)

        self.xtrans_bank = torch.from_numpy(np.stack(xtrans_phases, axis=0)).long().to(device)
        self.bayer_bank = torch.from_numpy(np.stack(bayer_phases, axis=0)).long().to(device)
        self.local_x, self.local_y = _base_grid(fs, fs, device)
        self.local_x = self.local_x - fs * 0.5
        self.local_y = self.local_y - fs * 0.5

    def sample_ca_fields(
        self,
        batch_size: int,
        *,
        ca_prob: float | None = None,
        min_ca_px: float = 0.0,
        max_ca_px: float | None = None,
        jitter_px: float | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate (delta_true_r, delta_true_b, delta_est_r, delta_est_b) of shape (B, 2, fs, fs)."""
        prob = self.ca_prob if ca_prob is None else ca_prob
        max_px = self.ca_max_px if max_ca_px is None else max_ca_px
        jit = self.ca_jitter_px if jitter_px is None else jitter_px
        dev = self.device
        fs = self.full_size

        if prob <= 0.0 or max_px <= 0.0:
            z = torch.zeros((batch_size, 2, fs, fs), device=dev, dtype=torch.float32)
            return z, z, z, z

        active = (torch.rand((batch_size, 1, 1, 1), device=dev, generator=generator) < prob).float()

        half_diag = 1400.0 + 2400.0 * torch.rand((batch_size, 1, 1, 1), device=dev, generator=generator)
        theta = 2.0 * np.pi * torch.rand((batch_size, 1, 1, 1), device=dev, generator=generator)
        rho0 = 0.25 + 0.80 * torch.sqrt(torch.rand((batch_size, 1, 1, 1), device=dev, generator=generator))
        vx = rho0 * half_diag * torch.cos(theta) + self.local_x
        vy = rho0 * half_diag * torch.sin(theta) + self.local_y
        rho = torch.hypot(vx, vy) / half_diag
        rho0_safe = rho0.clamp(min=0.25)

        def _channel_delta() -> tuple[torch.Tensor, torch.Tensor]:
            mag = min_ca_px + (max_px - min_ca_px) * torch.rand((batch_size, 1, 1, 1), device=dev, generator=generator)
            sign = torch.where(
                torch.rand((batch_size, 1, 1, 1), device=dev, generator=generator) < 0.5,
                torch.full_like(mag, -1.0),
                torch.full_like(mag, 1.0),
            )
            cubic_mix = torch.rand((batch_size, 1, 1, 1), device=dev, generator=generator)
            profile = (1.0 - cubic_mix) + cubic_mix * ((rho / rho0_safe) ** 2)
            dm = sign * (mag / (rho0_safe * half_diag)) * profile * active

            decenter = (torch.rand((batch_size, 2, 1, 1), device=dev, generator=generator) * 2.0 - 1.0) * 0.20 * active
            d_true = torch.cat([dm * vx, dm * vy], dim=1) + decenter

            if jit > 0.0:
                err = torch.randn((batch_size, 2, 1, 1), device=dev, generator=generator).clamp(-2.5, 2.5) * jit * active
                d_est = d_true + err
            else:
                d_est = d_true
            return d_true, d_est

        dr_true, dr_est = _channel_delta()
        db_true, db_est = _channel_delta()
        return dr_true, db_true, dr_est, db_est

    def sample_patterns(
        self,
        batch_size: int,
        *,
        cfa_mode: str = "unified",
        canonical_phase: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Return (B, fs, fs) int64 colour index map."""
        dev = self.device
        fs = self.full_size
        if cfa_mode == "xtrans":
            if canonical_phase:
                return self.xtrans_bank[0:1].expand(batch_size, fs, fs)
            idx = torch.randint(0, 36, (batch_size,), device=dev, generator=generator)
            return self.xtrans_bank[idx]
        if cfa_mode == "bayer":
            if canonical_phase:
                return self.bayer_bank[0:1].expand(batch_size, fs, fs)
            idx = torch.randint(0, 4, (batch_size,), device=dev, generator=generator)
            return self.bayer_bank[idx]

        if canonical_phase:
            x_pat = self.xtrans_bank[0:1].expand(batch_size, fs, fs)
            b_pat = self.bayer_bank[0:1].expand(batch_size, fs, fs)
        else:
            rand_phase = torch.rand((batch_size,), device=dev, generator=generator) < 0.15
            x_idx = torch.where(
                rand_phase,
                torch.randint(0, 36, (batch_size,), device=dev, generator=generator),
                torch.zeros((batch_size,), dtype=torch.long, device=dev),
            )
            b_idx = torch.where(
                rand_phase,
                torch.randint(0, 4, (batch_size,), device=dev, generator=generator),
                torch.zeros((batch_size,), dtype=torch.long, device=dev),
            )
            x_pat = self.xtrans_bank[x_idx]
            b_pat = self.bayer_bank[b_idx]

        use_xtrans = torch.rand((batch_size, 1, 1), device=dev, generator=generator) < 0.5
        pat = torch.where(use_xtrans, x_pat, b_pat)

        if self.random_cfa_prob > 0.0 and not canonical_phase:
            use_rand = torch.rand((batch_size, 1, 1), device=dev, generator=generator) < self.random_cfa_prob
            if use_rand.any():
                u = torch.rand((batch_size, fs, fs), device=dev, generator=generator)
                rand_pat = torch.where(u < 0.25, 0, torch.where(u < 0.75, 1, 2)).long()
                pat = torch.where(use_rand, rand_pat, pat)
        return pat

    @torch.no_grad()
    def synthesize_batch(
        self,
        rgb_pad: torch.Tensor,
        *,
        cfa_mode: str = "unified",
        augment_ca: bool = True,
        force_ca_range: tuple[float, float] | None = None,
        canonical_phase: bool = False,
        add_noise: bool = True,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert padded clean RGB (B, 3, fs, fs) -> (splat_inputs [B, 7, P, P], clean_targets [B, 3, P, P])."""
        rgb_pad = rgb_pad.to(self.device, dtype=torch.float32, non_blocking=True)
        b = rgb_pad.shape[0]
        m = self.margin
        p = self.patch_size

        if augment_ca and force_ca_range is None and self.chroma_decouple_prob > 0.0:
            active_cd = torch.rand((b, 1, 1, 1), device=self.device, generator=generator) < self.chroma_decouple_prob
            if active_cd.any():
                rb = rgb_pad[:, [0, 2]]
                rb_low = F.avg_pool2d(F.pad(rb, (2, 2, 2, 2), mode="reflect"), 5, stride=1)
                rb_hf = rb - rb_low
                mode = torch.randint(0, 3, (b, 1, 1, 1), device=self.device, generator=generator)
                one = torch.ones((b, 1, 1, 1), device=self.device, dtype=torch.float32)
                alpha_r = torch.where(
                    (mode == 0) | (mode == 2),
                    0.60 * torch.rand((b, 1, 1, 1), device=self.device, generator=generator),
                    one,
                )
                alpha_b = torch.where(
                    (mode == 1) | (mode == 2),
                    0.60 * torch.rand((b, 1, 1, 1), device=self.device, generator=generator),
                    one,
                )
                alpha = torch.cat([alpha_r, alpha_b], dim=1)
                rb_mod = (rb_low + alpha * rb_hf).clamp(0.0, 1.0)
                rb_out = torch.where(active_cd, rb_mod, rb)
                rgb_pad = torch.stack([rb_out[:, 0], rgb_pad[:, 1], rb_out[:, 1]], dim=1)

        is_comp_ca: torch.Tensor | None = None
        is_uncomp_ca: torch.Tensor | None = None
        if augment_ca and force_ca_range is None and (self.ca_prob > 0.0 or self.uncomp_ca_prob > 0.0):
            u_lat = torch.rand((b, 1, 1, 1), device=self.device, generator=generator)
            is_comp_ca = (u_lat < self.ca_prob) & (self.ca_max_px > 0.0)
            is_uncomp_ca = (u_lat >= self.ca_prob) & (u_lat < self.ca_prob + self.uncomp_ca_prob)

        if augment_ca and force_ca_range is None and self.loca_prob > 0.0:
            loca_p: float | torch.Tensor
            if is_uncomp_ca is not None:
                p_uncomp = min(0.50, 2.5 * self.loca_prob)
                p_other = 0.50 * self.loca_prob
                loca_p = torch.where(
                    is_uncomp_ca.view(b),
                    torch.full((b,), p_uncomp, device=self.device, dtype=torch.float32),
                    torch.full((b,), p_other, device=self.device, dtype=torch.float32),
                )
            else:
                loca_p = self.loca_prob
            rgb_pad = apply_optical_loca(
                rgb_pad, prob=loca_p, max_sigma=self.loca_max_sigma, generator=generator,
            )

        if is_uncomp_ca is not None and is_uncomp_ca.any():
            rgb_pad = apply_uncompensated_chromatic_shift(
                rgb_pad, is_uncomp_ca, max_shift_px=self.uncomp_ca_max_px, generator=generator,
            )

        target = rgb_pad[:, :, m : m + p, m : m + p].clamp(0.0, 1.0)

        color_idx = self.sample_patterns(
            b, cfa_mode=cfa_mode, canonical_phase=canonical_phase, generator=generator,
        )

        dr_est: torch.Tensor | None
        db_est: torch.Tensor | None
        if force_ca_range is not None:
            dr_true, db_true, dr_est, db_est = self.sample_ca_fields(
                b, ca_prob=1.0, min_ca_px=force_ca_range[0], max_ca_px=force_ca_range[1],
                jitter_px=self.ca_jitter_px, generator=generator,
            )
            warped = warp_rgb_optical_ca(rgb_pad, dr_true, db_true)
            use_ca = True
        elif is_comp_ca is not None and is_comp_ca.any():
            dr_true, db_true, dr_est, db_est = self.sample_ca_fields(
                b, ca_prob=1.0, generator=generator,
            )
            comp_f = is_comp_ca.float()
            dr_true = dr_true * comp_f
            db_true = db_true * comp_f
            dr_est = dr_est * comp_f
            db_est = db_est * comp_f
            warped = torch.where(is_comp_ca, warp_rgb_optical_ca(rgb_pad, dr_true, db_true), rgb_pad)
            use_ca = True
        else:
            warped = rgb_pad
            dr_est = db_est = None
            use_ca = False

        cfa_pad = torch.gather(warped, 1, color_idx.unsqueeze(1))

        if add_noise and (self.noise_sigma[1] > 0 or self.shot_noise[1] > 0):
            r_min, r_max = self.noise_sigma
            s_min, s_max = self.shot_noise
            read_s = r_min + (r_max - r_min) * torch.rand((b, 1, 1, 1), device=self.device, generator=generator)
            shot_c = s_min + (s_max - s_min) * torch.rand((b, 1, 1, 1), device=self.device, generator=generator)
            noise_var = shot_c * cfa_pad.clamp(min=0.0) + read_s ** 2
            cfa_pad = cfa_pad + torch.randn(
                cfa_pad.shape, device=self.device, dtype=cfa_pad.dtype, generator=generator,
            ) * noise_var.sqrt()

        cfa_pad = cfa_pad.clamp(max=1.0)

        splat_fn = splat_raw_cfa_scatter if cfa_pad.is_cuda else splat_raw_cfa_gather
        splat_full = splat_fn(
            cfa_pad, color_idx,
            dr_est if use_ca else None,
            db_est if use_ca else None,
        )
        inputs = splat_full[:, :, m : m + p, m : m + p].contiguous()
        return inputs, target
