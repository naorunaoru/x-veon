#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""v8 SparseRGBUNet: layout, decomposition modes, exposure equivariance, jitter, precision."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cfa import CFA_REGISTRY, make_cfa_mask, make_channel_masks, make_model_input  # noqa: E402
from model import ARCHITECTURE_TAG, DEFAULT_BASE_WIDTH, MEAN_FLOOR, SparseRGBUNet, count_parameters  # noqa: E402
from splat import splat_raw_cfa_gather  # noqa: E402

SIZE = 96


def _input(cfa_type: str, level: float = 0.1, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    mosaic = torch.rand(2, 1, SIZE, SIZE, generator=g) * 2.0 * level
    return make_model_input(mosaic, make_channel_masks(SIZE, SIZE, CFA_REGISTRY[cfa_type]))


def _model(base_width: int = 12, **kw: object) -> SparseRGBUNet:
    torch.manual_seed(0)
    return SparseRGBUNet(base_width=base_width, **kw).eval()  # type: ignore[arg-type]


class LayoutTest(unittest.TestCase):
    def test_output_shape_for_both_cfa_types_and_decomposition_modes(self) -> None:
        for decomp_mode in ("coh_gated", "green_first", "joint"):
            m = _model(decomp_mode=decomp_mode, stages=2)
            for cfa_type in ("xtrans", "bayer"):
                with self.subTest(decomp_mode=decomp_mode, cfa_type=cfa_type):
                    y = m(_input(cfa_type))
                    self.assertEqual(tuple(y.shape), (2, 3, SIZE, SIZE))

    def test_one_stage_and_unknown_decomp_mode_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            SparseRGBUNet(stages=1)
        with self.assertRaises(ValueError):
            SparseRGBUNet(decomp_mode="invalid")

    def test_s_model_size_and_tag(self) -> None:
        self.assertEqual(ARCHITECTURE_TAG, "v8")
        self.assertEqual(DEFAULT_BASE_WIDTH, 18)
        self.assertEqual(count_parameters(SparseRGBUNet(base_width=18, stages=3)), 2_253_413)

    def test_zero_heads_return_exact_measured_samples_on_integer_grid(self) -> None:
        for cfa_type in ("xtrans", "bayer"):
            m = _model()
            assert m.g_net is not None and m.rb_net is not None
            for head in (m.g_net.head, m.rb_net.head):
                torch.nn.init.zeros_(head.weight)
                if head.bias is not None:
                    torch.nn.init.zeros_(head.bias)
            x = _input(cfa_type)
            y = m(x)
            w_rgb = x[:, 3:6]
            s_rgb = x[:, 0:3]
            self.assertTrue(torch.allclose(y * w_rgb, s_rgb, rtol=1e-5, atol=1e-7))


class ExposureTest(unittest.TestCase):
    def test_above_the_floor_output_scales_exactly_with_splatted_samples(self) -> None:
        m = _model()
        pat = make_cfa_mask(SIZE, SIZE, CFA_REGISTRY["xtrans"])
        g = torch.Generator().manual_seed(3)
        cfa = torch.rand(2, 1, SIZE, SIZE, generator=g) * 0.20 + 0.02
        dr = torch.full((2, 2, SIZE, SIZE), 1.25)
        db = torch.full((2, 2, SIZE, SIZE), -0.95)
        x = splat_raw_cfa_gather(cfa, pat, dr, db)
        with torch.no_grad():
            base = m(x)
            for k in (1 / 16, 1 / 4, 2.0):
                # Scale splatted sample sums S_RGB while holding weights W_RGB and clip=0 fixed
                scaled = torch.cat([x[:, 0:3] * k, x[:, 3:]], dim=1)
                denom = scaled[:, 3:6].sum(dim=(1, 2, 3))
                self.assertTrue(((scaled[:, 0:3].sum(dim=(1, 2, 3)) / denom) >= MEAN_FLOOR).all())
                err = (m(scaled) - k * base).abs().max() / (k * base).abs().max()
                self.assertLess(float(err), 1e-4, f"k={k}")

    def test_below_the_floor_output_is_finite(self) -> None:
        m = _model()
        masks = make_channel_masks(SIZE, SIZE, CFA_REGISTRY["xtrans"])
        with torch.no_grad():
            self.assertTrue(torch.isfinite(m(torch.zeros(1, 7, SIZE, SIZE))).all())
            self.assertTrue(torch.isfinite(m(make_model_input(torch.zeros(1, 1, SIZE, SIZE), masks))).all())
            noise = torch.randn(1, 1, SIZE, SIZE, generator=torch.Generator().manual_seed(1)) * 0.005 - 0.001
            self.assertTrue(torch.isfinite(m(make_model_input(noise, masks))).all())

    def test_output_is_continuous_across_the_floor(self) -> None:
        m = _model()
        x = _input("xtrans")
        s_rgb, w_rgb = x[:, 0:3], x[:, 3:6]
        g_mean = s_rgb[:, 1:2].sum(dim=(2, 3), keepdim=True) / w_rgb[:, 1:2].sum(dim=(2, 3), keepdim=True)
        unit_s = s_rgb / g_mean
        with torch.no_grad():
            above = m(torch.cat([unit_s * MEAN_FLOOR * 1.01, x[:, 3:]], dim=1))
            below = m(torch.cat([unit_s * MEAN_FLOOR * 0.99, x[:, 3:]], dim=1))
        self.assertLess(float((above - below).abs().max() / above.abs().max()), 0.1)


class JitterAndPrecisionTest(unittest.TestCase):
    def test_jitter_acts_in_training_only(self) -> None:
        m = _model(gain_jitter_stops=3.0)
        x = _input("bayer")
        with torch.no_grad():
            self.assertTrue(torch.equal(m(x), m(x)))
            m.train()
            self.assertFalse(torch.equal(m(x), m(x)))

    def test_output_stays_float32_under_autocast(self) -> None:
        m = _model()
        x = _input("bayer")
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            y = m(x)
        self.assertEqual(y.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
