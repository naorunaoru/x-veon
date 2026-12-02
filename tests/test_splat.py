#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Sub-pixel forward CA splatting invariants: gather == scatter equivalence and comb-free flat ratio."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cfa import CFA_REGISTRY, make_cfa_mask  # noqa: E402
from splat import BatchCASynthesizer, splat_raw_cfa_gather, splat_raw_cfa_scatter  # noqa: E402


class SplatTest(unittest.TestCase):
    def test_gather_matches_scatter_on_bayer_and_xtrans_under_radial_ca(self) -> None:
        h, w = 64, 64
        synth = BatchCASynthesizer(patch_size=48, margin=8, device=torch.device("cpu"))
        gen = torch.Generator().manual_seed(42)
        dr, db, _, _ = synth.sample_ca_fields(4, ca_prob=1.0, min_ca_px=0.5, max_ca_px=4.8, jitter_px=0.0, generator=gen)
        cfa = torch.rand(4, 1, h, w, generator=gen)
        for cfa_type in ("bayer", "xtrans"):
            with self.subTest(cfa_type=cfa_type):
                pat = make_cfa_mask(h, w, CFA_REGISTRY[cfa_type])
                g_out = splat_raw_cfa_gather(cfa, pat, dr, db)
                s_out = splat_raw_cfa_scatter(cfa, pat, dr, db)
                # Interior (away from 6px border boundary) must match forward scatter to float32 precision
                diff = (g_out[:, :, 6:-6, 6:-6] - s_out[:, :, 6:-6, 6:-6]).abs().max()
                self.assertLess(float(diff), 1e-6)

    def test_flat_field_splat_ratio_equals_channel_value_even_at_same_phase_borders(self) -> None:
        h, w = 48, 48
        levels = torch.tensor([0.35, 0.55, 0.25]).view(1, 3, 1, 1)
        rgb = levels.expand(2, 3, h, w).clone()
        dr = torch.full((2, 2, h, w), -3.7)
        db = torch.full((2, 2, h, w), 3.4)
        for cfa_type, period in (("bayer", 2), ("xtrans", 6)):
            pat = make_cfa_mask(h, w, CFA_REGISTRY[cfa_type])
            cfa = torch.gather(rgb, 1, pat.view(1, 1, h, w).expand(2, 1, h, w))
            splat = splat_raw_cfa_gather(cfa, pat, dr, db, same_phase_border=True, period=period)
            s_rgb, w_rgb = splat[:, 0:3], splat[:, 3:6]
            for c, val in enumerate((0.35, 0.55, 0.25)):
                active = w_rgb[:, c] > 1e-5
                self.assertTrue(active.any())
                ratio = s_rgb[:, c][active] / w_rgb[:, c][active]
                self.assertTrue(torch.allclose(ratio, torch.full_like(ratio, val), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
