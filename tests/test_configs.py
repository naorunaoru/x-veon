#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The committed S configuration loads as written and survives the command line that uses it."""

from __future__ import annotations

import json
import sys
import unittest
from dataclasses import fields
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train import TrainConfig, parse_config  # noqa: E402

EXPECTED = {
    "cfa_type": "unified",
    "mode": "train",
    "epochs": 400,
    "batch_size": 96,
    "patch_size": 144,
    "lr": 0.0007,
    "warmup_epochs": 0,
    "val_split": 0.3,
    "patches_per_image": 16,
    "seed": 42,
    "l1_weight": 1.0,
    "recon_only": False,
    "fft_weight": 0.1,
    "fft_hann": True,
    "grad_weight": 0.25,
    "noise_min": 0.0,
    "noise_max": 0.0,
    "shot_noise_max": 0.0,
    "olpf_sigma_max": 0.0,
    "downscale_prob": 0.75,
    "gain_jitter_stops": 3.0,
    "ca_prob": 0.36,
    "ca_max_px": 4.8,
    "ca_jitter_px": 0.04,
    "uncomp_ca_prob": 0.18,
    "uncomp_ca_max_px": 2.4,
    "loca_prob": 0.12,
    "loca_max_sigma": 2.2,
    "ca_margin": 8,
    "random_cfa_prob": 0.02,
    "chroma_decouple_prob": 0.0,
    "base_width": 18,
    "stages": 3,
    "anchor_mode": "dir8",
    "refine_head": True,
    "decomp_mode": "coh_gated",
    "group_images": 32,
    "amp": False,
    "checkpoint_version": "v8.0.0",
    "checkpoint_major": 8,
    "architecture_tag": "v8",
}


class SConfigTest(unittest.TestCase):
    def test_file_holds_only_known_keys_and_the_agreed_values(self) -> None:
        known = {f.name for f in fields(TrainConfig)}
        path = REPO_ROOT / "configs" / "s_unified" / "config.json"
        data = json.loads(path.read_text())
        self.assertEqual(set(data) - known, set(), f"unknown keys in {path}")
        for key, value in EXPECTED.items():
            self.assertEqual(data[key], value, f"{path}: {key}")
        for removed in ("data_dir", "output_dir", "workers", "cache_patches", "cache_gb"):
            self.assertNotIn(removed, data)
        self.assertEqual(data["patch_size"] % 24, 0)

    def test_the_documented_command_keeps_every_value(self) -> None:
        argv = ["train.py", "--from-checkpoint", str(REPO_ROOT / "configs" / "s_unified"), "--no-resume",
                "--data-dir", "/data/raise:1500", "/data/hf_ha:1500",
                "--output-dir", "checkpoints/unified/v8.0.0", "--cache-patches", "--cache-gb", "38", "--workers", "4"]
        with mock.patch.object(sys, "argv", argv):
            cfg, _, resume, _ = parse_config()
        self.assertIsNone(resume)
        for key, value in EXPECTED.items():
            self.assertEqual(getattr(cfg, key), value, key)
        self.assertEqual(cfg.data_dir, ["/data/raise:1500", "/data/hf_ha:1500"])
        self.assertEqual((cfg.cache_patches, cfg.cache_gb, cfg.workers), (True, 38.0, 4))


if __name__ == "__main__":
    unittest.main()
