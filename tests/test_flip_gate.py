#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""HDR-FLIP gate: identical renders pass, a visible change fails, a missing counterpart fails."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "tools" / "nn-render"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import flip_gate  # noqa: E402


def write_render(directory: Path, name: str, img: np.ndarray) -> None:
    h, w, _ = img.shape
    img.astype("<f4").tofile(directory / f"{name}.f32")
    (directory / f"{name}.json").write_text(
        json.dumps({"width": w, "height": h, "file": name, "ms": 0, "backend": "test"})
    )


def rand_img(n: int) -> np.ndarray:
    return np.random.default_rng(0).random((n, n, 3), dtype=np.float32)


class FlipGateTest(unittest.TestCase):
    def test_identical_images_pass(self) -> None:
        img = rand_img(64)
        s = flip_gate.score(img, img.copy())
        self.assertEqual(s["mean"], 0.0)
        self.assertEqual(s["p999"], 0.0)

    def test_visible_change_fails_gate(self) -> None:
        img = rand_img(64)
        changed = img.copy()
        changed[8:24, 8:24] += 0.5
        self.assertGreater(flip_gate.score(img, changed)["p999"], 0.1)

    def test_cli_fails_on_missing_counterpart(self) -> None:
        img = rand_img(32)
        with tempfile.TemporaryDirectory() as tmp:
            ref, test, out = (Path(tmp) / d for d in ("ref", "test", "out"))
            ref.mkdir()
            test.mkdir()
            write_render(ref, "a", img)
            write_render(ref, "b", img)
            write_render(test, "a", img)
            self.assertEqual(flip_gate.main([str(ref), str(test), "--out", str(out)]), 1)

    def gate(self, ref_img: np.ndarray, test_img: np.ndarray, *flags: str) -> int:
        with tempfile.TemporaryDirectory() as tmp:
            ref, test, out = (Path(tmp) / d for d in ("ref", "test", "out"))
            ref.mkdir()
            test.mkdir()
            write_render(ref, "a", ref_img)
            write_render(test, "a", test_img)
            return flip_gate.main([str(ref), str(test), "--out", str(out), *flags])

    def test_default_mean_limit_is_0_005(self) -> None:
        img = rand_img(32)
        brighter = img * 1.005  # mean ~0.0096, p999 ~0.013: fails on the mean alone
        self.assertEqual(self.gate(img, brighter), 1)
        self.assertEqual(self.gate(img, brighter, "--mean", "0.01"), 0)

    def test_default_p999_limit_is_0_02(self) -> None:
        img = rand_img(32)
        changed = img.copy()
        changed[4:8, 4:8] += 0.01  # mean ~0.0014, p999 ~0.049: fails on p999 alone
        self.assertEqual(self.gate(img, changed), 1)
        self.assertEqual(self.gate(img, changed, "--p999", "0.1"), 0)

    def test_dotted_basename(self) -> None:
        img = rand_img(32)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_render(d, "frame.RAF", img)
            np.testing.assert_array_equal(flip_gate.load_render(d / "frame.RAF"), img)

    def test_cli_passes_identical(self) -> None:
        img = rand_img(32)
        with tempfile.TemporaryDirectory() as tmp:
            ref, test, out = (Path(tmp) / d for d in ("ref", "test", "out"))
            ref.mkdir()
            test.mkdir()
            write_render(ref, "a", img)
            write_render(test, "a", img)
            self.assertEqual(flip_gate.main([str(ref), str(test), "--out", str(out)]), 0)
            self.assertTrue((out / "a.flip.png").exists())
            self.assertIn("a", json.loads((out / "scores.json").read_text()))


if __name__ == "__main__":
    unittest.main()
