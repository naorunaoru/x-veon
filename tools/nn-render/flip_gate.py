#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""HDR-FLIP gate between two directories of nn-render outputs (<name>.f32 + <name>.json)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import flip_evaluator
import numpy as np
from PIL import Image


def load_render(stem: Path) -> np.ndarray:
    meta = json.loads(stem.with_suffix(".json").read_text())
    data = np.fromfile(stem.with_suffix(".f32"), dtype="<f4")
    return data.reshape(meta["height"], meta["width"], 3).astype(np.float32, copy=False)


def flip_map(ref: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, float]:
    """HDR FLIP on linear input (HDR mode takes linear sRGB); returns the H x W error map and its mean."""
    err, mean, _ = flip_evaluator.evaluate(
        np.maximum(ref, 0.0), np.maximum(test, 0.0), "HDR", applyMagma=False
    )
    return err[..., 0], float(mean)


def score(ref: np.ndarray, test: np.ndarray) -> dict[str, float]:
    err, mean = flip_map(ref, test)
    return {"mean": mean, "p999": float(np.percentile(err, 99.9))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ref_dir", type=Path)
    ap.add_argument("test_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mean", type=float, default=0.01)
    ap.add_argument("--p999", type=float, default=0.1)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    scores: dict[str, dict[str, float | bool]] = {}
    failed = False
    for ref_f32 in sorted(args.ref_dir.glob("*.f32")):
        name = ref_f32.stem
        if not (args.test_dir / f"{name}.f32").exists():
            print(f"{name}: FAIL (no counterpart in {args.test_dir})")
            failed = True
            continue
        ref = load_render(args.ref_dir / name)
        test = load_render(args.test_dir / name)
        if ref.shape != test.shape:
            print(f"{name}: FAIL (shape {ref.shape} vs {test.shape})")
            failed = True
            continue
        err, mean = flip_map(ref, test)
        p999 = float(np.percentile(err, 99.9))
        ok = mean <= args.mean and p999 <= args.p999
        failed |= not ok
        scores[name] = {"mean": mean, "p999": p999, "pass": ok}
        Image.fromarray((np.clip(err, 0, 1) * 255).round().astype(np.uint8)).save(args.out / f"{name}.flip.png")
        print(f"{name}: mean={mean:.6f} p999={p999:.6f} {'ok' if ok else 'FAIL'}")
    (args.out / "scores.json").write_text(json.dumps(scores, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
