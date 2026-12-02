# SPDX-License-Identifier: MIT
"""Mac-only check of the generated programs against ONNX Runtime on CPU (imports wgpu)."""
from __future__ import annotations

import datetime
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

import export_onnx
from cfa import CFA_REGISTRY, make_channel_masks, make_model_input
from splat import splat_raw_cfa_gather

from .cli import MANIFEST, PRECISIONS, write_manifest
from .run_wgpu import run_program

TOLERANCE = {"fp32": 1e-4, "fp16": 2e-2}   # relative to max|ref| per tile, plus ABS_FLOOR
ABS_FLOOR = 1e-7
RAW_TILES = 4


def raw_cfa_type(path: Path) -> str:
    import rawpy

    with rawpy.imread(str(path)) as raw:
        pattern = np.asarray(raw.raw_pattern)
    return {6: "xtrans", 2: "bayer"}.get(int(pattern.shape[0]), "unknown")


def raw_tiles(path: Path, tile: int, count: int = RAW_TILES) -> list[tuple[str, torch.Tensor]]:
    """`count` mosaics (1, 1, tile, tile) with real detail, cut from a raw's visible area.

    Candidates sit on a grid aligned to 12 pixels (a multiple of both CFA periods, so the
    pattern phase is kept) and away from the borders; the ones with the most spread win.
    """
    import rawpy

    with rawpy.imread(str(path)) as raw:
        mosaic = raw.raw_image_visible.astype(np.float32)
        black = float(np.mean(raw.black_level_per_channel))
        white = float(raw.white_level)
    mosaic = np.clip((mosaic - black) / (white - black), 0.0, 1.0)
    h, w = mosaic.shape
    margin = 12 * 8
    if h < tile + 2 * margin or w < tile + 2 * margin:
        margin = 0
    if h < tile or w < tile:
        raise SystemExit(f"{path}: smaller than a {tile} px tile")
    step = max(12, tile // 12 * 12)
    scored = [(float(mosaic[y:y + tile, x:x + tile].std()), y, x)
              for y in range(margin, h - tile - margin + 1, step)
              for x in range(margin, w - tile - margin + 1, step)]
    scored.sort(key=lambda s: (-s[0], s[1], s[2]))
    out = []
    for _, y, x in scored[:count]:
        crop = torch.from_numpy(mosaic[y:y + tile, x:x + tile].copy()).reshape(1, 1, tile, tile)
        out.append((f"{path.name} at ({y}, {x})", crop))
    return out


def _build_inputs(cfa_type: str, tile: int, raws: Sequence[Path]) -> tuple[list[str], np.ndarray]:
    """Build 7-channel model inputs (names, x) covering synthetic, CA-splatted, and raw tiles."""
    names: list[str] = []
    batches: list[torch.Tensor] = []
    synth = export_onnx.verify_tiles(tile)

    sensors = ("xtrans", "bayer") if cfa_type == "unified" else (cfa_type,)
    for sensor in sensors:
        masks = make_channel_masks(tile, tile, CFA_REGISTRY[sensor])
        for label, m in synth.items():
            names.append(f"{sensor} {label}" if cfa_type == "unified" else label)
            batches.append(make_model_input(m, masks))

    if cfa_type == "unified":
        pat_x = torch.from_numpy(
            np.tile(CFA_REGISTRY["xtrans"], ((tile + 5) // 6, (tile + 5) // 6))[:tile, :tile]
        ).long().unsqueeze(0)
        dr = torch.full((1, 2, tile, tile), 1.35)
        db = torch.full((1, 2, tile, tile), -1.10)
        names.append("xtrans CA-splatted tile")
        batches.append(splat_raw_cfa_gather(synth["tile"], pat_x, dr, db))

    matched_sensors: set[str] = set()
    for r in raws:
        rcfa = raw_cfa_type(r)
        if rcfa not in sensors:
            continue
        matched_sensors.add(rcfa)
        masks = make_channel_masks(tile, tile, CFA_REGISTRY[rcfa])
        for label, crop in raw_tiles(r, tile):
            names.append(label)
            batches.append(make_model_input(crop, masks))

    missing = [s for s in sensors if s not in matched_sensors]
    if missing:
        print(f"warning: no {', '.join(missing)} raw given; those sensor paths use synthetic tiles only")

    x = torch.cat(batches, dim=0).numpy().astype(np.float32)
    return names, np.ascontiguousarray(x)


def check(entry_key: str, out_dir: Path, raws: Sequence[Path]) -> dict[str, dict[str, Any]]:
    """Run both precisions against ONNX Runtime; per precision: pass, max_abs, tolerance, worst tile, tiles."""
    manifest: dict[str, Any] = json.loads((out_dir / MANIFEST).read_text())
    entry = manifest[entry_key]
    wgsl = entry.get("wgsl")
    if not wgsl:
        raise SystemExit(f"{entry_key}: no wgsl field; run generate first")
    cfa_type = str(entry.get("cfa_type", "unified"))
    programs = {p: json.loads((out_dir / wgsl["programs"][p]["file"]).read_text()) for p in PRECISIONS}
    weights = {p: (out_dir / wgsl["programs"][p]["weights"]["file"]).read_bytes() for p in PRECISIONS}
    for p in PRECISIONS:     # the files must be the ones the manifest describes
        if hashlib.sha256(json.dumps(programs[p], sort_keys=True, separators=(",", ":")).encode()).hexdigest() \
                != wgsl["programs"][p]["sha256"] \
                or hashlib.sha256(weights[p]).hexdigest() != wgsl["programs"][p]["weights"]["sha256"]:
            raise SystemExit(f"{entry_key} {p}: files do not match models.json; run generate")
    tile = programs["fp32"]["io"]["tile"]

    names, x = _build_inputs(cfa_type, tile, raws)

    session = ort.InferenceSession(str(out_dir / entry["file"]), providers=["CPUExecutionProvider"])
    ref = session.run(None, {session.get_inputs()[0].name: x})[0]

    results: dict[str, dict[str, Any]] = {}
    for p in PRECISIONS:
        got = run_program(programs[p], weights[p], x)
        max_abs = 0.0
        worst: tuple[float, float, str] = (-1.0, 0.0, "")      # ratio to tolerance, tolerance, tile
        for i, name in enumerate(names):
            if not np.isfinite(got[i]).all():
                raise SystemExit(f"{entry_key} {p}: non-finite output on {name}")
            diff = float(np.max(np.abs(got[i] - ref[i])))
            tol = TOLERANCE[p] * float(np.max(np.abs(ref[i]))) + ABS_FLOOR
            max_abs = max(max_abs, diff)
            if diff / tol > worst[0]:
                worst = (diff / tol, tol, name)
        results[p] = {"pass": worst[0] <= 1.0, "max_abs": max_abs, "tolerance": worst[1],
                      "worst_tile": worst[2], "worst_ratio": worst[0], "tiles": len(names)}
    return results


def verify(entry_key: str, out_dir: Path, raws: Sequence[Path]) -> None:
    results = check(entry_key, out_dir, raws)
    manifest_path = out_dir / MANIFEST
    manifest: dict[str, Any] = json.loads(manifest_path.read_text())
    programs = manifest[entry_key]["wgsl"]["programs"]
    failures = []
    for p, r in results.items():
        print(f"{entry_key} {p}: {'PASS' if r['pass'] else 'FAIL'} max_abs {r['max_abs']:.3e}, "
              f"worst tile {r['worst_tile']!r} at {r['worst_ratio']:.2f} of its tolerance {r['tolerance']:.3e}, "
              f"{r['tiles']} tiles")
        if not r["pass"]:
            failures.append(f"{p} on {r['worst_tile']}")
            continue
        programs[p]["verified"] = {
            "sha256": programs[p]["sha256"], "weights_sha256": programs[p]["weights"]["sha256"],
            "max_abs": r["max_abs"], "tolerance": r["tolerance"], "tiles": r["tiles"],
            "at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        }
    write_manifest(manifest_path, manifest)
    if failures:
        raise SystemExit(f"{entry_key}: FAIL, " + "; ".join(failures))
