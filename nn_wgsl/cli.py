# SPDX-License-Identifier: MIT
"""Generate the WGSL programs of the exported models; `verify` is in verify.py (it needs wgpu)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from . import GENERATOR_VERSION
from .emit import build_program
from .graph import load_graph
from .program import program_bytes

MANIFEST = "models.json"
DEFAULT_OUTPUT_DIR = "shared/public/checkpoints"
PRECISIONS = ("fp32", "fp16")


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Replace the manifest in one step, so it is never left half written."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(path)


def generate(onnx_path: Path, out_dir: Path, model_key: str, previous: dict[str, Any] | None) -> dict[str, Any]:
    """Write the four program files for one model and return the manifest's `wgsl` field.

    A precision keeps its `verified` block from `previous` only if its program and weights are unchanged.
    """
    graph = load_graph(onnx_path)
    old_programs = (previous or {}).get("programs", {})
    programs: dict[str, Any] = {}
    for precision in PRECISIONS:
        program, weights = build_program(graph, model_key, precision)  # type: ignore[arg-type]
        body = program_bytes(program)
        (out_dir / program["weights"]["file"]).write_bytes(weights)
        file = f"{model_key}.{precision}.program.json"
        (out_dir / file).write_bytes(body)
        info: dict[str, Any] = {
            "file": file,
            "sha256": hashlib.sha256(body).hexdigest(),
            "weights": dict(program["weights"]),
        }
        old = old_programs.get(precision, {})
        verified = old.get("verified")
        if verified and old.get("sha256") == info["sha256"] \
                and old.get("weights", {}).get("sha256") == info["weights"]["sha256"]:
            info["verified"] = verified
        programs[precision] = info
    return {"generator_version": GENERATOR_VERSION, "programs": programs}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m nn_wgsl")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Folder holding models.json")
        p.add_argument("--key", default=None, help="Only this model key")
        if name == "verify":
            p.add_argument("--raw", nargs="+", type=Path, default=[], help="Raw files to cut tiles from")
    args = parser.parse_args(argv)
    out_dir = Path(args.output_dir)
    manifest_path = out_dir / MANIFEST
    if not manifest_path.exists():
        raise SystemExit(f"{manifest_path} not found")
    manifest: dict[str, Any] = json.loads(manifest_path.read_text())
    if args.key is not None and args.key not in manifest:
        raise SystemExit(f"no entry {args.key!r} in {MANIFEST}")
    keys = list(manifest) if args.key is None else [args.key]

    if args.command == "generate":
        for key in keys:
            entry = manifest[key]
            entry["wgsl"] = generate(out_dir / entry["file"], out_dir, key, entry.get("wgsl"))
            print(f"{key}: generated")
        write_manifest(manifest_path, manifest)
    else:
        from .verify import verify  # imports wgpu

        for key in keys:
            verify(key, out_dir, args.raw)
