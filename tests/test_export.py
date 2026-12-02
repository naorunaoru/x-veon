#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Exporter: one named version to the app's keys, manifest merged, other layouts refused."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import export_onnx  # noqa: E402
from cfa import CFA_REGISTRY, make_channel_masks, make_model_input  # noqa: E402
from export_onnx import app_key, export_checkpoint, export_selected, select, verify_tiles  # noqa: E402
from model import SparseRGBUNet  # noqa: E402

PATCH = 48      # small multiple of 24 keeps export + ORT verification fast in tests


def _checkpoint(
    folder: Path, cfa_type: str = "unified", *, base_width: int = 12,
    tag: str = "v8", version: str = "v8.0.0", seed: int = 0,
) -> str:
    torch.manual_seed(seed)
    model = SparseRGBUNet(base_width=base_width, stages=2)
    path = folder / f"{cfa_type}-{version}{f'-{seed}' if seed else ''}.pt"
    torch.save({
        "epoch": 3, "model": model.state_dict(), "base_width": base_width, "stages": 2,
        "cfa_type": cfa_type, "anchor_mode": "dir8", "refine_head": True, "decomp_mode": "coh_gated",
        "architecture_tag": tag, "checkpoint_version": version, "checkpoint_major": int(version[1]),
    }, path)
    return str(path)


def _digests(folder: Path) -> dict[str, str]:
    """File name -> sha256 of every file in folder."""
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}


def _registry(folder: Path) -> dict:
    def entry(path: str, bw: int = 18) -> dict:
        return {"base_width": bw, "stable": {"best": {"path": path, "epoch": 4, "val_psnr": 30.6, "train_psnr": 29.5,
                                                       "val_loss": 0.03, "train_loss": 0.03}}}
    return {
        "unified": {
            "v8.0.0": entry(_checkpoint(folder, "unified", base_width=18), bw=18),
            "v8.0.0-w12": entry(_checkpoint(folder, "unified", base_width=12, version="v8.0.0-w12"), bw=12),
            "v7.1.0": entry(_checkpoint(folder, "unified", base_width=18, tag="v7", version="v7.1.0"), bw=18),
        },
    }


class SelectTest(unittest.TestCase):
    def test_a_version_must_be_named_and_must_exist(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            registry = _registry(Path(d))
            with self.assertRaises(SystemExit) as ctx:
                select(registry, version=None)
            self.assertIn("--version is required", str(ctx.exception))
            with self.assertRaises(SystemExit):
                select(registry, version="v9.9.9")

    def test_only_the_named_version_is_selected(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            picked = select(_registry(Path(d)), version="v8.0.0")
            self.assertEqual([k for k, _, _ in picked], ["unified_w18_base"])
            self.assertEqual(app_key("unified", 18), "unified_w18_base")


class ExportTest(unittest.TestCase):
    def test_exporting_one_entry_keeps_other_manifest_entries_and_runs_7ch_onnx(self) -> None:
        import onnxruntime as ort

        with tempfile.TemporaryDirectory() as d:
            registry = _registry(Path(d))
            out = Path(d) / "out"
            out.mkdir()
            other = {"file": "unified_w32_base.onnx", "source_sha256": "old", "base_width": 32}
            (out / "models.json").write_text(json.dumps({"unified_w32_base": other}))
            patcher = mock.patch.object(export_onnx, "verify", wraps=export_onnx.verify)
            verify = patcher.start()
            self.addCleanup(patcher.stop)

            manifest = export_selected(registry, out, version="v8.0.0-w12", patch_size=PATCH)
            self.assertEqual(manifest["unified_w32_base"], other)
            entry = manifest["unified_w12_base"]
            self.assertEqual(
                (entry["file"], entry["checkpoint_version"], entry["stages"], entry["in_channels"], entry["dtype"]),
                ("unified_w12_base.onnx", "v8.0.0-w12", 2, 7, "float32"),
            )
            self.assertEqual(json.loads((out / "models.json").read_text()), manifest)

            session = ort.InferenceSession(str(out / "unified_w12_base.onnx"), providers=["CPUExecutionProvider"])
            self.assertEqual(len(session.get_inputs()), 1)
            self.assertEqual(list(session.get_inputs()[0].shape)[1:], [7, PATCH, PATCH])
            zeros = np.zeros((2, 7, PATCH, PATCH), np.float32)
            result = session.run(None, {"input": zeros})[0]
            self.assertEqual(result.shape, (2, 3, PATCH, PATCH))
            self.assertTrue(np.isfinite(result).all())
            verify.assert_called_once()

    def test_a_single_checkpoint_file_is_exported_under_its_app_key_and_merged(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            out.mkdir()
            (out / "models.json").write_text(json.dumps({"unified_w32_base": {"file": "kept.onnx"}}))
            manifest = export_checkpoint(_checkpoint(Path(d), "unified", base_width=12), out, patch_size=PATCH)
            self.assertEqual(manifest["unified_w32_base"], {"file": "kept.onnx"})
            self.assertTrue((out / manifest["unified_w12_base"]["file"]).exists())

    def test_a_checkpoint_of_another_architecture_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            with self.assertRaises(SystemExit) as ctx:
                export_selected(_registry(Path(d)), out, version="v7.1.0", patch_size=PATCH)
            self.assertIn("architecture tag v7", str(ctx.exception))
            self.assertFalse((out / "unified_w18_base.onnx").exists())


class VerifyTilesTest(unittest.TestCase):
    def test_the_verify_batch_holds_7ch_splat_and_clip_signals(self) -> None:
        tiles = verify_tiles(PATCH)
        names = list(tiles)
        mosaic = torch.cat(list(tiles.values()))
        self.assertGreaterEqual(mosaic.shape[0], 2)
        x = make_model_input(mosaic, make_channel_masks(PATCH, PATCH, CFA_REGISTRY["xtrans"]))
        self.assertEqual(tuple(x.shape), (len(tiles), 7, PATCH, PATCH))
        clipped = x[names.index("tile with clipped photosites")]
        self.assertEqual(float(clipped[:3].sum(dim=0).max()), 1.0)
        self.assertGreater(float(clipped[6].min(dim=1).values.max()), 0.9)
        zero = x[names.index("all-zero tile")]
        self.assertEqual((float(zero[:3].abs().max()), float(zero[6].abs().max())), (0.0, 0.0))
        self.assertLess(float(x[names.index("tile")][:3].max()), 0.5)


class WgslFieldTest(unittest.TestCase):
    """Each manifest entry carries the generated WGSL programs, built for the exported tile size."""

    def _export(self, folder: Path) -> tuple[dict, Path]:
        registry = _registry(folder)
        out = folder / "out"
        export_selected(registry, out, version="v8.0.0-w12", patch_size=PATCH)
        return registry, out

    def test_export_adds_wgsl_field(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            _, out = self._export(Path(d))
            manifest = json.loads((out / "models.json").read_text())
            programs = manifest["unified_w12_base"]["wgsl"]["programs"]
            self.assertEqual(set(programs), {"fp32", "fp16"})
            for precision, info in programs.items():
                program = json.loads((out / info["file"]).read_text())
                self.assertEqual(program["io"]["tile"], PATCH)
                self.assertEqual(program["io"]["in_channels"], 7)
                self.assertEqual(program["precision"], precision)
                self.assertTrue((out / info["weights"]["file"]).exists())

    def test_up_to_date_export_refreshes_wgsl_field(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            registry, out = self._export(Path(d))
            manifest_path = out / "models.json"
            manifest = json.loads(manifest_path.read_text())
            expected = manifest["unified_w12_base"]["wgsl"]
            del manifest["unified_w12_base"]["wgsl"]
            manifest_path.write_text(json.dumps(manifest))
            (out / "unified_w12_base.fp16.program.json").unlink()
            with mock.patch.object(export_onnx, "export", wraps=export_onnx.export) as export:
                export_selected(registry, out, version="v8.0.0-w12", patch_size=PATCH)
            export.assert_not_called()
            self.assertEqual(json.loads(manifest_path.read_text())["unified_w12_base"]["wgsl"], expected)
            self.assertTrue((out / "unified_w12_base.fp16.program.json").exists())


class SafeExportTest(unittest.TestCase):
    """A wrong export must not land, and must not hide behind an unchanged checkpoint."""

    def _first_export(self, folder: Path) -> tuple[dict, Path]:
        registry = _registry(folder)
        out = folder / "out"
        export_selected(registry, out, version="v8.0.0-w12", patch_size=PATCH)
        return registry, out

    def test_a_failed_verify_leaves_the_previous_file_and_manifest_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            registry, out = self._first_export(Path(d))
            before = _digests(out)
            registry["unified"]["v8.0.0-w12"]["stable"]["best"]["path"] = _checkpoint(
                Path(d), "unified", base_width=12, version="v8.0.0-w12", seed=1,
            )
            wrong = _checkpoint(Path(d), "unified", base_width=12, version="v8.0.0-w12", seed=2)
            real_export = export_onnx.export
            with mock.patch.object(export_onnx, "export",
                                   side_effect=lambda ckpt, path, *a, **k: real_export(wrong, path, *a, **k)):
                with self.assertRaises(SystemExit) as ctx:
                    export_selected(registry, out, version="v8.0.0-w12", patch_size=PATCH)
            self.assertIn("disagree", str(ctx.exception))
            self.assertEqual(_digests(out), before)

    def test_an_up_to_date_entry_is_verified_before_it_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            registry, out = self._first_export(Path(d))
            onnx_file = out / "unified_w12_base.onnx"
            ckpt = registry["unified"]["v8.0.0-w12"]["stable"]["best"]["path"]
            with mock.patch.object(export_onnx, "verify", wraps=export_onnx.verify) as verify, \
                    mock.patch.object(export_onnx, "export", wraps=export_onnx.export) as export:
                export_selected(registry, out, version="v8.0.0-w12", patch_size=PATCH)
            export.assert_not_called()
            verify.assert_called_once_with(ckpt, str(onnx_file), PATCH)
            export_onnx.export(_checkpoint(Path(d), "unified", base_width=12, version="v8.0.0-w12", seed=1),
                               str(onnx_file), PATCH)
            with self.assertRaises(SystemExit) as ctx:
                export_selected(registry, out, version="v8.0.0-w12", patch_size=PATCH)
            self.assertIn(str(onnx_file), str(ctx.exception))

    def test_an_up_to_date_file_of_another_patch_size_says_how_to_replace_it(self) -> None:
        import onnxruntime as ort

        with tempfile.TemporaryDirectory() as d:
            registry, out = self._first_export(Path(d))
            before = _digests(out)
            with self.assertRaises(SystemExit) as ctx:
                export_selected(registry, out, version="v8.0.0-w12", patch_size=2 * PATCH)
            message = str(ctx.exception)
            for part in (str(out / "unified_w12_base.onnx"), "different patch size", "--force"):
                self.assertIn(part, message)
            self.assertEqual(_digests(out), before)
            export_selected(registry, out, version="v8.0.0-w12", patch_size=2 * PATCH, force=True)
            shape = ort.InferenceSession(str(out / "unified_w12_base.onnx"),
                                         providers=["CPUExecutionProvider"]).get_inputs()[0].shape
            self.assertEqual(list(shape)[1:], [7, 2 * PATCH, 2 * PATCH])

    def test_the_command_line_always_verifies_and_still_accepts_verify(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            ckpt = _checkpoint(Path(d), "unified", base_width=12)
            for extra in ([], ["--verify"]):
                with self.subTest(extra=extra):
                    argv = ["export_onnx.py", "--checkpoint", ckpt, "--output-dir", str(Path(d) / "out"),
                            "--patch-size", str(PATCH), *extra]
                    with mock.patch.object(sys, "argv", argv), \
                            mock.patch.object(export_onnx, "verify", wraps=export_onnx.verify) as verify:
                        export_onnx.main()
                    verify.assert_called_once()


if __name__ == "__main__":
    unittest.main()
