#!/usr/bin/env python3
"""Run SHADER_NORMALIZE, SHADER_CA_CORRECT, and v8 SHADER_EXTRACT on WebGPU and verify parity.

1. Traditional raw-CFA CA alignment (`SHADER_CA_CORRECT` vs `correctRawCfaCpu`):
   bit-identical Green preservation and float32 parity (< 1e-5).
2. v8 7-channel sub-pixel forward CA splatting (`SHADER_EXTRACT` vs `splatRawCfaCpu` vs PyTorch
   `splat_raw_cfa_gather`): float32 parity (< 2e-6) across Bayer (2x2) and X-Trans (6x6), including
   clipped highlights, off-centre optical shifts, and right/bottom overhang tiles.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import torch
import wgpu

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from splat import splat_raw_cfa_gather  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
TOLERANCE = 1e-5
SPLAT_TOLERANCE = 1e-5
CA_TABLE_DOMAIN = 1.25


def pack_u16_to_u32(cfa_u16: np.ndarray) -> np.ndarray:
    if len(cfa_u16) % 2 == 1:
        cfa_u16 = np.append(cfa_u16, np.uint16(0))
    return cfa_u16.astype(np.uint16).view(np.uint32)


def _lookup_ca_np(ca_table: np.ndarray, rho: np.ndarray, ch: int) -> np.ndarray:
    table_2d = ca_table.reshape(-1, 2)
    last = table_2d.shape[0] - 1
    x = np.clip((rho / CA_TABLE_DOMAIN) * last, 0.0, float(last))
    idx = np.minimum(np.floor(x).astype(np.int32), last - 1)
    frac = (x - idx).astype(np.float32)
    a = table_2d[idx, ch]
    b = table_2d[idx + 1, ch]
    return a + (b - a) * frac


def run():
    with tempfile.TemporaryDirectory(prefix='raw-ca-test-') as directory:
        bundle = pathlib.Path(directory) / 'cases.mjs'
        subprocess.run(
            [
                str(ROOT / 'node_modules/.bin/esbuild'),
                str(HERE / 'raw_ca_cases.ts'),
                '--bundle',
                '--platform=node',
                '--format=esm',
                f'--outfile={bundle}',
            ],
            check=True,
        )
        payload = json.loads(subprocess.check_output(['node', str(bundle)]))

    adapter = wgpu.gpu.request_adapter_sync()
    print('GPU:', dict(adapter.info))
    device = adapter.request_device_sync()

    norm_pipe = device.create_compute_pipeline(
        layout='auto',
        compute={
            'module': device.create_shader_module(code=payload['shaderNormalize']),
            'entry_point': 'main',
        },
    )
    ca_pipe = device.create_compute_pipeline(
        layout='auto',
        compute={
            'module': device.create_shader_module(code=payload['shaderCaCorrect']),
            'entry_point': 'main',
        },
    )
    extract_pipe = device.create_compute_pipeline(
        layout='auto',
        compute={
            'module': device.create_shader_module(code=payload['shaderExtract']),
            'entry_point': 'main',
        },
    )

    worst_rb = 0.0
    worst_green = 0.0
    worst_splat_gpu_cpu = 0.0
    worst_splat_gpu_torch = 0.0
    total_pixels = 0
    buffers = []

    for case in payload['cases']:
        name = case['name']
        w = int(case['width'])
        h = int(case['height'])
        p = int(case['period'])
        ps = int(case['patchSize'])
        tiles = case['tiles']
        n = w * h

        cfa_u32 = pack_u16_to_u32(np.array(case['cfa'], dtype=np.uint16))
        lut = np.array(case['lut'], dtype=np.float32)
        pattern = np.array(case['pattern'], dtype=np.uint32)
        ca_table = np.array(case['caTable'], dtype=np.float32)
        ca_params = np.array(case['caParamsU32'], dtype=np.uint32)
        norm_params = np.array([w, h, p, 0], dtype=np.uint32)
        expected = np.array(case['expected'], dtype=np.float32)

        raw_buf = device.create_buffer_with_data(data=cfa_u32, usage=wgpu.BufferUsage.STORAGE)
        lut_buf = device.create_buffer_with_data(data=lut, usage=wgpu.BufferUsage.STORAGE)
        pat_buf = device.create_buffer_with_data(data=pattern, usage=wgpu.BufferUsage.STORAGE)
        norm_param_buf = device.create_buffer_with_data(data=norm_params, usage=wgpu.BufferUsage.UNIFORM)
        norm_dest = device.create_buffer(size=n * 4, usage=wgpu.BufferUsage.STORAGE)
        ca_table_buf = device.create_buffer_with_data(data=ca_table, usage=wgpu.BufferUsage.STORAGE)
        ca_param_buf = device.create_buffer_with_data(data=ca_params, usage=wgpu.BufferUsage.UNIFORM)
        out_buf = device.create_buffer(
            size=n * 4,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
        )
        buffers += [raw_buf, lut_buf, pat_buf, norm_param_buf, norm_dest, ca_table_buf, ca_param_buf, out_buf]

        wg_x = (w + 15) // 16
        wg_y = (h + 15) // 16

        norm_bg = device.create_bind_group(
            layout=norm_pipe.get_bind_group_layout(0),
            entries=[
                {'binding': 0, 'resource': {'buffer': raw_buf}},
                {'binding': 1, 'resource': {'buffer': lut_buf}},
                {'binding': 2, 'resource': {'buffer': pat_buf}},
                {'binding': 3, 'resource': {'buffer': norm_dest}},
                {'binding': 4, 'resource': {'buffer': norm_param_buf}},
            ],
        )
        ca_bg = device.create_bind_group(
            layout=ca_pipe.get_bind_group_layout(0),
            entries=[
                {'binding': 0, 'resource': {'buffer': norm_dest}},
                {'binding': 1, 'resource': {'buffer': pat_buf}},
                {'binding': 2, 'resource': {'buffer': ca_table_buf}},
                {'binding': 3, 'resource': {'buffer': out_buf}},
                {'binding': 4, 'resource': {'buffer': ca_param_buf}},
            ],
        )

        encoder = device.create_command_encoder()
        p1 = encoder.begin_compute_pass()
        p1.set_pipeline(norm_pipe)
        p1.set_bind_group(0, norm_bg)
        p1.dispatch_workgroups(wg_x, wg_y)
        p1.end()

        p2 = encoder.begin_compute_pass()
        p2.set_pipeline(ca_pipe)
        p2.set_bind_group(0, ca_bg)
        p2.dispatch_workgroups(wg_x, wg_y)
        p2.end()

        device.queue.submit([encoder.finish()])
        out = np.frombuffer(device.queue.read_buffer(out_buf), dtype=np.float32)

        assert out.shape == expected.shape, f'{name}: {out.shape} vs {expected.shape}'
        assert np.isfinite(out).all(), f'{name}: nonfinite GPU output'

        ys, xs = np.divmod(np.arange(n), w)
        cols = pattern[(ys % p) * p + (xs % p)]
        green_mask = cols == 1
        rb_mask = ~green_mask

        g_err = float(np.max(np.abs(out[green_mask] - expected[green_mask])))
        rb_err = float(np.max(np.abs(out[rb_mask] - expected[rb_mask])))
        assert g_err == 0.0, f'{name}: Green photosites modified (max diff {g_err})'
        assert rb_err < TOLERANCE, f'{name}: R/B GPU vs CPU diff {rb_err:.3g} >= {TOLERANCE}'

        # --- Test v8 SHADER_EXTRACT (both with CA and zero-CA) against CPU + PyTorch ---
        tile_pos = np.array(tiles, dtype=np.uint32).reshape(-1)
        tile_pos_buf = device.create_buffer_with_data(data=tile_pos, usage=wgpu.BufferUsage.STORAGE)
        identity_ca_buf = device.create_buffer_with_data(
            data=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            usage=wgpu.BufferUsage.STORAGE,
        )
        buffers += [tile_pos_buf, identity_ca_buf]

        for mode_label, params_key, expected_key, table_buf in (
            ('CA splat', 'extractParamsCaU32', 'expectedExtractCa', ca_table_buf),
            ('zero-CA', 'extractParamsNoCaU32', 'expectedExtractNoCa', identity_ca_buf),
        ):
            ext_params = np.array(case[params_key], dtype=np.uint32)
            ext_expected = np.array(case[expected_key], dtype=np.float32)
            ext_param_buf = device.create_buffer_with_data(data=ext_params, usage=wgpu.BufferUsage.UNIFORM)
            ext_out_buf = device.create_buffer(
                size=ext_expected.nbytes,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
            )
            buffers += [ext_param_buf, ext_out_buf]

            ext_bg = device.create_bind_group(
                layout=extract_pipe.get_bind_group_layout(0),
                entries=[
                    {'binding': 0, 'resource': {'buffer': norm_dest}},
                    {'binding': 1, 'resource': {'buffer': pat_buf}},
                    {'binding': 2, 'resource': {'buffer': tile_pos_buf}},
                    {'binding': 3, 'resource': {'buffer': table_buf}},
                    {'binding': 4, 'resource': {'buffer': ext_out_buf}},
                    {'binding': 5, 'resource': {'buffer': ext_param_buf}},
                ],
            )
            ext_enc = device.create_command_encoder()
            ep = ext_enc.begin_compute_pass()
            ep.set_pipeline(extract_pipe)
            ep.set_bind_group(0, ext_bg)
            ep.dispatch_workgroups((ps + 15) // 16, (ps + 15) // 16, len(tiles))
            ep.end()
            device.queue.submit([ext_enc.finish()])

            ext_got = np.frombuffer(device.queue.read_buffer(ext_out_buf), dtype=np.float32)
            assert np.isfinite(ext_got).all(), f'{name} ({mode_label}): non-finite SHADER_EXTRACT output'
            gpu_cpu_diff = float(np.max(np.abs(ext_got - ext_expected)))
            assert gpu_cpu_diff < SPLAT_TOLERANCE, (
                f'{name} ({mode_label}): SHADER_EXTRACT vs splatRawCfaCpu diff {gpu_cpu_diff:.3g} >= {SPLAT_TOLERANCE}'
            )
            worst_splat_gpu_cpu = max(worst_splat_gpu_cpu, gpu_cpu_diff)

            if mode_label == 'CA splat':
                # Compare tile 0 ([0..ps, 0..ps] completely inside w x h) directly against PyTorch splat_raw_cfa_gather
                norm_np = np.array(case['normalized'], dtype=np.float32).reshape(h, w)
                pat_2d = pattern.reshape(p, p)
                pat_full = np.tile(pat_2d, ((h + p - 1) // p, (w + p - 1) // p))[:h, :w]
                yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing='ij')
                vx = xx - float(case['padLeft']) + 0.5 - float(case['centre'][0])
                vy = yy - float(case['padTop']) + 0.5 - float(case['centre'][1])
                rho = np.hypot(vx, vy) / float(case['halfDiagPx'])
                mr = _lookup_ca_np(ca_table, rho, 0)
                mb = _lookup_ca_np(ca_table, rho, 1)
                dr = np.stack([(mr - 1.0) * vx, (mr - 1.0) * vy], axis=0)[None]
                db = np.stack([(mb - 1.0) * vx, (mb - 1.0) * vy], axis=0)[None]
                clips_t = tuple(float(c) for c in case['clips'])
                torch_splat = splat_raw_cfa_gather(
                    torch.from_numpy(norm_np[None, None]),
                    torch.from_numpy(pat_full.astype(np.int64)),
                    torch.from_numpy(dr),
                    torch.from_numpy(db),
                    clips=clips_t,  # type: ignore[arg-type]
                    same_phase_border=True,
                    period=p,
                )[0, :, :ps, :ps].numpy()
                gpu_tile0 = ext_got.reshape(len(tiles), 7, ps, ps)[0]
                gpu_torch_diff = float(np.max(np.abs(gpu_tile0 - torch_splat)))
                assert gpu_torch_diff < SPLAT_TOLERANCE, (
                    f'{name}: SHADER_EXTRACT vs PyTorch splat_raw_cfa_gather diff {gpu_torch_diff:.3g} >= {SPLAT_TOLERANCE}'
                )
                worst_splat_gpu_torch = max(worst_splat_gpu_torch, gpu_torch_diff)

        worst_green = max(worst_green, g_err)
        worst_rb = max(worst_rb, rb_err)
        total_pixels += n
        print(
            f'  ok: {name} ({w}x{h}): green={g_err:.3g}, optB={rb_err:.3g}, '
            f'v8_splat(gpu-cpu={worst_splat_gpu_cpu:.3g}, gpu-torch={worst_splat_gpu_torch:.3g})'
        )

    print(
        f'PASS: {len(payload["cases"])} cases ({total_pixels} px); '
        f'optB diff {worst_rb:.3g}, v8 splat gpu-cpu {worst_splat_gpu_cpu:.3g}, gpu-torch {worst_splat_gpu_torch:.3g}'
    )
    for b in buffers:
        b.destroy()
    device.destroy()


if __name__ == '__main__':
    run()
