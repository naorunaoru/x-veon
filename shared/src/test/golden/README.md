# Golden baseline

`baselines/*.json` hold SHA-256 hashes of the renderer's scene texture, the app's graded readbacks
and its encoded exports for two sample RAWs, produced by the `?golden` route in
`src/dev/golden.ts`. The route is compiled in on the dev server and in builds made with
`XV_GOLDEN=1`; normal builds do not contain it.

## Provenance of the current baseline

### Apple, WGSL fp16 neural demosaic (2026-11-08)

Re-recorded at `274dd51` (`feat/wgsl-demosaic`) on Apple M4 Pro / `metal-3`, because the
neural demosaic now runs the generated WGSL programs instead of onnxruntime-web, at fp16 on a
device with `shader-f16` (the registry's default since `274dd51`). Every run logged fp16 for
both models. The previous Apple file (`cdb95f0`) was moved out of the tree first. Two full
runs of the web WASM route in headless Chrome 156.0.8078.80 (fresh profiles), one in the
Claude desktop app's browser pane (Chromium 152.0.7977.167), and two full isolated native
Electron 44.4.5 runs (Chromium 152.0.7977.130) all returned `RECORDED`, every entry stable.
All five agree on all 30 rendering hashes and on the JPEG-HDR, TIFF and X-T10 AVIF hashes and
byte counts. The Sony AVIF differs between the encoders, and each is stable: WASM writes
4334320 bytes in both browsers, native 4334326 in both Electron runs. This is accepted:
native rav1e with its assembly (kept on 2026-10-05) is not byte-identical to WASM rav1e by
design, the encoder sources are unchanged since `cdb95f0`, and `nativeExports` records the
native value. Against the `cdb95f0` file only the two `neural-net:S` entries, the six exports of
the neural result and the two `nativeExports` AVIF values changed; all eight
traditional-method entries are byte-identical. Two Electron attempts stalled at the
pre-existing 240 s step timeout (DHT and bilinear on the X-T10) and are kept as errors; the
second recording ran with `--disable-backgrounding-occluded-windows
--disable-renderer-backgrounding --disable-background-timer-throttling`. Checks against the
new file pass 16/16 in Chrome and in Electron. Evidence (the reports, logs and the previous
file) is retained outside the checkout in
`~/Developer/docs/superpowers/evidence/wgsl-demosaic/golden/`. The Windows file is untouched
and still predates v7.1.0.

### Apple, S model v7.1.0 (2026-10-24)

Re-recorded at `cdb95f0` (develop with the library column M1–M3) on Apple M4 Pro /
`metal-3`, macOS 27.0.1, because the S models shipped in `f068d29` (v7.1.0: FFT
magnitude term, no noise augmentation) changed the neural-net output. The previous
Apple file (`52a91f4`) was moved out of the tree first. Two full runs of the web
WASM route in the Claude desktop app's browser pane (Chromium 152.0.7977.167) and
two full isolated native Electron 44.4.5 runs all returned `RECORDED`, every entry
stable, and agree on all 30 rendering hashes and all six export hashes and byte
counts; the native and WASM AVIF bytes agree again, and `nativeExports` keeps its
explicit values. Against the `52a91f4` file only the two `neural-net:S` entries and
the six exports of the neural result changed; all eight traditional-method entries
are byte-identical. The user asked for the re-record and push on 2026-10-24.
Evidence (the four reports and the previous file) is retained outside the checkout
in `~/Developer/docs/superpowers/evidence/golden-v7.1.0/`. The Windows file is
untouched and still predates v7.1.0.

### Windows AVIF color correction (2026-10-08)

Re-recorded on NVIDIA Blackwell in Chrome 154.0.8037.98 from `fd1e68e`
with the AVIF color correction in the working tree. The encoder now writes
full-range BT.2020 YCbCr 4:4:4 with HLG and matching container color metadata.
The previous identity-matrix HDR exports produced green/magenta colors in
the Windows HEIF decoder. A Windows decoder regression fails with the old
encoder and passes with the correction.

With the previous Windows baseline removed, two full Chrome runs in separate
profiles returned `RECORDED` and agreed on all 30 rendering hashes and all six
export hashes and byte counts. Only the two AVIF exports changed from the old
baseline. The corrected native Electron report matches all six exports too;
the comparison helper passes all 16 cases for each of these three reports.
The user authorized the corrected baseline on October 8. Evidence is retained
outside the checkout in `m4-avif-color-fix/baseline-recording/`: `chrome-1.json`,
`chrome-2.json`, `comparison.json`, and `previous-nvidia-blackwell.json`.
The recorded commit identifies the base; it does not include the uncommitted
color correction. The Apple baseline was left unchanged during Windows
validation; subsequent Apple validation is recorded below.

### Windows NVIDIA Blackwell (2026-10-01)

Recorded on an RTX 5080, driver 32.0.16.1714, Windows 11 build 26300, Chrome
154.0.8037.58 at `6bae195`. Two full HDR-enabled Chrome runs agreed on all 30
scene/graded/dark hashes and all six export hashes and byte lengths. The user
explicitly approved this baseline on October 1. Evidence is preserved in the
Windows spike reports `windows-chrome-hdr-full-1.json` and
`windows-chrome-hdr-full-2.json`. The Apple baseline is unchanged.

### Apple AVIF color correction (2026-10-08)

Recorded at `52a91f4` on Apple M4 Pro / `metal-3`, macOS 27.0.1, Chrome
154.0.8037.98 and Electron 44.4.5. The full-range BT.2020 YCbCr / HLG
correction described above changes only the two AVIF exports. Two full Chrome
recordings and two completed isolated native Electron recordings agree on all
30 rendering hashes and all six export hashes and byte counts within each
runtime. The native and WASM AVIF bytes now also agree; both `exports` and
`nativeExports` retain explicit approved values. Rendering, JPEG-HDR and TIFF
values are unchanged. The author approved these Apple AVIF values on October 8.

The corrected synthetic AVIF passes macOS CoreImage/ImageIO float decoding
checks for neutral grays, monotonic levels and primary dominance. Both real-photo
native AVIFs decode with full-range 10-bit YUV444 and CICP 9/18/9 metadata.
The normal packaged app passes archive validation and RAW/edit/export smoke.
These checks do not establish absolute HDR luminance calibration.

The first Electron attempt hit the pre-existing intermittent renderer-completion
timeout; it is retained as an error, not a pass. One unchanged-build diagnostic
rerun completed, followed by the second matching recording. Evidence and the
exact approval values are retained in `.m4-evidence/avif-macos-52a91f4/`, including
`REVIEW.md`, the four completed reports, `comparison.json`, decoder checks and
`electron-attempt1-timeout.json`. Final comparison passes reported there use the
captured reports; fresh checks against the committed baseline are recorded
separately. The native/WASM byte agreement is specific to this recorded build
and CPU path, not a universal guarantee for other encoder versions or CPUs.

### Apple Metal

Re-recorded 2026-09-27 on Apple `metal-3` in Chrome 153, at `develop` `1c24dc6`, before the repository moved into `shared/` + `web/` (desktop M0). Two full runs agreed on every scene, graded-readback and export hash. The whole file was regenerated, so it supersedes the stale graded and export hashes described in the sections below. Against the 2026-09-04 baseline, the scene hashes changed for both neural-net runs and for every X-Trans run, which fits `88dd3f7` (no black first row/column in neural-net output) and `7780116` (black and white levels by CFA colour); the four Bayer traditional runs are unchanged.

## Earlier baseline (2026-09-04)

Recorded 2026-09-04 on Apple `metal-3` at commit `5b064b4`, which is the pre-consolidation tree
(`develop` at `3ecf71e`) plus the golden harness (`6e5b215`) plus the deterministic chroma
reduction (`2593aa0` on the feature branch is the cherry-pick of that fix). `5b064b4` is on no
branch; rebuild the baseline tree with:

```bash
git checkout 6e5b215 && git cherry-pick 2593aa0
```

2026-09-04: `scene` hashes recorded from Plan A commit `526aab3` plus readback instrumentation,
before the Plan B production refactor. Existing display/displayDark hashes matched and were left
untouched. Scene equality covers Plan B; it does not retroactively prove scene equality across
Plan A.

Hashes are adapter-specific. A mismatch on another GPU is expected; a mismatch on the recording
adapter is a defect to explain, never a tolerance to widen.

## OpenDRT correction, 2026-09-05

The OpenDRT conformance fixes intentionally change graded readbacks and encoded
exports (hue remainder semantics, achromatic handling, and P3-limited Rec.2020
processing). The hashes below remain the historical pre-fix baseline; they have
not been regenerated because `public/samples/` is absent from this checkout.
Scene texture hashes should remain unchanged. Re-record the graded/export hashes
with the two required RAW samples using the procedure below before treating this
browser suite as a current rendering baseline. Do not widen comparisons to hide
the intended changes. The standalone `tests/opendrt/check_shader.py` checks the
corrected shader against the complete CTL reference without those RAW samples.

## Export precision, 2026-09-25

Exports now always render to `rgba32float`. They previously used `rgba16float` whenever the
device lacked `float32-blendable`, which the ONNX Runtime device used then never requested, so the
recorded export hashes (already stale above) will not match either. Re-record together.

## Host routing

Golden exports use the shared export service and `host.exporter`, including the real web WASM encoder. The web entry disables download delivery for a compiled-in golden route; the harness hashes the returned bytes without saving files into Downloads. The baseline and its adapter-specific comparison rules are unchanged by M1.

## Running

```bash
npm run build:wasm
XV_GOLDEN=1 XV_CHANNEL=dev npm run build --workspace web
XV_CHANNEL=dev npm run preview --workspace web -- --port 4190
```

Then open `http://localhost:4190/?golden` (quick: neural S plus one traditional method per
sample, two runs, no exports) or `http://localhost:4190/?golden=full` (every applicable method
once, plus Ultra HDR JPEG, AVIF and TIFF exports of the neural S result). The page title ends
in the overall status; the report is printed at the bottom of the page and stored in
`window.__golden` as `{ status, results, report, expected }`.

Samples live in the gitignored `shared/public/samples/` with a `manifest.json` that must match the
contract in `shared/src/dev/golden-contract.ts` exactly:

```json
{ "samples": [
  { "file": "DSCF3332.RAF", "cfa": "xtrans", "traditional": "dht" },
  { "file": "sony_a6400_21.arw", "cfa": "bayer", "traditional": "ahd" }
] }
```

## Recording a new baseline

For a new GPU adapter, run Chrome's full route twice without adding a baseline first. Both
reports must be `RECORDED`, every entry stable, and all scene/display/displayDark hashes
and export bytes/sha256 identical across the two runs. Obtain the user's sign-off before
committing `baselines/<adapter-label>.json`. Keep the other adapters' files. A deliberate
output change on an existing adapter needs the same two-run comparison and sign-off;
move only that adapter's existing file outside the source tree while recording.

Copy `adapter`, `commit`, `recordedAt`, and the hash fields into the baseline. Exclude
`elapsedMs` and `runs`, which vary. Record the reason and provenance here.

## Adapter selection and desktop spike

The loader selects exactly one baseline by the pipeline device's `adapter.vendor` and
`adapter.architecture`; filenames are labels only. An unknown adapter is an error. A
missing baseline gives `NEW`/`RECORDED`, never `PASS`. Multiple matching baselines are an
error. There is no fallback to the Mac baseline. If two physical devices collide on this
identity pair, extend the report and selection identity before adding the second baseline.

The original Apple baseline moved unchanged to `baselines/apple-metal-3.json` in M2.
Its provenance above still applies. Windows recording must use the same physical GPU as
Electron, with driver and runtime versions saved alongside the reports.

`?golden=render` runs all ten processing cases once and checks exact scene, graded and
dark-graded hashes. It does not exercise exports. Electron defaults to `?golden=full`, with all six exports
through the native encoder. Use `--golden-mode=render` for the old render-only route.
`--golden-mode=bench` is reserved for the Task 10 benchmark workflow. `?golden=full` continues to
require all ten cases and all six exports. Missing expected cases fail in either mode.
See `README.md` and `desktop/scripts/` for built Electron commands. Acceptance and cross-machine evidence live in the M2 plan and handoff.

Run the native Electron gate on macOS with an isolated profile:

```bash
npm run build:native --workspace desktop
XV_GOLDEN=1 npm run build --workspace desktop
npx electron desktop --golden-report="$PWD/.m3-evidence/task9-electron-golden.json" --user-data-dir="$(mktemp -d)"
```

Main creates `<report>.exports` for fixed native destinations. The harness compares the
worker's SHA-256 and byte receipts against the unchanged adapter baseline.

## Native AVIF on Apple Metal (2026-10-05)

With embedded commit `738721f` plus the Task 9 changes later committed as
`cf3e174` and `393d689`, two isolated full Electron 44.4.5 runs on the Apple M4 Pro
agreed on all render hashes and native export hashes and byte counts. The author
approved the two AVIF values on 2026-10-05 and chose to keep rav1e 0.7.1's NEON
assembly. They are recorded separately in `nativeExports`; native Ultra HDR JPEG
and TIFF still use `exports`, and web WASM reports always use `exports`.

The decoded comparison measured 55.595 dB PSNR against the source for both files,
with about 7% of samples differing by at most 21 of 1023 codes. Native AVIF hashes
depend on the CPU assembly path as well as the GPU adapter. An external Claude
review also passed the full golden gate at committed `f134b8c`.

## 26 MP AVIF benchmark

Build both golden targets at the same commit, with the approved ignored
`samples/bench-26mp.RAF` copy. Open `?golden=bench&report=bench-web` in an isolated
Chrome profile, then run Electron with `--golden-mode=bench` and an isolated
profile. Each processes neural-net model S with the default look and exports
quality 95 AVIF once to warm up, then three measured times. `encodeMs` is the
host timing; `totalMs` ends at blob ready on web and file written on desktop.

```bash
node desktop/scripts/bench-compare.mjs web.json desktop.json comparison.json
```

The comparison accepts direct web reports and desktop terminal wrappers. It
requires matching sample, commit and dimensions, valid measured timings and
medians, and identical hashes within each build. Native and WASM hashes are
recorded independently because CPU assembly changes native AVIF bytes. Only
median encode speed gates at 8×; total speed is recorded. A valid result below
8× stops the task without encoder tuning or another attempt for a pass.
