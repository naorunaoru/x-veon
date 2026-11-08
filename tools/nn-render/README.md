# nn-render

Renders full-frame linear neural-demosaic output through the app's real pipeline (the app's decoder
and `neuralNetStrategy`, imported through the `@` alias to `shared/src`) in headless Chrome, so two
builds of the neural net can be compared on the same frames.

    node tools/nn-render/render.mjs --out <dir> [--runs N] [--precision fp32|fp16] <raw files...>

Per input file `<name>` it writes into `<dir>`:

- `<name>.f32`: the visible area, HWC float32 little-endian, linear camera RGB (before white balance and colour matrix);
- `<name>.json`: `{ width, height, file, ms, backend }`. `ms` has one entry per run: wall time of
  `neuralNetStrategy.run` plus `onSubmittedWorkDone`, excluding decode and readback. The output is read back on run 1 only.

`--precision` is passed to the model registry only when given; without it the registry picks fp16
on a device with `shader-f16` and fp32 otherwise. Needs Google Chrome at the default macOS path.
The bundle goes to a temporary directory, Chrome gets a fresh profile each run, and both are removed on exit.
