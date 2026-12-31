# Futuristica Roadmap

Last updated: 2026-12-31 (design experiments and live demo added)

**Direction:** fix training and export, move model shapes into config, then neural SDFs
exported to ShaderToy. The first SDF target is the Utah teapot.

## ✅ Completed

- April trainer refactor and its 29 tests committed.
- First design comparison, and a neural SDF of the teapot: `dox/experiments.md`.
- Live demo in `demo/`, with GLSL export for the experiment networks.

## 🔄 In Progress

*(nothing)*

## ⏳ Up Next

1. **Trainer learning rate.** It is fixed at 0.001, too low for the current design. Make it an option and
   default to 0.003 (+1.4 dB on short runs, +0.7 dB on long ones).
2. **Skip connections and `omega` 30**, as options stored in `__config__`. Weights without them must load as
   they do today. The gain on images is small; for SDFs it is clearer. Existing meta checkpoints only fit the
   old setup.
3. **Fix the export** (`lib/translate.py`):
   - Saved `__config__` is ignored: argparse defaults are never empty, so `fourier`/`rgb`
     models export as `polar`/`ycbcr`.
   - `_f()` mangles numbers whose whole part ends in 0 (`10.5` becomes `1.5`).
   - `tanh` models have no matching GLSL.
4. **Model shapes as config**, saved inside the weights, for example:

   ```json
   { "inputs": 2, "encoding": {"mapping": "polar", "bands": 3},
     "hidden": [16, 16, 16, 16, 16], "activation": "sine", "omega": 30, "outputs": 3 }
   ```

   - One exporter for any width that is a multiple of 4, replacing the separate 16 and 32 code.
   - Reject unsupported shapes loudly. Today other widths and `coding` values other than 3 can
     export wrong without a warning.
   - Test that the GLSL gives the same numbers as the Python model.
5. **SDF in the real trainer:** 3 inputs, 1 output, trained from a mesh. The teapot already works in
   `experiments/`. Then picture -> mesh (TRELLIS) -> SDF -> ShaderToy.
6. **Render in chunks**, so images above 724x724 come out right on AMD (see the GPU trap in
   `dox/experiments.md`).

## 🔮 Ideas

- Time as an extra input: animated images or shapes.
- Colour as extra SDF outputs.
- Audio: probably only short, rough clips at these sizes. Not measured.

## Notes

- The pyenv is `futu`. On aid it has the ROCm build of torch (2.14.1+rocm7.2) and uses the GPU.
- An SDF network runs at every ray step, so small matters more than it does for images. The shape does not
  depend on the camera, so it could be baked once into a ShaderToy cubemap buffer (room for about 180^3
  values) and raymarched from there, at the cost of some sharp detail.
