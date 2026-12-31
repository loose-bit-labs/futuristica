# Futuristica Roadmap

Last updated: 2026-12-31 (design experiments and live demo added)

**Direction:** fix training and export, move model shapes into config, then neural SDFs
exported to ShaderToy. The first SDF target is the Utah teapot.

## ✅ Completed

- April trainer refactor and its 29 tests committed.
- First design comparison, and a neural SDF of the teapot: `dox/experiments.md`.
- Live demo in `demo/`, with GLSL export for the experiment networks.
- `--learning_rate`, `--omega` and `--skip` in the trainer, meta-trainer and GLSL export. Omega 30 + skip is
  the default; older checkpoints need `--omega 1 --no-skip`.
- `demo/compare.html`: what each setting does to the picture.
- Export uses the settings saved in the weights, writes numbers like `10.5` correctly, refuses `tanh`,
  and is tested against the Python model.

## 🔄 In Progress

*(nothing)*

## ⏳ Up Next

1. **Model shapes as config**, saved inside the weights, for example:

   ```json
   { "inputs": 2, "encoding": {"mapping": "polar", "bands": 3},
     "hidden": [16, 16, 16, 16, 16], "activation": "sine", "omega": 30, "outputs": 3 }
   ```

   - One exporter for any width that is a multiple of 4, replacing the separate 16 and 32 code.
   - Reject unsupported shapes loudly. Today other widths and `coding` values other than 3 can
     export wrong without a warning.
2. **SDF in the real trainer:** 3 inputs, 1 output, trained from a mesh. The teapot already works in
   `experiments/`. Then picture -> mesh (TRELLIS) -> SDF -> ShaderToy.
3. **Render in chunks**, so images above 724x724 come out right on AMD (see the GPU trap in
   `dox/experiments.md`).

4. **Meta-train checkpoints for omega 30 + skip** (`bin/run-meta-train-grid`), and check they beat a random
   start. The old ones did not.

## 🔮 Ideas

- Time as an extra input: animated images or shapes.
- Colour as extra SDF outputs.
- Audio: probably only short, rough clips at these sizes. Not measured.

## Notes

- The pyenv is `futu`. On aid it has the ROCm build of torch (2.14.1+rocm7.2) and uses the GPU.
- An SDF network runs at every ray step, so small matters more than it does for images. The shape does not
  depend on the camera, so it could be baked once into a ShaderToy cubemap buffer (room for about 180^3
  values) and raymarched from there, at the cost of some sharp detail.
