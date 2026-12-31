# Futuristica Roadmap

Last updated: 2026-12-31 (review session: bugs found and direction chosen, no code changed yet)

**Direction:** fix training and export, move model shapes into config, then neural SDFs
exported to ShaderToy. The first SDF target is the Utah teapot.

## 🔄 In Progress

*(nothing)*

## ⏳ Up Next

1. **Commit the April work.** The `lib/trainer.py` refactor, `bin/run-training` and `tests/`
   (29 tests) were never committed.
2. **Fix the SIREN init.** `siren_init()` divides hidden weights by `omega_0=30`, but
   `_make_activation()` runs hidden layers at omega 1.0, so they start 30x too weak. Use 30 in
   every layer (the original SIREN setup).
   - Store omega in `__config__`. Weights without it must load as 1.0 (old behaviour).
   - The GLSL export must use the same omega for hidden layers.
   - Existing meta checkpoints were trained with the old setup and need retraining.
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
5. **SDF:** 3 inputs (x, y, z), 1 output (distance), trained from a mesh. Teapot first, then
   picture -> mesh (TRELLIS) -> SDF -> ShaderToy.

## 🔮 Ideas

- Time as an extra input: animated images or shapes.
- Colour as extra SDF outputs.
- Audio: probably only short, rough clips at these sizes. Not measured.

## Evidence (2026-12-31)

Image test: 256px, 6,000 steps, huber/ycbcr/polar, `coding` 3, PSNR in dB, CPU. 16x4 rows are the
mean of 3 seeds, 32x4 is one seed. Short runs, so long training may narrow the gaps.

| Setup | Weights | lenna | sunflowers |
|---|---|---|---|
| 16x4 current | 1,411 | 26.08 | 19.47 |
| 16x4 from the meta checkpoint | 1,411 | 26.45 | 19.76 |
| 16x4 init rescaled, omega 1 | 1,411 | 26.76 | 19.87 |
| **16x4 omega 30 everywhere** | **1,411** | **29.93** | **21.58** |
| 32x4 current | 4,867 | 28.40 | 20.96 |

SDF test: smooth blend of a torus and a sphere with a box cut out, 8,000 steps, one seed, using the
"init rescaled, omega 1" setup (omega 30 is untested for SDF).

| Net | Weights | Volume overlap (IoU) | Error near surface |
|---|---|---|---|
| 16x1 | 353 | 0.81 | 0.0148 |
| 16x2 | 625 | 0.91 | 0.0058 |
| 16x3 | 897 | 0.94 | 0.0046 |
| 32x2 | 2,273 | 0.94 | 0.0038 |

## Notes

- The pyenv is `futu`. On aid it has the CUDA build of torch from when that box had the 4060, so
  training there silently runs on the CPU. It needs the ROCm build.
- An SDF network runs at every ray step and the result cannot be cached while the camera moves, so
  small matters much more than it does for images.
