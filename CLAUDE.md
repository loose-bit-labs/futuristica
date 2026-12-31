# Futuristica — Claude context

Train a tiny SIREN neural network on an image, export it as GLSL for ShaderToy.

## Layout

```
bin/          executables — futuristica, translate, run-training, run-grid, meta-train, run-meta-train-grid
lib/          Python source — trainer.py, translate.py, metatrainer.py, model.py, based.sh
tests/        pytest suite — test_trainer.py, test_translate.py (52 tests)
etc/          local.conf.example
images/       sample training images
experiments/  designs.py (compare network designs), demo.py (write demo/nets.js),
              settings.py (train every settings variation, write demo/compare/), results/*.json
demo/         live demo page; nets.js, the .jpg files and compare/ are generated, do not edit them
dox/          notes.md, experiments.md
run/          timestamped output dirs created by run-training (last/ symlinks latest)
```

## Running things

```bash
# training
bin/run-training images/lenna.png

# GLSL export
bin/translate weights.npz

# parameter sweep
bin/run-grid images/lenna.png

# Reptile meta-training
bin/run-meta-train-grid

# tests
python -m pytest tests/
```

## Architecture

- `lib/model.py` — `Neuralistica`: a simple MLP with SIREN (sine) or ReLU activations
- `lib/trainer.py` — `Futuristica`: training loop, image I/O, PSNR eval, weight export
- `lib/translate.py` — `Translate`: converts `.npz` weights to GLSL (`nn()` function for ShaderToy)
- `lib/metatrainer.py` — `MetaTrainer`: Reptile meta-learner for warm-start weight initialisation

### trainer.py key methods

| Method | Purpose |
|---|---|
| `load_image(path, size=None)` | Load + resize + colorspace-convert + positionally encode → GPU tensors |
| `_init_model()` | `create_model()` + optional checkpoint load |
| `_build_coord_tensor(size)` | Meshgrid → positional encoding → GPU tensor (shared by `generate_image` and `eval_psnr`) |
| `_run_epoch_loop(...)` | Inner training loop, shared by `train_back` and `train_progressive`; returns `(best_model_on_cpu, plateau_hit)` |
| `train_back(coords, colors)` | Standard single-phase training |
| `train_progressive(stages, total_epochs)` | Coarse-to-fine: size/4 → size/2 → full, single continuous optimizer |
| `export_weights(model, path)` | Save `.npz` with weights + `__config__` JSON |
| `load_weights(model, path)` | Load `.npz`, run `check_compat`, optionally add ±0.01 noise |
| `eval_psnr(model)` | Reconstruct image, compute PSNR vs original in RGB — logged as `Eval PSNR: XX.XXdB` |

### Colorspace conventions

All three colorspaces shift chroma channels +0.5 so every channel lands in [0,1] (needed because SIREN output is remapped from [-1,1] to [0,1] via `(pred + 1.0) / 2.0`).

| Colorspace | Forward matrix | Notes |
|---|---|---|
| `ycbcr` | Standard BT.601 | Cb/Cr exactly fill [0,1] with +0.5 shift — lossless round-trip |
| `yuv` | BT.601 YUV | V channel can reach ~1.115 for saturated reds — tiny clip loss |
| `rgb` | identity | No conversion |

The matrices are arranged for `np.dot(data, M)` (rows = input channel contributions).
`translate.py` GLSL decode undoes the shift before the matrix multiply: `color.gb -= 0.5; color = mat3(...) * color;`

### Positional encoding

Output width = `2 + 2 + L*4` (matches `input_size = 2*2 + coding*4` in model creation).

| Mapping | Hint slots (2-3) | Band start |
|---|---|---|
| `polar` | `[sin θ, cos θ]` — direction, no atan2 discontinuity | 0 |
| `fourier` | First Fourier band `sin/cos(π·x)` | 1 |
| `legacy` | Kink-based abs(fract()) terms | 0 |

`translate.py` mirrors this exactly via `_encode()`.

### Checkpoint format (`.npz`)

Reserved keys (prefixed `__`):
- `__config__` — JSON string with `model_size`, `model_count`, `coding`, `mapping`, `colorspace`, `activation`, `omega`, `skip`, `four`, `loss_fn`, `size`
- `__steps__`, `__best_loss__`, `__loss_ema__` — metatrainer accumulation counters

`check_compat()` validates `model_size`, `model_count`, `coding`, `four`, `omega`, `skip` on load (missing `omega`/`skip` mean 1.0 and off, which is how older files were trained) and raises `ValueError` on mismatch.

### Auto-resume

`bin/futuristica` (and `bin/run-training`) auto-loads existing output weights if no `--checkpoint` is given and the weights file already exists. Set `NO_LOAD_NOISE=1` or pass `--no_load_noise` to skip the ±0.01 perturbation applied on checkpoint loads.

## Working rules

These apply to every task unless explicitly overridden. Bias: caution over speed on non-trivial work.

**Rule 1 — Think before coding.** State assumptions explicitly. Ask rather than guess. Push back when a simpler approach exists. Stop when confused.

**Rule 2 — Simplicity first.** Minimum code that solves the problem. Nothing speculative. No abstractions for single-use code.

**Rule 3 — Surgical changes.** Touch only what you must. Don't improve adjacent code. Match existing style. Don't refactor what isn't broken.

**Rule 4 — Goal-driven execution.** Define success criteria. Loop until verified. Strong success criteria let you loop independently.

**Rule 5 — Use the model only for judgment calls.** Use for: classification, drafting, summarization, extraction. Do NOT use for: routing, retries, deterministic transforms. If code can answer, code answers.

**Rule 6 — Token budgets are not advisory.** Per-task: 4,000 tokens. Per-session: 30,000 tokens. If approaching budget, summarize and start fresh. Surface the breach. Do not silently overrun.

**Rule 7 — Surface conflicts, don't average them.** If two patterns contradict, pick one (more recent / more tested). Explain why. Flag the other for cleanup.

**Rule 8 — Read before you write.** Before adding code, read exports, immediate callers, shared utilities. If unsure why existing code is structured a certain way, ask.

**Rule 9 — Tests verify intent, not just behavior.** Tests must encode WHY behavior matters, not just WHAT it does. A test that can't fail when business logic changes is wrong.

**Rule 10 — Checkpoint after every significant step.** Summarize what was done, what's verified, what's left. Don't continue from a state you can't describe back.

**Rule 11 — Match the codebase's conventions, even if you disagree.** Conformance > taste inside the codebase. If you think a convention is harmful, surface it. Don't fork silently.

**Rule 12 — Fail loud.** "Completed" is wrong if anything was skipped silently. "Tests pass" is wrong if any were skipped. Default to surfacing uncertainty, not hiding it.

---

## Commit style

Pass files as explicit positional arguments — not via `git add`:

```bash
git commit lib/trainer.py tests/test_trainer.py -m "message"
```

## Script style

Use long-form flags in shell scripts (`--model_size`, not `-s`). Short flags are fine for interactive use.

## Tests

```bash
python -m pytest tests -q
```

52 tests covering: exported GLSL against the model, `check_compat`, `positional_encoding`, colorspace round-trips, loss function dispatch, weight export/load round-trip, and a smoke training loop. Run them before and after any changes to `lib/`.
