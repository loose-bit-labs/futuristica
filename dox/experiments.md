# Network design experiments

Every design here can be written as GLSL. Run them with `experiments/designs.py`; the raw numbers are in
`experiments/results/*.json`. `experiments/demo.py` turns the winners into the page in `demo/`.

## Round 1, 2026-12-31

**In short**

1. **More weights beat cleverer layers.** 1,411 to 4,867 weights gained about 3.2 dB on images. No design
   change at a fixed size gained more than 0.3 dB over the original once both had trained long enough.
2. **Skip connections are the best free change.** Top or close to it in every test, with some of the most
   repeatable results, no extra weights and one extra add per `vec4` in the shader.
3. **The learning rate matters more than expected.** The trainer uses 0.001, too low for the original design.
4. **`omega` 30 in every layer trains faster, but is not better at pictures in the end.** It does help
   distance fields at the learning rates the trainer would use.
5. **SDFs work.** 897 weights match 98% of the Utah teapot's volume, 3,329 match 98.9%.

### The designs

| Name | Layer |
|---|---|
| current | `sin(M*h + b)`, first layer `sin(30*x)`. The default in `lib/model.py` |
| omega30 | `sin(30*(M*h + b))` in every layer, as in the SIREN paper |
| skip | omega30, plus the layer's input: `sin(...) + h` |
| learned | omega30, with a trained frequency per neuron. Multiplies into the weights on export |
| finer | `sin(30*(abs(x) + 1)*x)` |
| multiply | `(M*h + b) * sin(A*p + c)`, where `p` is the position |
| blocks | Each `vec4` reads one shuffled `vec4`, so a layer is a few `mat4`s. Wider and deeper for the same weights |
| skip-large | skip, 32 wide |

### Setup

- **Images:** three at 256x256 (lenna, sunflowers, city), polar encoding, coding 3, YCbCr, squared error.
  Score is PSNR in dB on the RGB image.
- **SDF:** the teapot (`experiments/teapot.obj`) and a made-up blob, three inputs, no encoding, first
  frequency 10. Score is IoU: shared volume divided by combined volume, 1 is perfect.
- Three seeds each. **Every design tried learning rates 0.001, 0.003, 0.01 and 0.03 and is shown at its
  best one**, so no design is held back by a rate that suits another. Cosine decay, Adam.
- The 6,000-step runs used torch 2.9.1+rocm6.3 (skip-large: 2.14.1+rocm7.2), the 24,000-step runs 2.14.1+rocm7.2.
- Scored on the CPU even when trained on the GPU (see "GPU trap" below).

### Images, PSNR in dB (mean of three images)

| Design | Weights | 6,000 steps | 24,000 steps |
|---|---|---|---|
| current | 1,411 | 22.87 | 23.54 |
| omega30 | 1,411 | 23.25 | 23.39 |
| **skip** | 1,411 | **23.36** | **23.68** |
| blocks | 1,443 | 23.36 | 23.59 |
| multiply | 1,603 | 23.33 | |
| skip+learned | 1,411 | 23.24 | |
| learned | 1,411 | 23.17 | |
| blocks+skip+learned | 1,443 | 23.06 | |
| blocks+skip | 1,443 | 23.02 | |
| finer | 1,411 | 22.75 | |
| skip+finer | 1,411 | 22.32 | |
| **skip-large** | 4,867 | | **26.84** |

Seeds of one design differ by up to 1.2 dB on one image, so treat gaps below about 0.3 dB as a tie.

### Distance fields, IoU

| Design | Weights | Teapot, 6,000 | Teapot, 24,000 | Blob, 24,000 |
|---|---|---|---|---|
| current | 897 | 0.961 | 0.978 | 0.987 |
| omega30 | 897 | 0.975 | 0.979 | 0.991 |
| **skip** | 897 | 0.978 | **0.980** | 0.991 |
| blocks | 961 | 0.977 | 0.979 | 0.986 |
| skip+finer | 897 | 0.979 | | |
| blocks+skip+learned | 961 | 0.979 | | |
| skip+learned | 897 | 0.978 | | |
| blocks+skip | 961 | 0.978 | | |
| finer | 897 | 0.977 | | |
| learned | 897 | 0.975 | | |
| multiply | 1,089 | 0.965 | | |
| **skip-large** | 3,329 | 0.988 | **0.989** | 0.997 |

### Learning rate

`lib/trainer.py` always used 0.001 at the time. Mean image PSNR at each rate:

| Design, steps | 0.001 | 0.003 | 0.01 | 0.03 |
|---|---|---|---|---|
| current, 6,000 | 20.65 | 22.00 | 22.87 | 20.70 |
| omega30, 6,000 | 23.16 | 23.25 | fails | fails |
| current, 24,000 | 22.79 | 23.54 | 23.50 | 19.25 |
| omega30, 24,000 | 23.39 | 23.38 | fails | fails |

So at today's rate the original design is 2.5 dB behind on short runs and 0.6 dB behind on long ones, and
0.003 closes the gap on long runs without touching the model. "Fails" means training blew up; every
omega 30 design does that at 0.01 and above except multiply, and skip-large already does at 0.003 on images.

### A correction

An earlier test the same day credited `omega` 30 with 2 to 4 dB and called the original setup a bug. That
test ran only at 0.001 for 6,000 steps, which is the case where the original setup looks worst.

## In the real trainer, 2026-12-31

`--omega`, `--skip` and `--learning_rate` are options of `bin/futuristica`. The defaults are omega 30, skip on
and 0.001. Older checkpoints need `--omega 1 --no-skip`, where 0.003 is the better rate. Checked at 512x512 for 15,000 steps, one seed, PSNR in dB:

| Network, loss | Settings | sunflowers | lenna |
|---|---|---|---|
| 16x4, l1 | old: rate 0.001 | 19.02 | |
| 16x4, l1 | old, rate 0.003 | 19.78 | |
| 16x4, l1 | omega 30 + skip, rate 0.003 | 20.13 | |
| 32x4, l1 | old, rate 0.003 | 21.50 | |
| 32x4, l1 | omega 30 + skip, rate 0.003 | 22.31 | |
| 32x4, l1 | omega 30 + skip, rate 0.001 | 21.97 | |
| 32x4, huber | omega 30 + skip, rate 0.001 | 22.19 | |
| 32x4, huber | meta checkpoint, rate 0.001 | 20.85 | 29.74 |
| 32x4, huber | meta checkpoint, rate 0.003 | 21.19 | 29.64 |
| **32x4, huber** | **omega 30 + skip, rate 0.003, no checkpoint** | **22.75** | **32.80** |

- At this length, omega 30 + skip from random weights beats the meta checkpoints by 1.6 to 3.2 dB. The
  checkpoints only fit omega 1 without skip; meta-training new ones has not been tried.
- At 4 layers, 0.003 gains omega 30 about 0.4 dB over 0.001 on the 32 wide network. It is still not the
  default, because deeper networks collapse to one flat colour at that rate:

| Omega 30 + skip | lenna, 0.001 | lenna, 0.003 | city, 0.001 |
|---|---|---|---|
| 16x8, l1 | 29.41 | 19.48 (flat) | 17.89 |
| 32x6, l1 | 32.03 | 19.47 (flat) | 20.30 |
| 32x6, huber | 33.79 | 19.61 (flat) | 20.69 |
| 32x8, huber | 35.04 | not run | 21.55 |

`demo/compare.html` shows every setting one at a time on three pictures (`experiments/settings.py`).

### One setting at a time

Mean PSNR of the three pictures in `demo/compare.html`. 16x4, l1, 15,000 steps, one seed. Bold is the default.

| Setting | Results |
|---|---|
| Before and after | old defaults: 20.80, new defaults: **21.54** |
| Omega | 1: 21.02, 10: 21.84, 30: **21.54**, 60: 21.82 |
| Skip connections | off: 21.77, on: **21.54** |
| Learning rate | 0.0003: 21.41, 0.001: **21.54**, 0.003: 21.82, 0.01: failed |
| Width | 8: 19.73, 16: **21.54**, 32: 23.98 |
| Layers | 2: 20.81, 4: **21.54**, 6: 22.31, 8: 22.84 |
| Training time | 5,000: 21.47, 15,000: **21.54**, 45,000: 21.75 |
| Position bands | 1: 21.28, 2: 21.51, 3: **21.54**, 5: 21.98 |
| Position mapping | polar: **21.54**, fourier: 21.64, legacy: 21.64 |
| Colour space | ycbcr: **21.54**, yuv: 21.76, rgb: 21.65 |
| Loss | l1: **21.54**, mse: 22.43, huber: 21.95 |
| Activation | sine: **21.54**, relu: 20.37, tanh: 20.62 |

- Size matters most: 32 wide gains 2.4 dB, 8 layers 1.3 dB.
- `mse` and `huber` score better than the default `l1`. PSNR is itself based on squared error, which favours
  them, so compare the pictures too.
- At this size skip on and off are a tie, as are the mappings and colour spaces. Omega 30 is about 0.5 dB
  ahead of 1; 10, 30 and 60 are close together.

## Export check

GLSL from `demo.py` was run in a browser at 64x64 and compared with PyTorch for every design in the
tables. Worst difference on any pixel: 0.0032 for
images, under one step of 255, and 0.00024 for distances. This covers `experiments/demo.py`.
`tests/test_translate.py` checks `lib/translate.py` the same way.

## GPU trap: wrong answers on AMD above 524,288 rows

On a Radeon AI Pro R9700, `Linear` layers and matrix multiplies **silently return garbage** when the input has
more than 524,288 rows. Seen with torch 2.9.1+rocm6.3 and 2.14.1+rocm7.2; other cards not tested.

- 724x724 pixels in one go is safe, 1024x1024 is not. Normal training batches are far below the limit.
- `generate_image` and `eval_psnr` send the whole image at once, so on that card keep `--size` at 724 or less.
- Splitting the input into chunks avoids it.

## Not tried yet

- Mirror symmetry for the teapot (`abs()` on one axis), or learning a correction to a simple shape.
- Several shapes in one network, chosen or blended by a small code.
- One tiny network per region.
- Running the network once into a ShaderToy cubemap buffer and raymarching that grid.
