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
| current | `sin(M*h + b)`, first layer `sin(30*x)`. What `lib/model.py` does today |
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

`lib/trainer.py` always uses 0.001. Mean image PSNR at each rate:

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

## Export check

GLSL from `demo.py` was run in a browser at 64x64 and compared with PyTorch for every design in the
tables. Worst difference on any pixel: 0.0032 for
images, under one step of 255, and 0.00024 for distances. This covers `experiments/demo.py`, not
`lib/translate.py`, which still has the bugs listed in ROADMAP.md.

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
