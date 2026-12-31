# Futuristica

Train a tiny SIREN neural network to represent an image, then export it as GLSL
for [ShaderToy](https://www.shadertoy.com/view/sflXWr).  
AI/ML/GLSL party up in here.
Older [ShaderToy version](https://www.shadertoy.com/view/w3l3W4). 

![training image](images/lenna.png)

## Live demo

![A teapot drawn by a 3,329-weight network](demo/teapot.png)

Open `demo/index.html` in a browser: a teapot you can turn and a few pictures, all drawn live by the networks,
with buttons to copy each one into ShaderToy. `demo/compare.html` shows what each training setting does to the
picture, next to the original. What we tried and what worked is in
[dox/experiments.md](dox/experiments.md).

## Quick start

```bash
pip install -r requirements.txt
bin/run-training images/lenna.png
```

On an AMD card, install the ROCm build of torch first. Plain `torch` is the NVIDIA build, and
without an NVIDIA card it trains on the CPU:

```bash
pip install --upgrade --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/rocm7.2
```

Output lands in `run/training-TIMESTAMP/`. The latest run is symlinked as `last/`.

## Training examples

| Run      | Final                         | Training                      | Stats                          |
|----------|-------------------------------|-------------------------------|--------------------------------|
| Siren    | ![lF](images/examples/sn.png) | ![lF](images/examples/sn.gif) | loss 0.000669, 40h, 8x16       |
| E16      | ![lF](images/examples/lF.png) | ![lF](images/examples/lF.gif) | loss 0.000383, long run        |
| Encoding | ![l8](images/examples/l8.png) | ![l8](images/examples/l8.gif) | loss 0.003700, 60m, ckp        |
| Raw      | ![b4](images/examples/b4.png) | ![b4](images/examples/b4.gif) | loss 0.006588, encoding:0, 10m |

## Layout

```
bin/              executables — futuristica, translate, trainspotting, run-*
lib/              Python classes (one per file) + based.sh
etc/              local.conf.example — copy to local.conf at repo root to configure
dox/              notes, experiments, architecture
experiments/      network design comparisons, and the exporter for the demo
demo/             live demo page (WebGL 2, no build step)
images/           sample training images
```

## Binaries

| Command                    | What it does                                      |
|----------------------------|---------------------------------------------------|
| `bin/futuristica`          | Train the model                                   |
| `bin/translate`            | Export weights → GLSL for ShaderToy               |
| `bin/run-training`         | Organised training run (timestamped output dir)   |
| `bin/run-grid`             | Parameter sweep across loss/colorspace/mapping    |
| `bin/meta-train`           | Reptile meta-learner — build a warm-start init    |
| `bin/run-meta-train-grid`  | Generate checkpoint grid for common config combos |
| `bin/trainspotting`        | GUI image viewer for watching training (needs X11)|
| `bin/historic-output`      | Build and play a timelapse mp4 of a run           |

## Direct usage

```bash
# train
bin/futuristica --image images/lenna.png --training 30 --weights lenna.npz --no_gui

# export GLSL
bin/translate lenna.npz

# parameter sweep
bin/run-grid images/lenna.png
```

## Local config

Copy `etc/local.conf.example` to `local.conf` at the repo root to set output
directories and per-session training knobs without touching the scripts:

```bash
cp etc/local.conf.example local.conf
```

See `dox/notes.md` for experiments, architecture notes, meta-training results, and SSH/headless tips.
