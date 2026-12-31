#!/usr/bin/env python3
"""
Show what each trainer setting does to the picture: train with the defaults, then again with one
setting changed at a time, and write the pictures for demo/compare.html.

    python experiments/settings.py --work /some/scratch/dir --jobs 4

Finished runs in --work are reused, so it can be stopped and restarted. Every run is bin/futuristica
with the flags listed here. Writes demo/compare/*.webp and demo/compare/runs.js.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
IMAGES = {"lenna": "lenna.png", "sunflowers": "sunflowers.png", "city": "city-2-00024.png"}
STEPS_PER_TRAINING = 5000

# setting, what it does, (label, flags) per version. No flags means the default run.
SETTINGS = [
    ("Before and after", "The trainer's old defaults against the new ones.",
     [("old defaults", "--omega 1 --no-skip"), ("new defaults", "")]),
    ("Omega", "How fast the hidden sine waves wiggle.",
     [("1", "--omega 1"), ("10", "--omega 10"), ("30", ""), ("60", "--omega 60")]),
    ("Skip connections", "Each layer adds to the one before instead of replacing it.",
     [("off", "--no-skip"), ("on", "")]),
    ("Learning rate", "How big each training step is.",
     [("0.0003", "--learning_rate 0.0003"), ("0.001", ""), ("0.003", "--learning_rate 0.003"),
      ("0.01", "--learning_rate 0.01")]),
    ("Width", "Numbers passed between layers. The biggest lever, and the biggest shader.",
     [("8", "--model_size 8"), ("16", ""), ("32", "--model_size 32")]),
    ("Layers", "Hidden layers, one after another.",
     [("2", "--model_count 2"), ("4", ""), ("6", "--model_count 6"), ("8", "--model_count 8")]),
    ("Training time", "Steps of training.",
     [("5,000", "--training 1"), ("15,000", ""), ("45,000", "--training 9")]),
    ("Position bands", "How many wave sizes describe each position before the first layer.",
     [("1", "--coding 1"), ("2", "--coding 2"), ("3", ""), ("5", "--coding 5")]),
    ("Position mapping", "The extra position hint: direction from the centre, waves, or the original version.",
     [("polar", ""), ("fourier", "--mapping fourier"), ("legacy", "--mapping legacy")]),
    ("Colour space", "How colours are split up while training.",
     [("ycbcr", ""), ("yuv", "--colorspace yuv"), ("rgb", "--colorspace rgb")]),
    ("Loss", "How the trainer scores mistakes.",
     [("l1", ""), ("mse", "--loss_fn mse"), ("huber", "--loss_fn huber")]),
    ("Activation", "The curve each layer bends its numbers with.",
     [("sine", ""), ("relu", "--activation relu"), ("tanh", "--activation tanh")]),
]


def slug(image, flags):
    return image + "-" + (re.sub(r"[^a-z0-9.]+", "-", flags.replace("_", "").lower()).strip("-") or "default")


def train(work, image, flags):
    """Run the trainer unless this run is already done. Returns what the page needs to know about it."""
    name = slug(image, flags)
    done = os.path.join(work, name + ".json")
    if os.path.exists(done):
        with open(done) as f:
            return json.load(f)
    training = [] if "--training" in flags else ["--training", "3"]
    weights = os.path.join(work, name + ".npz")
    if os.path.exists(weights):
        os.remove(weights)  # half-finished run: the trainer would resume it
    command = [sys.executable, "-W", "ignore", os.path.join(ROOT, "bin", "futuristica"), "--no_gui",
               "--image", os.path.join(ROOT, "images", IMAGES[image]), "--weights", weights,
               "--generated", os.path.join(work, name + ".png"), *training, *flags.split()]
    with open(os.path.join(work, name + ".log"), "w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, cwd=work)
    with open(os.path.join(work, name + ".log")) as log:
        psnr = float(re.findall(r"Eval PSNR: ([\d.]+)dB", log.read())[-1])
    data = np.load(weights)
    result = {"file": name + ".webp", "psnr": psnr,
              "weights": int(sum(data[k].size for k in data.files if not k.startswith("__")))}
    with open(done, "w") as f:
        json.dump(result, f)
    print(f"{name}: {psnr} dB, {result['weights']} weights", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="where runs are kept")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--images", nargs="*", choices=IMAGES, default=list(IMAGES))
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    out = os.path.join(ROOT, "demo", "compare")
    os.makedirs(work, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    flags = list(dict.fromkeys(f for _, _, versions in SETTINGS for _, f in versions))
    jobs = [(image, f) for image in a.images for f in flags]
    with ThreadPoolExecutor(a.jobs) as pool:
        runs = dict(zip(jobs, pool.map(lambda job: train(work, *job), jobs)))
    for image in a.images:
        original = Image.open(os.path.join(ROOT, "images", IMAGES[image])).convert("RGB").resize((512, 512))
        original.save(os.path.join(out, image + ".webp"), quality=88)
        for f in flags:
            picture = Image.open(os.path.join(work, slug(image, f) + ".png"))
            picture.save(os.path.join(out, runs[image, f]["file"]), quality=82)
            # A run that blew up draws one flat colour.
            runs[image, f]["failed"] = bool(np.asarray(picture).std(axis=(0, 1)).max() < 3)
    page = {"images": a.images, "settings": [
        {"name": name, "about": about, "versions": [
            {"label": label, "flags": f, "runs": {image: runs[image, f] for image in a.images}}
            for label, f in versions]} for name, about, versions in SETTINGS]}
    with open(os.path.join(out, "runs.js"), "w") as f:
        f.write("// Written by experiments/settings.py\nconst RUNS = " + json.dumps(page, indent=1) + ";\n")


if __name__ == "__main__":
    main()
