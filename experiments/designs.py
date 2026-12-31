#!/usr/bin/env python3
"""
Compare network designs that can all be written as GLSL, at about the same number of weights.

    python experiments/designs.py image --steps 6000
    python experiments/designs.py sdf --steps 8000

All images, seeds and learning rates of one design train together as one batch. Every design gets the
same learning rates to choose from and is reported at its best one. Results go to
experiments/results/<task>-<steps>.json, and the best weights to experiments/results/<task>-<design>.npz.
What we learned from them is in dox/experiments.md.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGES = ["lenna.png", "sunflowers.png", "city-2-00024.png"]
RATES = [1e-3, 3e-3, 1e-2, 3e-2]
OMEGA = 30.0

# width, hidden layers, options. Sizes are picked so every design of a task has a similar weight count,
# except "-large", which shows what more weights buy.
DESIGNS = {
    "image": {
        "current":            (16, 4, {"omega": 1.0}),
        "omega30":            (16, 4, {}),
        "skip":               (16, 4, {"skip"}),
        "learned":            (16, 4, {"learned"}),
        "finer":              (16, 4, {"finer"}),
        "multiply":           (16, 4, {"multiply"}),
        "blocks":             (32, 5, {"blocks"}),
        "skip+learned":       (16, 4, {"skip", "learned"}),
        "skip+finer":         (16, 4, {"skip", "finer"}),
        "blocks+skip":        (32, 5, {"blocks", "skip"}),
        "blocks+skip+learned": (32, 5, {"blocks", "skip", "learned"}),
        "skip-large":         (32, 4, {"skip"}),
    },
    "sdf": {
        "current":            (16, 3, {"omega": 1.0}),
        "omega30":            (16, 3, {}),
        "skip":               (16, 3, {"skip"}),
        "learned":            (16, 3, {"learned"}),
        "finer":              (16, 3, {"finer"}),
        "multiply":           (16, 3, {"multiply"}),
        "blocks":             (32, 5, {"blocks"}),
        "skip+learned":       (16, 3, {"skip", "learned"}),
        "skip+finer":         (16, 3, {"skip", "finer"}),
        "blocks+skip":        (32, 5, {"blocks", "skip"}),
        "blocks+skip+learned": (32, 5, {"blocks", "skip", "learned"}),
        "skip-large":         (32, 3, {"skip"}),
    },
}


def shuffle_index(width, layer):
    """Component j of vec4 i reads from vec4 (i + j * stride), so blocks mix across layers."""
    groups = width // 4
    stride = [1, 2, 3][layer % 3] if groups > 4 else 1
    return [4 * ((i + j * stride) % groups) + j for i in range(groups) for j in range(4)]


class Batch:
    """`count` independent networks of one design, trained side by side."""

    def __init__(self, design, inputs, outputs, seeds, first_omega, device, position=None):
        self.width, self.depth, options = design
        self.options = set(options)
        self.hidden_omega = options.get("omega", OMEGA) if isinstance(options, dict) else OMEGA
        self.first_omega = first_omega
        self.position = position or inputs
        self.p = {}
        w = self.width
        self.make("w0", seeds, (w, inputs), 1 / inputs)
        self.make("b0", seeds, (w, 1), 1 / math.sqrt(inputs))
        fan = 4 if "blocks" in self.options else w
        bound = math.sqrt(6 / fan) / OMEGA
        for k in range(1, self.depth + 1):
            shape = (w // 4, 4, 4) if "blocks" in self.options else (w, w)
            self.make(f"w{k}", seeds, shape, bound)
            self.make(f"b{k}", seeds, (w, 1), 1 / math.sqrt(fan))
            if "multiply" in self.options:
                self.make(f"a{k}", seeds, (w, self.position), 1 / self.position)
                self.make(f"c{k}", seeds, (w, 1), 1 / math.sqrt(self.position))
        self.make("wo", seeds, (outputs, w), math.sqrt(6 / w) / OMEGA)
        self.make("bo", seeds, (outputs, 1), 1 / math.sqrt(w))
        # Learned frequencies multiply into the weights on export, so they are not counted.
        self.stored = sum(v[0].numel() for v in self.p.values())
        if "learned" in self.options:
            for k in range(self.depth + 1):
                self.p[f"o{k}"] = torch.ones(len(seeds), w, 1)
        self.p = {k: v.to(device).requires_grad_() for k, v in self.p.items()}
        self.index = [torch.tensor(shuffle_index(w, k), device=device) for k in range(self.depth + 1)]

    def make(self, name, seeds, shape, bound):
        rows = []
        for s in seeds:
            g = torch.Generator().manual_seed(s * 1000 + len(self.p))
            rows.append((torch.rand(shape, generator=g) * 2 - 1) * bound)
        self.p[name] = torch.stack(rows)

    def to(self, device):
        self.p = {k: v.detach().to(device) for k, v in self.p.items()}
        self.index = [i.to(device) for i in self.index]

    def wave(self, x, k, omega):
        if "learned" in self.options:
            x = x * self.p[f"o{k}"]
        if "finer" in self.options:
            x = x * (x.abs() + 1)
        return torch.sin(omega * x)

    def __call__(self, x):
        """x: (batch or 1, inputs, points), position first. Returns (batch, outputs, points)."""
        p = self.p
        h = self.wave(p["w0"] @ x + p["b0"], 0, self.first_omega)
        for k in range(1, self.depth + 1):
            if "blocks" in self.options:
                n, w, m = h.shape
                g = h[:, self.index[k]].reshape(n, w // 4, 4, m)
                y = (p[f"w{k}"] @ g).reshape(n, w, m) + p[f"b{k}"]
            else:
                y = p[f"w{k}"] @ h + p[f"b{k}"]
            if "multiply" in self.options:
                f = torch.sin(self.first_omega * (p[f"a{k}"] @ x[:, :self.position] + p[f"c{k}"]))
                y = y * OMEGA * f / math.sqrt(2)
            else:
                y = self.wave(y, k, self.hidden_omega)
            h = y + h if "skip" in self.options else y
        return p["wo"] @ h + p["bo"]


class Adam:
    """Adam with one learning rate per network and cosine decay."""

    def __init__(self, params, rates, steps):
        self.params, self.steps, self.t = params, steps, 0
        self.rates = rates
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]

    @torch.no_grad()
    def step(self, loss):
        grads = torch.autograd.grad(loss, self.params)
        self.t += 1
        decay = 0.5 * (1 + math.cos(math.pi * self.t / self.steps)) + 1e-3
        a, b = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m.lerp_(g, 0.1)
            v.lerp_(g * g, 0.001)
            rate = self.rates.view(-1, *[1] * (p.dim() - 1)) * decay
            p.sub_(rate * (m / a) / ((v / b).sqrt() + 1e-8))


def encode(xy):
    """The trainer's polar encoding with coding 3: (points, 2) -> (points, 16)."""
    x, y = xy[:, 0], xy[:, 1]
    r = np.sqrt(x * x + y * y)
    a = np.arctan2(y, x)
    out = [x, y, np.sin(a), np.cos(a)]
    for i in range(3):
        f = 2.0 ** i * np.pi
        out += [np.sin(f * x), np.sin(f * y), np.cos(f * x), np.cos(f * y)]
    return np.stack(out, -1)


YCBCR = np.array([[.299, -.168736, .5], [.587, -.331264, -.418688], [.114, .5, -.081312]])


class ImageTask:
    outputs, inputs, position, first_omega, unit = 3, 16, 2, OMEGA, "PSNR dB"
    subjects = IMAGES

    def __init__(self, device, copies, size=256):
        line = np.linspace(-1, 1, size)
        y, x = np.meshgrid(line, line, indexing="ij")
        self.x = torch.tensor(encode(np.stack([x, y], -1).reshape(-1, 2)), dtype=torch.float32, device=device).T[None]
        rgb = []
        for name in self.subjects:
            im = Image.open(os.path.join(HERE, "..", "images", name)).convert("RGB").resize((size, size))
            rgb.append(np.asarray(im, dtype=np.float64).reshape(-1, 3) / 255)
        # Colour maths stays on the CPU: see "GPU trap" in dox/experiments.md.
        self.rgb = torch.tensor(np.stack(rgb), dtype=torch.float32).repeat_interleave(copies, 0)
        self.matrix = torch.tensor(YCBCR, dtype=torch.float32)
        self.shift = torch.tensor([0, .5, .5])
        self.y = (self.rgb @ self.matrix + self.shift).transpose(1, 2).to(device)

    def loss(self, net):
        ix = torch.randint(0, self.x.shape[2], (8192,), device=self.x.device)
        error = (net(self.x[:, :, ix]) + 1) / 2 - self.y[:, :, ix]
        return error.square().mean((1, 2)).sum() / 2

    @torch.no_grad()
    def score(self, net):
        got = ((net(self.x.cpu()) + 1) / 2).transpose(1, 2)
        rgb = ((got - self.shift) @ torch.linalg.inv(self.matrix)).clamp(0, 1)
        return -10 * torch.log10((rgb - self.rgb).square().mean((1, 2)))


def smooth_min(a, b, k):
    h = (k - (a - b).abs()).clamp(min=0) / k
    return torch.minimum(a, b) - h * h * k / 4


def shape_distance(p):
    """Test shape: a torus and a sphere blended together, with a box cut out. p: (points, 3)."""
    ring = torch.stack([p[:, [0, 2]].norm(dim=1) - .55, p[:, 1]], 1).norm(dim=1) - .16
    ball = (p - p.new_tensor([0, .3, 0])).norm(dim=1) - .36
    b = (p - p.new_tensor([.55, .1, 0])).abs() - p.new_tensor([.22, .35, .22])
    box = b.clamp(min=0).norm(dim=1) + b.max(1).values.clamp(max=0)
    return torch.maximum(smooth_min(ring, ball, .2), -box)


def load_mesh(path, device):
    rows = [line.split() for line in open(path)]
    v = np.array([r[1:4] for r in rows if r and r[0] == "v"], dtype=np.float32)
    f = np.array([r[1:4] for r in rows if r and r[0] == "f"], dtype=int) - 1
    return torch.tensor(v[f], device=device)


def mesh_distance(p, tri):
    """Signed distance from points (n, 3) to triangles (m, 3, 3). The sign comes from the winding number,
    which copes with the small holes and overlapping parts in the teapot mesh."""
    a, b, c = tri[None, :, 0] - p[:, None], tri[None, :, 1] - p[:, None], tri[None, :, 2] - p[:, None]
    normal = torch.linalg.cross(b - a, c - a)
    best = None
    inside = torch.ones(a.shape[:2], dtype=torch.bool, device=p.device)
    for s, e in ((a, b), (b, c), (c, a)):
        edge = e - s
        t = (-(s * edge).sum(-1) / edge.square().sum(-1)).clamp(0, 1)
        d = (s + edge * t[..., None]).square().sum(-1)
        best = d if best is None else torch.minimum(best, d)
        inside &= (torch.linalg.cross(edge, -s) * normal).sum(-1) >= 0
    plane = (a * normal).sum(-1).square() / normal.square().sum(-1)
    distance = torch.where(inside, plane, best).min(1).values.sqrt()
    la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
    top = (a * torch.linalg.cross(b, c)).sum(-1)
    low = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
    winding = torch.atan2(top, low).sum(1) / (2 * math.pi)
    return torch.where(winding.abs() > .5, -distance, distance)


class SdfTask:
    # 30 is far too high a first frequency for a smooth shape, so this task uses 10 for every design.
    outputs, inputs, position, first_omega, unit = 1, 3, 3, 10.0, "IoU"
    subjects = ["blob", "teapot"]

    def __init__(self, device, copies):
        self.device, self.copies = device, copies
        g = torch.Generator().manual_seed(9)
        tri = load_mesh(os.path.join(HERE, "teapot.obj"), device)
        teapot = lambda p: torch.cat([mesh_distance(q, tri) for q in p.split(20000)])
        # Fixed pools: half spread through the cube, half within about 0.1 of the surface.
        self.pool, self.t, self.v = [], [], (torch.rand(200000, 3, generator=g) * 2 - 1).to(device)
        for fn in (shape_distance, teapot):
            wide = (torch.rand(3000000, 3, generator=g) * 2 - 1).to(device)
            d = fn(wide)
            near = d.abs() < .1
            self.pool.append([(wide[near], d[near]), (wide, d)])
            self.t.append(fn(self.v))
        self.t = torch.stack(self.t).repeat_interleave(copies, 0)

    def loss(self, net):
        points, want = [], []
        for near, wide in self.pool:
            for (p, d), n in ((near, 6000), (wide, 2000)):
                ix = torch.randint(0, len(p), (n,), device=self.device)
                points.append(p[ix])
                want.append(d[ix])
        x = torch.cat(points).view(len(self.pool), -1, 3).transpose(1, 2).repeat_interleave(self.copies, 0)
        t = torch.cat(want).view(len(self.pool), -1).repeat_interleave(self.copies, 0)
        return (net(x)[:, 0].clamp(-.3, .3) - t.clamp(-.3, .3)).abs().mean(1).sum()

    @torch.no_grad()
    def score(self, net):
        got, want = net(self.v.cpu().T[None])[:, 0] < 0, self.t.cpu() < 0
        return (got & want).sum(1) / (got | want).sum(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["image", "sdf"])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--only", nargs="*", help="run just these designs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    copies = a.seeds * len(RATES)
    task = {"image": ImageTask, "sdf": SdfTask}[a.task](a.device, copies)
    subjects = len(task.subjects)
    seeds = [s for _ in range(subjects) for s in range(a.seeds) for _ in RATES]
    rates = torch.tensor(RATES * (subjects * a.seeds), device=a.device)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = os.path.join(HERE, "results", f"{a.task}-{a.steps}.json")
    table = {}
    if a.only and os.path.exists(out):
        with open(out) as f:
            table = json.load(f)["designs"]
    print(f"{a.task}: {a.steps} steps, {a.seeds} seeds, {task.unit}, on {a.device}")
    for name, design in DESIGNS[a.task].items():
        if a.only and name not in a.only:
            continue
        torch.manual_seed(0)
        start = time.time()
        net = Batch(design, task.inputs, task.outputs, seeds, task.first_omega, a.device, task.position)
        opt = Adam(list(net.p.values()), rates, a.steps)
        for _ in range(a.steps):
            opt.step(task.loss(net))
        # Score on the CPU, so a GPU maths bug cannot flatter or ruin a design.
        net.to("cpu")
        score = task.score(net).view(subjects, a.seeds, len(RATES)).nan_to_num(0).cpu()
        best = int(score.mean((0, 1)).argmax())
        s = score[:, :, best]
        table[name] = {
            "width": design[0], "depth": design[1], "weights": net.stored, "rate": RATES[best],
            "mean": round(float(s.mean()), 4), "seed_spread": round(float((s.max(1).values - s.min(1).values).max()), 4),
            "subjects": {n: round(float(v), 4) for n, v in zip(task.subjects, s.mean(1))},
            "by_rate": {str(r): round(float(v), 4) for r, v in zip(RATES, score.mean((0, 1)))},
            "seconds": round(time.time() - start, 1),
        }
        keep = {}
        for i, n in enumerate(task.subjects):
            row = i * copies + int(s[i].argmax()) * len(RATES) + best
            keep.update({f"{n}/{k}": v[row].detach().cpu().numpy() for k, v in net.p.items()})
        np.savez(os.path.join(HERE, "results", f"{a.task}-{name}.npz"), **keep)
        t = table[name]
        print(f"{name:20} {net.stored:5} weights  {t['mean']:.4f}  spread {t['seed_spread']:.4f}  lr {t['rate']}  "
              f"{t['subjects']}  {t['seconds']}s", flush=True)
    with open(out, "w") as f:
        json.dump({"task": a.task, "unit": task.unit, "steps": a.steps, "seeds": a.seeds, "designs": table}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
