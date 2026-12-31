#!/usr/bin/env python3
"""
Write demo/nets.js, the networks shown on the demo page, from the weights designs.py saved.

    python experiments/demo.py image:omega30 image:skip sdf:omega30

Each argument is <task>:<design>, in the order the page should list them. The page turns the GLSL into
its own shaders and into code to paste into ShaderToy.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

from designs import DESIGNS, HERE, OMEGA, ImageTask, SdfTask, shuffle_index

ENCODE = """float[16] encode(vec2 p) {
    float r = length(p) + 1e-8;
    vec2 a = 3.14159265 * p, b = 2. * a, c = 4. * a;
    return float[16](p.x, p.y, p.y / r, p.x / r,
        sin(a.x), sin(a.y), cos(a.x), cos(a.y),
        sin(b.x), sin(b.y), cos(b.x), cos(b.y),
        sin(c.x), sin(c.y), cos(c.x), cos(c.y));
}
"""
FINER = "vec4 finer(vec4 x, float w) { return sin(w * (abs(x) + 1.) * x); }\n"


def number(v):
    s = f"{v:.5g}"
    return s if "." in s or "e" in s else s + "."


def vec(values):
    return f"vec4({', '.join(number(v) for v in values)})"


def mat(m):
    """A 4x4 block as GLSL, which lists columns first."""
    return f"mat4({', '.join(number(v) for v in np.asarray(m).T.reshape(-1))})"


def pad(m, rows, cols):
    out = np.zeros((rows, cols))
    out[:m.shape[0], :m.shape[1]] = m
    return out


def linear(w, b, inputs):
    """One `matrix * inputs + bias` expression per vec4 of output."""
    w = pad(w, -(-w.shape[0] // 4) * 4, 4 * len(inputs))
    b = pad(b, len(w), 1)[:, 0]
    rows = []
    for i in range(0, len(w), 4):
        terms = [f"{mat(w[i:i + 4, 4 * j:4 * j + 4])} * {name}" for j, name in enumerate(inputs)]
        rows.append("\n        + ".join(terms + [vec(b[i:i + 4])]))
    return rows


def to_glsl(p, design, task):
    """GLSL for one network: `vec3 nn(vec2 p)` for an image, `float nn(vec3 p)` for a distance field."""
    width, depth, options = design
    omega = options.get("omega", OMEGA) if isinstance(options, dict) else OMEGA
    options = set(options)
    image = task is ImageTask
    lines = []

    def wave(expression, w):
        return f"finer({expression}, {number(w)})" if "finer" in options else f"sin({expression})"

    def scaled(k, name, w):
        """Frequencies multiply into the weights, so the shader never sees them (except FINER's)."""
        s = p[f"o{k}"] if f"o{k}" in p else np.ones((width, 1))
        s = s if "finer" in options else s * w
        return p[f"w{k}"] * (s if name == "w" else 1), p[f"b{k}"] * s, s

    if image:
        lines.append("float[16] e = encode(p);")
        lines += [f"vec4 e{i} = vec4(e[{4 * i}], e[{4 * i + 1}], e[{4 * i + 2}], e[{4 * i + 3}]);" for i in range(4)]
        inputs, position = [f"e{i}" for i in range(4)], "vec4(p, 0., 0.)"
    else:
        inputs, position = ["vec4(p, 0.)"], "vec4(p, 0.)"
    w, b, _ = scaled(0, "w", task.first_omega)
    groups = range(width // 4)
    lines += [f"vec4 a{i} = {wave(x, task.first_omega)};" for i, x in enumerate(linear(w, b, inputs))]
    last = "a"
    for k in range(1, depth + 1):
        name = "abcdfghijk"[k]
        prev = [f"{last}{i}" for i in groups]
        if "blocks" in options:
            _, b, s = scaled(k, "", omega)
            index = shuffle_index(width, k)
            rows = []
            for i in groups:
                mixed = ", ".join(f"{prev[index[4 * i + j] // 4]}.{'xyzw'[j]}" for j in range(4))
                rows.append(f"{mat(p[f'w{k}'][i] * s[4 * i:4 * i + 4])} * vec4({mixed})\n        + {vec(b[4 * i:4 * i + 4, 0])}")
        elif "multiply" in options:
            gain = OMEGA / np.sqrt(2)
            y = linear(p[f"w{k}"] * gain, p[f"b{k}"] * gain, prev)
            f = linear(p[f"a{k}"] * task.first_omega, p[f"c{k}"] * task.first_omega, [position])
            rows = [f"({u}) * sin({v})" for u, v in zip(y, f)]
        else:
            w, b, _ = scaled(k, "w", omega)
            rows = linear(w, b, prev)
        for i in groups:
            value = rows[i] if "multiply" in options else wave(rows[i], omega)
            lines.append(f"vec4 {name}{i} = {value}{f' + {prev[i]}' if 'skip' in options else ''};")
        last = name
    out = linear(p["wo"], p["bo"], [f"{last}{i}" for i in groups])[0]
    if image:
        lines += [f"vec3 c = ({out}).xyz * .5 + .5;", "c.yz -= .5;",
                  "return vec3(c.x + 1.402 * c.z, c.x - .344136 * c.y - .714136 * c.z, c.x + 1.772 * c.y);"]
    else:
        lines.append(f"return ({out}).x;")
    head = (FINER if "finer" in options else "") + (ENCODE if image else "")
    return f"{head}{'vec3 nn(vec2 p)' if image else 'float nn(vec3 p)'} {{\n    " + "\n    ".join(lines) + "\n}\n"


def main():
    nets = []
    page = os.path.join(HERE, "..", "demo")
    for arg in sys.argv[1:] or sys.exit(__doc__):
        kind, name = arg.split(":")
        design, task = DESIGNS[kind][name], {"image": ImageTask, "sdf": SdfTask}[kind]
        data = np.load(os.path.join(HERE, "results", f"{kind}-{name}.npz"))
        for subject in task.subjects:
            p = {k.split("/")[1]: data[k] for k in data.files if k.startswith(subject + "/")}
            nets.append({"task": kind, "design": name, "subject": subject.split(".")[0],
                         "weights": sum(v.size for k, v in p.items() if not (k[0] == "o" and k[1:].isdigit())),
                         "glsl": to_glsl(p, design, task)})
            if kind == "image":
                Image.open(os.path.join(HERE, "..", "images", subject)).convert("RGB").resize((256, 256)).save(
                    os.path.join(page, subject.split(".")[0] + ".jpg"), quality=90)
    with open(os.path.join(page, "nets.js"), "w") as f:
        f.write("// Written by experiments/demo.py\nconst NETS = " + json.dumps(nets, indent=1) + ";\n")


if __name__ == "__main__":
    main()
