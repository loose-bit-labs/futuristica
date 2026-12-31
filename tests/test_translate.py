import io
import json
import math
import os
import re
import sys
from contextlib import redirect_stdout

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lib"))

from test_trainer import make_futuristica
from translate import Translate


def export(monkeypatch, path, *flags):
    monkeypatch.setattr(sys, "argv", ["translate", str(path), *flags])
    out = io.StringIO()
    with redirect_stdout(out):
        Translate().main()
    return out.getvalue()


class Mat4(list):
    """Just enough of GLSL's mat4 to run the exported network in Python."""
    def __init__(self, *v):
        super().__init__([list(v[i:i + 4]) for i in range(0, 16, 4)])

    def __add__(self, other):
        return Mat4(*[a + b for x, y in zip(self, other) for a, b in zip(x, y)])


def run_glsl(glsl, features):
    """Run nn() from the shader for one point and return its raw output channels."""
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    names = {
        "mat4": Mat4, "vec4": lambda *v: v, "vec3": lambda *v: v, "dot": dot,
        "layeriate": lambda a, b: sum(dot(x, y) for x, y in zip(a, b)),
        "sine0": lambda f: math.sin(30.0 * f), "sine": math.sin, "relu": lambda f: max(0.0, f),
        "sigmoid": lambda f: 1 / (1 + math.exp(-f)), "encode": lambda p: Mat4(*features), "p": None,
    }
    body = glsl.split("vec3 nn(vec2 p) {")[1].split("vec3 color =")[0]
    body = re.sub(r"^\s*mat4 .*, (\w+) = encode", r"\1 = encode", body.strip())
    body = body.replace("vec3 kolor", "kolor").replace("vec4 kolor", "kolor").replace("\t", " ")
    exec("\n".join(line.strip() for line in body.replace("\n", " ").split(";")), names)
    return names["kolor"]


@pytest.mark.parametrize("size", [16, 32])
@pytest.mark.parametrize("options", [
    {}, {"omega": 30.0}, {"skip": True}, {"omega": 30.0, "skip": True},
    {"activation": "relu"}, {"activation": "relu", "skip": True},
])
def test_shader_matches_model(monkeypatch, tmp_path, size, options):
    # The shader is the product: whatever we train has to draw the same picture on ShaderToy.
    torch.manual_seed(1)
    f = make_futuristica(model_size=size, model_count=3, coding=3, **options)
    model = f.create_model()
    f.export_weights(model, tmp_path / "w.npz")
    glsl = export(monkeypatch, tmp_path / "w.npz", "--precision", "7")
    xy = np.array([[0.3, -0.7], [-0.9, 0.2], [0.05, 0.6]])
    x = f.positional_encoding(xy, L=3, mapping="polar")
    want = model(torch.tensor(x, dtype=torch.float32)).detach().numpy()
    if f.args.activation == "sine":
        want = (want + 1) / 2
    got = [run_glsl(glsl, row) for row in x]
    np.testing.assert_allclose(got, want, atol=1e-4)


def test_saved_settings_are_used(monkeypatch, tmp_path):
    # A fourier/rgb model exported as polar/ycbcr draws the wrong picture.
    f = make_futuristica(model_size=16, model_count=1, coding=3, mapping="fourier", colorspace="rgb")
    f.export_weights(f.create_model(), tmp_path / "w.npz")
    glsl = export(monkeypatch, tmp_path / "w.npz")
    assert "p.y/r" not in glsl
    assert "color.gb -= 0.5" not in glsl
    assert "p.y/r" in export(monkeypatch, tmp_path / "w.npz", "--mapping", "polar")


def test_tanh_is_refused(monkeypatch, tmp_path):
    f = make_futuristica(model_size=16, model_count=1, coding=3, activation="tanh")
    f.export_weights(f.create_model(), tmp_path / "w.npz")
    with pytest.raises(SystemExit, match="tanh"):
        export(monkeypatch, tmp_path / "w.npz")


@pytest.mark.parametrize("value", [10.5, -20.25, 0.5, -0.5, 100.0, 3.0, 0.0])
def test_numbers_survive_formatting(value):
    assert float(Translate()._f(value)) == value
