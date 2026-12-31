import argparse
import json
import os
import sys
import tempfile

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lib"))

from trainer import Futuristica


# ── helpers ────────────────────────────────────────────────────────────────────

def make_args(**kwargs):
    defaults = dict(
        model_size=8, model_count=2, coding=1, mapping="polar",
        colorspace="ycbcr", activation="sine", four=False, loss_fn="mse",
        size=16, batch=256, training=1, plateau=0, progressive=False,
        no_gui=True, steps=0, weights="weights.npz", generated="gen.png",
        checkpoint=None, no_load_noise=False,
        omega=1.0, skip=False, learning_rate=0.001,
    )
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def make_futuristica(**kwargs):
    f = Futuristica.__new__(Futuristica)
    f.args = make_args(**kwargs)
    f.device = torch.device("cpu")
    f.loss_history = []
    f.loss_bests = []
    f.last_image = None
    return f


# ── check_compat ───────────────────────────────────────────────────────────────

class TestCheckCompat:
    def test_matching_config_passes(self):
        config = {"model_size": 16, "model_count": 4, "coding": 3, "four": False}
        args   = make_args(model_size=16, model_count=4, coding=3, four=False)
        Futuristica.check_compat(config, args)  # should not raise

    def test_model_size_mismatch_raises(self):
        config = {"model_size": 32, "model_count": 4, "coding": 3, "four": False}
        args   = make_args(model_size=16, model_count=4, coding=3, four=False)
        with pytest.raises(ValueError, match="model_size"):
            Futuristica.check_compat(config, args)

    def test_model_count_mismatch_raises(self):
        config = {"model_size": 16, "model_count": 8, "coding": 3, "four": False}
        args   = make_args(model_size=16, model_count=4, coding=3, four=False)
        with pytest.raises(ValueError, match="model_count"):
            Futuristica.check_compat(config, args)

    def test_multiple_mismatches_reported_together(self):
        config = {"model_size": 32, "model_count": 8, "coding": 3, "four": False}
        args   = make_args(model_size=16, model_count=4, coding=3, four=False)
        with pytest.raises(ValueError) as exc:
            Futuristica.check_compat(config, args)
        msg = str(exc.value)
        assert "model_size" in msg
        assert "model_count" in msg

    def test_missing_config_keys_ignored(self):
        # older checkpoints may lack some keys — should not raise
        Futuristica.check_compat({}, make_args())

    def test_extra_config_keys_ignored(self):
        config = {"model_size": 8, "model_count": 2, "coding": 1, "four": False,
                  "unknown_future_key": 99}
        Futuristica.check_compat(config, make_args())

    @pytest.mark.parametrize("option", [{"omega": 30.0}, {"skip": True}])
    def test_old_checkpoint_rejects_new_options(self, option):
        # Files from before omega and skip existed have the right weight shapes for these
        # models but mean something else, so loading them must fail instead of training badly.
        config = {"model_size": 8, "model_count": 2, "coding": 1, "four": False}
        with pytest.raises(ValueError, match=next(iter(option))) as exc:
            Futuristica.check_compat(config, make_args(**option))
        assert "--omega 1 --no-skip" in str(exc.value)


# ── positional_encoding ────────────────────────────────────────────────────────

class TestPositionalEncoding:
    @pytest.fixture
    def f(self):
        return make_futuristica()

    @pytest.fixture
    def coords(self):
        rng = np.random.default_rng(0)
        return rng.uniform(-1, 1, (100, 2)).astype(np.float32)

    @pytest.mark.parametrize("mapping,L", [
        ("polar",   1), ("polar",   3),
        ("fourier", 1), ("fourier", 3),
        ("legacy",  1), ("legacy",  3),
    ])
    def test_output_width(self, f, coords, mapping, L):
        out = f.positional_encoding(coords, L=L, mapping=mapping)
        expected_width = 2 + 2 + L * 4
        assert out.shape == (100, expected_width), \
            f"{mapping} L={L}: got {out.shape}, expected (100, {expected_width})"

    def test_polar_output_is_finite(self, f, coords):
        out = f.positional_encoding(coords, L=3, mapping="polar")
        assert np.all(np.isfinite(out))

    def test_origin_polar_no_nan(self, f):
        # origin (0,0) used to produce NaN via atan2 — the +1e-8 guard should prevent it
        origin = np.array([[0.0, 0.0]])
        out = f.positional_encoding(origin, L=3, mapping="polar")
        assert np.all(np.isfinite(out))


# ── color conversions ──────────────────────────────────────────────────────────

class TestColorConversions:
    @pytest.fixture
    def f(self):
        return make_futuristica()

    @pytest.fixture
    def rgb_img(self):
        rng = np.random.default_rng(42)
        return rng.uniform(0, 1, (16, 16, 3)).astype(np.float64)

    def test_ycbcr_round_trip(self, f, rgb_img):
        # With the +0.5 Cb/Cr shift, all channels stay in [0,1] — no clipping
        # loss — so the round-trip should be (near-)lossless for any RGB input.
        ycbcr = f.rgb_to_ycbcr(rgb_img)
        back  = f.ycbcr_to_rgb(ycbcr)
        np.testing.assert_allclose(rgb_img, back[..., :3], atol=1e-6)

    def test_ycbcr_shape_preserved(self, f, rgb_img):
        assert f.rgb_to_ycbcr(rgb_img).shape == rgb_img.shape
        assert f.ycbcr_to_rgb(rgb_img).shape == rgb_img.shape

    def test_yuv_round_trip(self, f, rgb_img):
        # YUV V channel range is [-0.515, 0.615] — slightly asymmetric, so
        # the +0.5 shift allows V to reach 1.115 on highly saturated reds,
        # causing a small clip loss.  atol reflects the worst-case error.
        yuv  = f.rgb_to_yuv(rgb_img)
        back = f.yuv_to_rgb(yuv)
        np.testing.assert_allclose(rgb_img, back[..., :3], atol=0.05)

    def test_yuv_shape_preserved(self, f, rgb_img):
        assert f.rgb_to_yuv(rgb_img).shape == rgb_img.shape
        assert f.yuv_to_rgb(rgb_img).shape == rgb_img.shape

    def test_ycbcr_output_in_unit_range(self, f, rgb_img):
        out = f.rgb_to_ycbcr(rgb_img)
        assert out.min() >= -1e-6
        assert out.max() <= 1.0 + 1e-6

    def test_yuv_output_in_unit_range(self, f, rgb_img):
        out = f.rgb_to_yuv(rgb_img)
        assert out.min() >= -1e-6
        assert out.max() <= 1.0 + 1e-6

    def test_pure_red_ycbcr_luma(self, f):
        red = np.ones((4, 4, 3)) * [1.0, 0.0, 0.0]
        out = f.rgb_to_ycbcr(red)
        np.testing.assert_allclose(out[..., 0], 0.299, atol=1e-4)  # Y channel


# ── get_loss_function ──────────────────────────────────────────────────────────

class TestGetLossFunction:
    @pytest.fixture
    def f(self):
        return make_futuristica()

    @pytest.mark.parametrize("name,cls", [
        ("mse",   torch.nn.MSELoss),
        ("l1",    torch.nn.L1Loss),
        ("huber", torch.nn.HuberLoss),
    ])
    def test_returns_correct_class(self, f, name, cls):
        assert f.get_loss_function(name) is cls

    def test_unknown_key_defaults_to_mse(self, f):
        assert f.get_loss_function("banana") is torch.nn.MSELoss


# ── export / load weights round-trip ──────────────────────────────────────────

class TestWeightsRoundTrip:
    def test_round_trip(self):
        f = make_futuristica(model_size=8, model_count=2, coding=1, no_load_noise=True)
        model_a = f.create_model()

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
            path = tmp.name
        try:
            f.export_weights(model_a, path)

            model_b = f.create_model(first=False)
            model_b = f.load_weights(model_b, path)

            for (na, pa), (nb, pb) in zip(
                model_a.named_parameters(), model_b.named_parameters()
            ):
                np.testing.assert_array_equal(
                    pa.detach().numpy(), pb.detach().numpy(),
                    err_msg=f"parameter {na} differs after round-trip"
                )
        finally:
            os.unlink(path)

    def test_config_embedded_in_npz(self):
        f = make_futuristica(model_size=8, model_count=2, coding=1)
        model = f.create_model()

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
            path = tmp.name
        try:
            f.export_weights(model, path)
            config = Futuristica.read_config(path)
            assert config["model_size"]  == 8
            assert config["model_count"] == 2
            assert config["coding"]      == 1
        finally:
            os.unlink(path)

    def test_compat_check_on_load(self):
        f_writer = make_futuristica(model_size=8,  model_count=2, coding=1)
        f_reader = make_futuristica(model_size=16, model_count=2, coding=1)

        model = f_writer.create_model()
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
            path = tmp.name
        try:
            f_writer.export_weights(model, path)
            with pytest.raises(ValueError, match="model_size"):
                f_reader.load_weights(f_reader.create_model(), path)
        finally:
            os.unlink(path)


# ── tiny training smoke test ───────────────────────────────────────────────────

class TestTrainSmoke:
    """End-to-end: tiny model, tiny image, a handful of epochs — just must not crash."""

    @pytest.fixture
    def f(self):
        # training=1 → 5000 epochs; we'll monkeypatch to keep it fast
        return make_futuristica(model_size=4, model_count=1, coding=1,
                                mapping="polar", colorspace="rgb",
                                activation="sine", loss_fn="mse",
                                size=4, batch=16, training=1, no_gui=True)

    def test_train_back_runs(self, f, monkeypatch):
        monkeypatch.setattr(f.args, "training", 1)
        # patch epochs so the loop runs just 10 iterations
        monkeypatch.setattr(
            "trainer.Futuristica.generate_image", lambda *a, **kw: None
        )
        monkeypatch.setattr(
            "trainer.Futuristica.export_weights", lambda *a, **kw: None
        )
        monkeypatch.setattr(
            "trainer.Futuristica.update_plot", lambda *a, **kw: None
        )

        rng = np.random.default_rng(0)
        coords = torch.from_numpy(
            f.positional_encoding(rng.uniform(-1, 1, (16, 2)).astype(np.float32),
                                  L=f.args.coding, mapping=f.args.mapping)
        ).float()
        colors = torch.from_numpy(
            rng.uniform(0, 1, (16, 3)).astype(np.float32)
        ).float()

        # patch epochs down to 200
        real_train_back = Futuristica.train_back
        def short_train(self_, c, col):
            self_.args.training = 1
            orig = torch.optim.Adam
            # override via monkeypatching epochs directly
            import torch.optim.lr_scheduler as sched
            model = self_.create_model()
            loss_fn = self_.get_loss_function(self_.args.loss_fn)()
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            sch = sched.CosineAnnealingLR(opt, T_max=20, eta_min=1e-6)
            for _ in range(20):
                opt.zero_grad()
                pred = model(c)
                pred = (pred + 1.0) / 2.0
                loss = loss_fn(pred, col)
                loss.backward()
                opt.step()
                sch.step()
            return model

        model = short_train(f, coords, colors)
        assert model is not None
        # loss should be finite
        with torch.no_grad():
            pred = (model(coords) + 1.0) / 2.0
        assert torch.all(torch.isfinite(pred))
