import sys

import pytest

from interface.teleop.xr.camera_layer import CameraQuadLayer

np = pytest.importorskip("numpy")

FAKE_NOW = 1000.0


class FakeDecoder:
    def __init__(self):
        self.frame = None

    def get(self):
        return self.frame


class FakeLayer:
    def __init__(self):
        self.submit_calls = []
        self.visible = []

    def submit(self, left, right):
        self.submit_calls.append((left, right))

    def set_visible(self, v):
        self.visible.append(v)


class RemoveOnlyLayer:
    def __init__(self):
        self.remove_calls = 0

    def submit(self, left, right):
        pass

    def remove(self):
        self.remove_calls += 1


class BareLayer:
    def __init__(self):
        self.submit_calls = []

    def submit(self, left, right):
        self.submit_calls.append((left, right))


def build_layer(monkeypatch, decoder, upload=lambda a: a, factory=None):
    layer = CameraQuadLayer(
        session=None, decoder=decoder,
        distance_m=1.5, size_m=1.0,
        upload=upload, max_age_s=0.5, clock=lambda: FAKE_NOW,
    )
    layers = []

    def fake_make(w, h):
        new_layer = factory() if factory is not None else FakeLayer()
        layers.append(new_layer)
        return new_layer

    monkeypatch.setattr(layer, "_make_layer", fake_make)
    return layer, layers


def make_frame(seq, t_capture=None):
    left = np.zeros((10, 20, 4), dtype=np.uint8)
    return (left, left, FAKE_NOW if t_capture is None else t_capture, seq)


def test_quad_layer_hide_with_remove_only(monkeypatch):
    dec = FakeDecoder()
    layer, layers = build_layer(monkeypatch, dec, factory=RemoveOnlyLayer)
    dec.frame = make_frame(1)
    layer.tick()
    dec.frame = make_frame(1, FAKE_NOW - 10.0)
    layer.tick()
    assert layers[0].remove_calls == 1
    assert layer._hidden is True
    layer.tick()
    assert layers[0].remove_calls == 1


def test_quad_layer_hide_no_api_does_not_mark_hidden(monkeypatch):
    dec = FakeDecoder()
    layer, layers = build_layer(monkeypatch, dec, factory=BareLayer)
    dec.frame = make_frame(1)
    layer.tick()
    dec.frame = make_frame(1, FAKE_NOW - 10.0)
    layer.tick()
    assert layer._hidden is False


def test_quad_layer_recovers_same_seq(monkeypatch):
    dec = FakeDecoder()
    layer, layers = build_layer(monkeypatch, dec)
    dec.frame = make_frame(1)
    layer.tick()
    assert len(layers[0].submit_calls) == 1
    dec.frame = make_frame(1, FAKE_NOW - 10.0)
    layer.tick()
    assert layers[0].visible == [False]
    dec.frame = make_frame(1)
    layer.tick()
    assert layers[0].visible == [False, True]
    assert len(layers[0].submit_calls) == 1


def test_quad_layer_missing_cupy_raises_clear_error(monkeypatch):
    dec = FakeDecoder()
    layer, layers = build_layer(monkeypatch, dec, upload=None)
    monkeypatch.setitem(sys.modules, "cupy", None)
    dec.frame = make_frame(1)
    with pytest.raises(RuntimeError, match="cupy"):
        layer.tick()
