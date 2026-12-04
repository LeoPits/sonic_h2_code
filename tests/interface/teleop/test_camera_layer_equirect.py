"""Equirect (360 panorama) frames go to a stereo EquirectLayer; normal frames keep the quad."""
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

from interface.teleop.xr.camera_layer import CameraDecoder, CameraQuadLayer

np = pytest.importorskip("numpy")

NOW = 1000.0


class Cfg:
    pass


class FakeLayer:
    def __init__(self, kind, config):
        self.kind, self.config, self.submits, self.visible = kind, config, 0, []

    def submit(self, left, right):
        self.submits += 1

    def set_visible(self, v):
        self.visible.append(v)


class FakeSession:
    def __init__(self):
        self.layers, self.removed = [], []

    def add_quad_layer(self, config):
        self.layers.append(FakeLayer("quad", config))
        return self.layers[-1]

    def add_equirect_layer(self, config):
        self.layers.append(FakeLayer("equirect", config))
        return self.layers[-1]

    def remove_layer(self, layer):
        self.removed.append(layer)


@pytest.fixture
def fake_viz(monkeypatch):
    viz = ModuleType("isaacteleop.viz")
    viz.QuadLayerConfig = viz.EquirectLayerConfig = Cfg
    viz.Resolution = lambda w, h: (w, h)
    viz.PixelFormat = NS(kRGBA8="rgba8")
    viz.Pose3D = lambda pos, quat: (pos, quat)
    viz.QuadLayerPlacement = lambda pose, size: NS(pose=pose, size=size)
    viz.EquirectLayerPlacement = lambda pose, radius: NS(pose=pose, radius=radius)
    pkg = ModuleType("isaacteleop")
    pkg.viz = viz
    monkeypatch.setitem(sys.modules, "isaacteleop", pkg)
    monkeypatch.setitem(sys.modules, "isaacteleop.viz", viz)
    return viz


def frame(w, h, seq, projection=None):
    img = np.zeros((h, w, 4), dtype=np.uint8)
    base = (img, img, NOW, seq)
    return base if projection is None else base + (projection,)


class Decoder:
    def __init__(self):
        self.frame = None

    def get(self):
        return self.frame


def make(session, decoder):
    return CameraQuadLayer(session, decoder, upload=lambda a: a, clock=lambda: NOW)


def test_equirect_frame_makes_infinite_stereo_sphere(fake_viz):
    session, dec = FakeSession(), Decoder()
    layer = make(session, dec)
    dec.frame = frame(64, 32, 1, "equirect")
    layer.tick()
    (eq,) = session.layers
    assert eq.kind == "equirect" and eq.submits == 1
    cfg = eq.config
    assert cfg.stereo is True and cfg.resolution == (64, 32) and cfg.format == "rgba8"
    assert cfg.placement.radius == 0.0                      # infinite sphere
    assert cfg.placement.pose == ((0, 0, 0), (1.0, 0.0, 0.0, 0.0))  # centre = forward (-z)


def test_rect_and_legacy_four_tuple_frames_use_the_quad(fake_viz):
    session, dec = FakeSession(), Decoder()
    layer = make(session, dec)
    dec.frame = frame(64, 36, 1)            # decoder without projection (older 4-tuple)
    layer.tick()
    dec.frame = frame(64, 36, 2, "rect")
    layer.tick()
    assert [l.kind for l in session.layers] == ["quad"]
    assert session.layers[0].submits == 2


def test_projection_change_replaces_the_layer(fake_viz):
    session, dec = FakeSession(), Decoder()
    layer = make(session, dec)
    dec.frame = frame(64, 36, 1, "rect")
    layer.tick()
    dec.frame = frame(64, 32, 2, "equirect")
    layer.tick()
    assert [l.kind for l in session.layers] == ["quad", "equirect"]
    assert session.removed == [session.layers[0]]


def test_decoder_keeps_the_frame_projection(monkeypatch):
    import interface.teleop.xr.camera_layer as cl
    monkeypatch.setattr(cl, "decode_jpeg", lambda data: np.zeros((8, 16, 3), dtype=np.uint8))
    sub = NS(latest=lambda: NS(seq=5, jpeg=b"x", eyes=2, t_capture=1.0, projection="equirect"))
    dec = CameraDecoder(sub)
    assert dec.step()
    left, right, t, seq, projection, orientation = dec.get()
    assert (left.shape, seq, projection, orientation) == ((8, 8, 4), 5, "equirect", None)
