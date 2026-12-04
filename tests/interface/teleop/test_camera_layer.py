import io

import pytest

from interface.teleop.camera_feed import compose_sbs
from interface.teleop.xr.camera_layer import (
    CameraDecoder,
    CameraQuadLayer,
    decode_jpeg,
    is_stale,
    split_sbs,
    to_rgba,
)

Image = pytest.importorskip("PIL.Image")
np = pytest.importorskip("numpy")

FAKE_NOW = 1000.0


def make_sbs_jpeg(width=40, height=20):
    half = width // 2
    img = Image.new("RGB", (width, height))
    img.paste(Image.new("RGB", (half, height), (220, 20, 20)), (0, 0))
    img.paste(Image.new("RGB", (half, height), (20, 20, 220)), (half, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class FakeFrame:
    def __init__(self, seq, t_capture, jpeg, eyes=2):
        self.seq = seq
        self.t_capture = t_capture
        self.jpeg = jpeg
        self.eyes = eyes


class FakeSubscriber:
    def __init__(self, frame):
        self.frame = frame

    def latest(self):
        return self.frame


def test_split_sbs_stereo():
    img = np.zeros((3, 8, 3), dtype=np.uint8)
    img[:, :4] = (255, 0, 0)
    img[:, 4:] = (0, 0, 255)
    l, r = split_sbs(img, 2)
    assert l.shape == (3, 4, 3) and r.shape == (3, 4, 3)
    assert (l[..., 0] == 255).all() and (r[..., 2] == 255).all()


def test_split_sbs_mono():
    img = np.zeros((3, 8, 3), dtype=np.uint8)
    l, r = split_sbs(img, 1)
    assert l is img and r is img


def test_split_sbs_roundtrip_with_compose_sbs():
    left = np.full((4, 5, 3), 10, dtype=np.uint8)
    right = np.full((4, 5, 3), 200, dtype=np.uint8)
    l2, r2 = split_sbs(compose_sbs(left, right), 2)
    np.testing.assert_array_equal(l2, left)
    np.testing.assert_array_equal(r2, right)


def test_split_sbs_rejects_odd_width():
    with pytest.raises(ValueError):
        split_sbs(np.zeros((2, 5, 3), dtype=np.uint8), 2)


def test_split_sbs_rejects_eyes_3():
    with pytest.raises(ValueError):
        split_sbs(np.zeros((2, 4, 3), dtype=np.uint8), 3)


def test_to_rgba_shape_alpha_and_rgb():
    rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    rgb[..., 0] = 7
    out = to_rgba(rgb)
    assert out.shape == (4, 6, 4)
    assert (out[..., 3] == 255).all()
    np.testing.assert_array_equal(out[..., :3], rgb)


def test_camera_decoder_decodes_sbs_jpeg():
    dec = CameraDecoder(FakeSubscriber(FakeFrame(1, 1.0, make_sbs_jpeg(40, 20), eyes=2)))
    assert dec.step() is True
    assert dec.step() is False
    out = dec.get()
    assert len(out) == 6
    left, right, t_cap, seq, projection, orientation = out
    assert projection == "rect"  # FakeFrame has no projection: a normal camera image
    assert orientation is None
    assert left.shape == (20, 20, 4) and right.shape == (20, 20, 4)
    assert left[..., 0].mean() > 200
    assert right[..., 2].mean() > 200
    assert seq == 1 and t_cap == 1.0


def test_is_stale_old_and_fresh():
    assert is_stale(FAKE_NOW - 10.0, FAKE_NOW, max_age_s=0.5) is True
    assert is_stale(FAKE_NOW, FAKE_NOW, max_age_s=0.5) is False


class FakeLayer:
    def __init__(self):
        self.submit_calls = []
        self.visible = []
        self.removed = 0

    def submit(self, left, right):
        self.submit_calls.append((left, right))

    def set_visible(self, v):
        self.visible.append(v)

    def remove(self):
        self.removed += 1


class FakeDecoder:
    def __init__(self):
        self.frame = None

    def get(self):
        return self.frame


def build_layer(monkeypatch, decoder):
    made = []
    layers = []
    layer = CameraQuadLayer(
        session=None, decoder=decoder,
        distance_m=1.5, size_m=1.0,
        upload=lambda a: a, max_age_s=0.5, clock=lambda: FAKE_NOW,
    )

    def fake_make(w, h):
        new_layer = FakeLayer()
        layers.append(new_layer)
        made.append((w, h))
        return new_layer

    monkeypatch.setattr(layer, "_make_layer", fake_make)
    return layer, made, layers


def test_quad_layer_lazy_and_submit_once_per_seq(monkeypatch):
    dec = FakeDecoder()
    layer, made, layers = build_layer(monkeypatch, dec)
    layer.tick()
    assert made == [] and layers == []
    left = np.zeros((10, 20, 4), dtype=np.uint8)
    dec.frame = (left, left, FAKE_NOW, 1)
    layer.tick()
    assert made == [(20, 10)]
    assert len(layers[0].submit_calls) == 1
    layer.tick()
    assert len(layers[0].submit_calls) == 1
    dec.frame = (left, left, FAKE_NOW, 2)
    layer.tick()
    assert len(layers[0].submit_calls) == 2


def test_quad_layer_stale_hides_once_and_recovers(monkeypatch):
    dec = FakeDecoder()
    layer, _, layers = build_layer(monkeypatch, dec)
    left = np.zeros((10, 20, 4), dtype=np.uint8)
    dec.frame = (left, left, FAKE_NOW, 1)
    layer.tick()
    dec.frame = (left, left, FAKE_NOW - 10.0, 2)
    layer.tick()
    layer.tick()
    layer.tick()
    assert layers[0].visible == [False]
    dec.frame = (left, left, FAKE_NOW, 3)
    layer.tick()
    assert layers[0].visible == [False, True]
    assert len(layers[0].submit_calls) == 2


def test_quad_layer_resolution_change_recreates(monkeypatch):
    dec = FakeDecoder()
    layer, made, layers = build_layer(monkeypatch, dec)
    left = np.zeros((10, 20, 4), dtype=np.uint8)
    dec.frame = (left, left, FAKE_NOW, 1)
    layer.tick()
    right = np.zeros((12, 30, 4), dtype=np.uint8)
    dec.frame = (right, right, FAKE_NOW, 2)
    layer.tick()
    assert made == [(20, 10), (30, 12)]
    assert layers[0] is not layers[1]
    assert layers[0].removed == 1
    assert len(layers[1].submit_calls) == 1


def test_decode_jpeg_returns_rgb_array():
    img = Image.new("RGB", (8, 6), (220, 30, 30))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    arr = decode_jpeg(buf.getvalue())
    assert arr.shape == (6, 8, 3)
    assert arr[3, 4, 0] > 200


def test_decoder_bad_jpeg_marks_seq_seen():
    dec = CameraDecoder(FakeSubscriber(FakeFrame(1, 1.0, b"not a jpeg", eyes=2)))
    assert dec.step() is False
    assert dec.get() is None
    assert dec.step() is False
    assert dec.get() is None


def test_decoder_start_stop_thread():
    import time
    dec = CameraDecoder(FakeSubscriber(FakeFrame(1, 1.0, make_sbs_jpeg(40, 20), eyes=2)))
    dec.start()
    thread = dec._thread
    deadline = time.time() + 1.0
    while dec.get() is None and time.time() < deadline:
        time.sleep(0.01)
    assert dec.get() is not None
    dec.start()
    assert dec._thread is thread
    dec.stop()
    assert dec._thread is None
