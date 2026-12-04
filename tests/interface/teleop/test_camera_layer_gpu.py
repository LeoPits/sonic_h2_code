"""Decoder-thread upload (GpuUploader), decoder stats and the layer's [Camera] status line."""
import io

import pytest

from interface.teleop.xr.camera_layer import CameraDecoder, CameraQuadLayer, GpuUploader

Image = pytest.importorskip("PIL.Image")
np = pytest.importorskip("numpy")


def make_sbs_jpeg(width=40, height=20):
    half = width // 2
    img = Image.new("RGB", (width, height))
    img.paste(Image.new("RGB", (half, height), (220, 20, 20)), (0, 0))
    img.paste(Image.new("RGB", (half, height), (20, 20, 220)), (half, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class FakeFrame:
    def __init__(self, seq, t_capture, jpeg, eyes=2, projection="equirect"):
        self.seq, self.t_capture, self.jpeg, self.eyes, self.projection = seq, t_capture, jpeg, eyes, projection


class FakeSubscriber:
    def __init__(self, frame):
        self.frame = frame

    def latest(self):
        return self.frame


def test_decoder_uses_upload_and_counts():
    calls = []

    def upload(rgb, eyes):
        calls.append((rgb.shape, eyes))
        return "L", "R"

    sub = FakeSubscriber(FakeFrame(1, 1.0, make_sbs_jpeg(40, 20)))
    dec = CameraDecoder(sub, upload=upload)
    assert dec.step() is True
    assert calls == [((20, 40, 3), 2)]  # the whole SBS image: the uploader splits it on the GPU
    assert dec.get() == ("L", "R", 1.0, 1, "equirect", None)
    sub.frame = FakeFrame(2, 2.0, b"not a jpeg")
    assert dec.step() is False
    stats = dec.take_stats()
    assert stats["decoded"] == 1 and stats["failed"] == 1
    assert stats["decode_s"] >= 0.0 and stats["upload_s"] >= 0.0
    assert dec.take_stats()["decoded"] == 0  # reset after take


class FakeLayer:
    def __init__(self):
        self.submits = 0

    def submit(self, left, right):
        self.submits += 1


class StatsDecoder:
    def __init__(self):
        self.frame = None

    def get(self):
        return self.frame

    def take_stats(self):
        return {"decoded": 3, "failed": 0, "decode_s": 0.03, "upload_s": 0.006}


def test_layer_status_line_every_report_s(monkeypatch):
    lines = []
    dec = StatsDecoder()
    layer = CameraQuadLayer(session=None, decoder=dec, upload=lambda a: a, clock=lambda: 0.0,
                            log=lines.append, report_s=5.0)
    monkeypatch.setattr(layer, "_make_layer", lambda w, h, p="rect": FakeLayer())
    img = np.zeros((4, 8, 4), dtype=np.uint8)
    layer.tick(now=100.0)  # first tick only starts the report window
    for seq, now in ((1, 101.0), (2, 102.0)):
        dec.frame = (img, img, now - 0.02, seq, "equirect")
        layer.tick(now=now)
    dec.frame = (img, img, 90.0, 3, "equirect")  # stale: counted once, layer hidden
    layer.tick(now=103.0)
    layer.tick(now=104.0)
    assert lines == []
    layer.tick(now=105.0)
    assert len(lines) == 1
    line = lines[0]
    assert line.startswith("[Camera] decoded 3 shown 2 stale 1 in 5 s")
    assert "age 20 ms" in line and "decode 10.0 upload 2.0" in line
    assert "layer equirect 8x4" in line


def _cuda_ok():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _cuda_ok(), reason="needs cupy and a CUDA device")
def test_gpu_uploader_splits_adds_alpha_and_rotates():
    up = GpuUploader(slots=2)
    rgb = np.zeros((4, 8, 3), dtype=np.uint8)
    rgb[:, :4] = (200, 10, 10)
    rgb[:, 4:] = (10, 10, 200)
    left, right = up(rgb, 2)
    l, r = left.get(), right.get()
    assert l.shape == (4, 4, 4) and r.shape == (4, 4, 4)
    assert (l[..., 3] == 255).all() and (r[..., 3] == 255).all()
    np.testing.assert_array_equal(l[..., :3], rgb[:, :4])
    np.testing.assert_array_equal(r[..., :3], rgb[:, 4:])
    left2, _ = up(rgb, 2)
    assert left2.data.ptr != left.data.ptr  # next slot: the pair being submitted is not rewritten
    left3, _ = up(rgb, 2)
    assert left3.data.ptr == left.data.ptr
    mono_l, mono_r = up(rgb, 1)  # new shape key: reallocates, both eyes the same image
    assert mono_l is mono_r and mono_l.shape == (4, 8, 4)
    np.testing.assert_array_equal(mono_l.get()[..., :3], rgb)


def test_decoder_prefers_gpu_jpeg_decode():
    class GpuDecodeUploader:
        gpu_decode = True

        def __init__(self):
            self.jpegs = []

        def from_jpeg(self, data, eyes):
            self.jpegs.append((len(data), eyes))
            return "GL", "GR"

        def __call__(self, rgb, eyes):  # must not be used when gpu_decode is True
            raise AssertionError("host path used")

    up = GpuDecodeUploader()
    jpeg = make_sbs_jpeg(40, 20)
    dec = CameraDecoder(FakeSubscriber(FakeFrame(1, 1.0, jpeg)), upload=up)
    assert dec.step() is True
    assert up.jpegs == [(len(jpeg), 2)]
    assert dec.get()[:2] == ("GL", "GR")
    assert dec.take_stats()["decoded"] == 1


def _nvimgcodec_ok():
    if not _cuda_ok():
        return False
    try:
        from nvidia import nvimgcodec  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _nvimgcodec_ok(), reason="needs nvidia-nvimgcodec and a CUDA device")
def test_gpu_uploader_from_jpeg_matches_cpu_decode():
    from interface.teleop.xr.camera_layer import decode_jpeg, split_sbs
    up = GpuUploader(slots=2)
    assert up.gpu_decode
    jpeg = make_sbs_jpeg(64, 32)
    left, right = up.from_jpeg(jpeg, 2)
    ref_l, ref_r = split_sbs(decode_jpeg(jpeg), 2)
    l, r = left.get(), right.get()
    assert l.shape == (32, 32, 4) and (l[..., 3] == 255).all()
    assert np.abs(l[..., :3].astype(int) - ref_l.astype(int)).max() <= 4  # nvjpeg vs libjpeg rounding
    assert np.abs(r[..., :3].astype(int) - ref_r.astype(int)).max() <= 4
    with pytest.raises(Exception):
        up.from_jpeg(b"not a jpeg", 2)
