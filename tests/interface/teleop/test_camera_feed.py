import base64
import io
import json
import socket
import time

import pytest

from interface.teleop.camera_feed import (
    CameraFrame,
    CameraRelay,
    CameraSubscriber,
    FrameStats,
    VideohubSource,
    compose_sbs,
    jpeg_from_sim_message,
    jpeg_size,
)

Image = pytest.importorskip("PIL.Image")


def make_jpeg(width=64, height=36, color=(200, 30, 30)):
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_jpeg_size_reads_the_sof_marker():
    assert jpeg_size(make_jpeg(1920, 1080)) == (1920, 1080)
    assert jpeg_size(make_jpeg(33, 17)) == (33, 17)


def test_jpeg_size_rejects_non_jpeg():
    assert jpeg_size(b"") is None
    assert jpeg_size(b"\x89PNG\r\n\x1a\n" + b"\0" * 20) is None
    assert jpeg_size(b"\xff\xd8\xff") is None


def test_frame_roundtrip_through_parts():
    jpeg = make_jpeg()
    frame = CameraFrame(7, 123.5, "videohub", jpeg, 64, 36)
    back = CameraFrame.from_parts(frame.to_parts())
    assert back == frame


def test_from_parts_rejects_foreign_messages():
    with pytest.raises(ValueError):
        CameraFrame.from_parts([b"other", b"{}", b""])


class FakeVideoClient:
    def __init__(self, replies):
        self.replies = list(replies)

    def GetImageSample(self):
        return self.replies.pop(0)


def test_videohub_forwards_only_new_frames_and_counts_errors():
    a, b = make_jpeg(color=(10, 10, 10)), make_jpeg(color=(250, 250, 250))
    source = VideohubSource(client=FakeVideoClient(
        [(0, list(a)), (0, list(a)), (3104, []), (0, list(b)), (0, list(b))]))
    source.open()  # with an injected client this must not touch DDS
    out = [source.read() for _ in range(5)]
    assert out == [a, None, None, b, None]
    assert source.errors == 1 and source.last_error == 3104


def test_sim_message_base64_and_named_key():
    a, b = make_jpeg(color=(1, 2, 3)), make_jpeg(color=(9, 9, 9))
    msg = {"timestamps": {}, "images": {"ego_view": base64.b64encode(a).decode(),
                                        "wrist": b}}
    assert jpeg_from_sim_message(msg, "ego_view") == a
    assert jpeg_from_sim_message(msg, "wrist") == b
    assert jpeg_from_sim_message(msg) == a  # first key in sorted order
    assert jpeg_from_sim_message({"images": {}}) is None


def test_frame_stats_fps_gap_and_age():
    stats = FrameStats(window_s=10.0)
    for i in range(16):
        stats.add(100.0 + i / 15.0, age_s=0.020)
    stats.add(100.0 + 1.5, age_s=0.040)  # 0.5 s hole
    assert stats.fps() == pytest.approx(16 / 1.5, rel=1e-6)
    assert stats.take_max_gap() == pytest.approx(0.5)
    assert stats.take_max_gap() == 0.0
    median, p95 = stats.age_ms()
    assert median == pytest.approx(20.0) and p95 == pytest.approx(40.0)


class ListSource:
    name = "fake"

    def __init__(self, frames):
        self.frames = list(frames)

    def open(self):
        pass

    def read(self):
        return self.frames.pop(0) if self.frames else None

    def close(self):
        pass


def test_relay_to_subscriber_over_zmq():
    pytest.importorskip("zmq")
    port = free_port()
    jpegs = [make_jpeg(color=(i * 40, 0, 0)) for i in range(5)]
    relay = CameraRelay(ListSource([]), port=port)
    relay.open()
    sub = CameraSubscriber(f"tcp://127.0.0.1:{port}").start()
    try:
        # PUB/SUB drops what is sent before the subscription is up: keep sending until it lands
        deadline = time.time() + 5.0
        while sub.latest() is None and time.time() < deadline:
            relay.source.frames.append(jpegs[0])
            relay.step()
            time.sleep(0.05)
        assert sub.latest() is not None
        relay.source.frames.extend(jpegs[1:])
        for _ in range(4):
            relay.step()
            time.sleep(0.01)
        deadline = time.time() + 2.0
        while sub.latest().jpeg != jpegs[-1] and time.time() < deadline:
            time.sleep(0.01)
        frame = sub.latest()
        assert frame.jpeg == jpegs[-1]
        assert (frame.width, frame.height) == (64, 36)
        assert frame.source == "fake"
        assert frame.seq == relay.seq - 1
        assert sub.stats.age_ms() is not None
    finally:
        sub.stop()
        relay.close()


def test_compose_sbs_places_each_eye_in_its_half():
    np = pytest.importorskip("numpy")
    left = np.arange(32 * 64 * 3, dtype=np.uint8).reshape(32, 64, 3)
    right = np.full((32, 64, 3), 7, dtype=np.uint8)
    out = compose_sbs(left, right)
    assert out.shape == (32, 128, 3)
    np.testing.assert_array_equal(out[:, :64], left)
    np.testing.assert_array_equal(out[:, 64:], right)


def test_compose_sbs_rejects_different_eye_shapes():
    np = pytest.importorskip("numpy")
    with pytest.raises(ValueError):
        compose_sbs(np.zeros((32, 64, 3), dtype=np.uint8), np.zeros((32, 128, 3), dtype=np.uint8))


def test_frame_roundtrip_with_eyes_2_preserves_payload():
    jpeg = make_jpeg()
    frame = CameraFrame(11, 99.25, "videohub", jpeg, 64, 36, eyes=2)
    back = CameraFrame.from_parts(frame.to_parts())
    assert back.eyes == 2
    assert back.width == 64 and back.height == 36
    assert back.jpeg == jpeg
    assert back == frame


def test_frame_roundtrip_keeps_projection_and_defaults_to_rect():
    jpeg = b"\xff\xd8fake\xff\xd9"
    back = CameraFrame.from_parts(CameraFrame(3, 1.0, "isaac", jpeg, 64, 32, eyes=2,
                                              projection="equirect").to_parts())
    assert back.projection == "equirect"
    assert CameraFrame.from_parts(CameraFrame(4, 1.0, "fake", jpeg, 8, 8).to_parts()).projection == "rect"


def test_from_parts_defaults_eyes_to_1_when_header_lacks_it():
    jpeg = make_jpeg()
    frame = CameraFrame(1, 2.0, "fake", jpeg, 64, 36, eyes=2)
    parts = frame.to_parts()
    header = json.loads(parts[1])
    del header["eyes"]
    parts[1] = json.dumps(header).encode()
    back = CameraFrame.from_parts(parts)
    assert back.eyes == 1
    assert back.jpeg == jpeg


# Same bytes as isaac_robot_sim tests/test_camera_wire.py (FIXTURE): the Isaac simulator defines the
# format on its side (robotsim/camera_wire.py) without importing this module, so this fixture is
# the contract between the two repos. Change both together.
ISAAC_WIRE_FIXTURE = [
    b"cam",
    b'{"seq": 7, "t_capture": 1733300000.25, "source": "isaac", "width": 8192, "height": 2048, '
    b'"eyes": 2, "projection": "equirect", "bytes": 8, "orientation": [1.0, 0.0, 0.0, 0.0]}',
    b"\xff\xd8JPEG\xff\xd9",
]


def test_isaac_wire_fixture():
    frame = CameraFrame.from_parts(ISAAC_WIRE_FIXTURE)
    assert (frame.seq, frame.source, frame.width, frame.height, frame.eyes, frame.projection) == \
        (7, "isaac", 8192, 2048, 2, "equirect")
    assert frame.orientation == (1.0, 0.0, 0.0, 0.0)
    assert frame.to_parts() == ISAAC_WIRE_FIXTURE
