"""Robot head camera feed: one relay process, any number of local subscribers.

The relay reads the camera and republishes every new frame on a local ZMQ PUB socket
(``tcp://*:5570``). Subscribers (camera test window, the Quest headset layer, later the data
recorder) connect to it and keep only the newest frame. Each message has three parts:

    [b"cam", JSON header, JPEG bytes]

Sources:

- ``videohub``: the real H2. Since the late-2026 firmware the head camera is served by PC1
  (192.168.123.161) through Unitree's DDS RPC service ``videohub`` (API 1001, the same as the
  Go2 ``VideoClient``). Measured on 2026-11-26: one JPEG 1920x1080 fisheye, ~127 kB, about
  15 new frames/s, RPC ~2 ms. The head has a binocular camera, but this firmware serves one
  eye only. The service returns the latest frame on every call, so the relay polls it and
  forwards only frames that changed.
- ``sim``: the MuJoCo simulator's image publisher (``sim.rendering.image_publish``,
  ``tcp://localhost:5555``, msgpack with base64 JPEG images).

The relay needs the Unitree SDK (``.venv_sim``). Subscribers only need ``pyzmq``, so they also
run in ``.venv_quest``.

    python -m interface.teleop.camera_feed test --source videohub --iface enp132s0
    python -m interface.teleop.camera_feed relay --source sim
    python -m interface.teleop.camera_feed view
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
from dataclasses import dataclass, field
import json
import threading
import time
from typing import Any, Callable

DEFAULT_RELAY_PORT = 5570
DEFAULT_RELAY_ENDPOINT = f"tcp://127.0.0.1:{DEFAULT_RELAY_PORT}"
DEFAULT_SIM_ENDPOINT = "tcp://127.0.0.1:5555"
TOPIC = b"cam"


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------
def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) read from the JPEG SOF marker, without decoding; None if not a JPEG."""
    if len(data) < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return None
    i, n = 2, len(data)
    while i + 4 <= n:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker == 0xFF:
            i += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        seg_len = int.from_bytes(data[i + 2:i + 4], "big")
        # SOF0..SOF15, except DHT (C4), JPG (C8) and DAC (CC)
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if i + 9 > n:
                return None
            height = int.from_bytes(data[i + 5:i + 7], "big")
            width = int.from_bytes(data[i + 7:i + 9], "big")
            return width, height
        if marker == 0xDA:  # start of scan before any SOF
            return None
        i += 2 + seg_len
    return None


def compose_sbs(left, right):
    """Full side-by-side: (H,W,C)+(H,W,C) -> (H,2W,C); left eye = left half (UV u in [0,0.5))."""
    if tuple(left.shape) != tuple(right.shape):
        raise ValueError(f"eye shapes differ: {tuple(left.shape)} vs {tuple(right.shape)}")
    if hasattr(left, "is_cuda"):            # torch tensors (GPU or CPU)
        import torch
        return torch.cat((left, right), dim=1)
    import numpy as np
    return np.hstack((left, right))


@dataclass
class CameraFrame:
    seq: int
    t_capture: float  # host wall-clock time when the relay got the frame from its source
    source: str
    jpeg: bytes
    width: int = 0
    height: int = 0
    eyes: int = 1  # 1 = mono; 2 = left/right side by side (not served by the current firmware)
    # "rect": a normal camera image (shown on a quad); "equirect": a 360x180 panorama per eye
    # (Isaac omni-directional stereo, shown on a sphere around the operator)
    projection: str = "rect"
    # Optional (w, x, y, z): rotation of the image frame (x forward = image centre, y left, z up)
    # relative to the robot heading frame (pelvis yaw only, z up) at render time. Sent by Isaac for
    # panoramas, so the headset can keep the sphere world-fixed while the robot head moves.
    orientation: tuple[float, float, float, float] | None = None

    def header(self) -> dict[str, Any]:
        h = {"seq": self.seq, "t_capture": self.t_capture, "source": self.source,
             "width": self.width, "height": self.height, "eyes": self.eyes,
             "projection": self.projection, "bytes": len(self.jpeg)}
        if self.orientation is not None:
            h["orientation"] = [float(v) for v in self.orientation]
        return h

    def to_parts(self) -> list[bytes]:
        return [TOPIC, json.dumps(self.header()).encode(), self.jpeg]

    @classmethod
    def from_parts(cls, parts: list[bytes]) -> "CameraFrame":
        if len(parts) != 3 or parts[0] != TOPIC:
            raise ValueError(f"not a camera message ({len(parts)} parts)")
        h = json.loads(parts[1])
        return cls(seq=int(h["seq"]), t_capture=float(h["t_capture"]), source=str(h["source"]),
                   jpeg=bytes(parts[2]), width=int(h.get("width", 0)),
                   height=int(h.get("height", 0)), eyes=int(h.get("eyes", 1)),
                   projection=str(h.get("projection", "rect")),
                   orientation=(tuple(float(v) for v in h["orientation"])
                                if h.get("orientation") is not None else None))


@dataclass
class FrameStats:
    """Rolling frame rate, gaps and frame age over the last ``window_s`` seconds."""
    window_s: float = 5.0
    _arrivals: deque = field(default_factory=deque)
    _ages: deque = field(default_factory=deque)
    total: int = 0
    max_gap_s: float = 0.0
    _last: float | None = None

    def add(self, now: float, age_s: float | None = None) -> None:
        if self._last is not None:
            self.max_gap_s = max(self.max_gap_s, now - self._last)
        self._last = now
        self.total += 1
        self._arrivals.append(now)
        self._ages.append(age_s)
        while self._arrivals and now - self._arrivals[0] > self.window_s:
            self._arrivals.popleft()
            self._ages.popleft()

    def fps(self, now: float | None = None) -> float:
        if len(self._arrivals) < 2:
            return 0.0
        end = self._arrivals[-1] if now is None else now
        span = end - self._arrivals[0]
        return (len(self._arrivals) - 1) / span if span > 0 else 0.0

    def age_ms(self) -> tuple[float, float] | None:
        ages = sorted(a for a in self._ages if a is not None)
        if not ages:
            return None
        return 1000 * ages[len(ages) // 2], 1000 * ages[min(len(ages) - 1, int(0.95 * len(ages)))]

    def take_max_gap(self) -> float:
        gap, self.max_gap_s = self.max_gap_s, 0.0
        return gap

    def summary(self) -> str:
        text = f"{self.fps():5.1f} fps, total {self.total}, max gap {1000 * self.take_max_gap():.0f} ms"
        age = self.age_ms()
        if age is not None:
            text += f", age median {age[0]:.0f} / p95 {age[1]:.0f} ms"
        return text


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
class VideohubSource:
    """Real H2 head camera through the DDS RPC service ``videohub`` (PC1)."""

    name = "videohub"

    def __init__(self, iface: str = "enp132s0", domain: int = 0, timeout_s: float = 1.0,
                 client: Any = None):
        self._iface, self._domain, self._timeout = iface, domain, timeout_s
        self._client = client
        self._last_key: tuple | None = None
        self.errors = 0
        self.last_error: int | None = None

    def open(self) -> None:
        if self._client is not None:
            return
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        from unitree_sdk2py.go2.video.video_client import VideoClient

        ChannelFactoryInitialize(self._domain, self._iface)
        client = VideoClient()
        client.SetTimeout(self._timeout)
        client.Init()
        self._client = client

    def read(self) -> bytes | None:
        """The newest JPEG if it differs from the previous one, else None."""
        code, data = self._client.GetImageSample()
        if code != 0 or not data:
            self.errors += 1
            self.last_error = code
            return None
        jpeg = bytes(data)
        # The service repeats the same frame until the camera delivers a new one
        key = (len(jpeg), jpeg[-4096:])
        if key == self._last_key:
            return None
        self._last_key = key
        return jpeg

    def close(self) -> None:
        self._client = None


def jpeg_from_sim_message(msg: dict, key: str | None = None) -> bytes | None:
    """The JPEG bytes of one camera in a ``sim.rendering.sensor_server`` message."""
    images = msg.get("images") or {}
    if not images:
        return None
    if key is None:
        key = sorted(images)[0]
    value = images.get(key)
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, str):
        return base64.b64decode(value)
    return None


class SimSource:
    """The simulator's camera publisher (msgpack, base64 JPEG)."""

    name = "sim"

    def __init__(self, endpoint: str = DEFAULT_SIM_ENDPOINT, key: str | None = None,
                 timeout_s: float = 0.2):
        self._endpoint, self._key, self._timeout_ms = endpoint, key, int(1000 * timeout_s)
        self._ctx = self._sock = None

    def open(self) -> None:
        import zmq

        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.SUB)
        self._sock.setsockopt(zmq.SUBSCRIBE, b"")
        self._sock.setsockopt(zmq.RCVHWM, 2)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.connect(self._endpoint)

    def read(self) -> bytes | None:
        import msgpack

        if not self._sock.poll(self._timeout_ms):
            return None
        data = None
        while self._sock.poll(0):  # drain: keep only the newest message
            data = self._sock.recv()
        data = data if data is not None else self._sock.recv()
        return jpeg_from_sim_message(msgpack.unpackb(data, raw=False), self._key)

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None


# ---------------------------------------------------------------------------
# Relay and subscriber
# ---------------------------------------------------------------------------
class CameraRelay:
    """Polls a source and publishes each new frame on ``tcp://*:port``."""

    def __init__(self, source: Any, port: int = DEFAULT_RELAY_PORT, poll_hz: float = 60.0,
                 clock: Callable[[], float] = time.time, eyes: int = 1):
        self.source, self.port, self.poll_hz, self._clock = source, port, poll_hz, clock
        self.eyes = eyes
        self.stats = FrameStats()
        self.seq = 0
        self._sock = None
        self._stop = threading.Event()

    def open(self) -> None:
        import zmq

        self.source.open()
        self._sock = zmq.Context.instance().socket(zmq.PUB)
        # A full PUB queue drops the NEWEST message: keep room for a burst (8 x ~130 kB)
        self._sock.setsockopt(zmq.SNDHWM, 8)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.bind(f"tcp://*:{self.port}")

    def step(self) -> CameraFrame | None:
        import zmq

        jpeg = self.source.read()
        if not jpeg:
            return None
        now = self._clock()
        size = jpeg_size(jpeg) or (0, 0)
        frame = CameraFrame(self.seq, now, self.source.name, jpeg, size[0], size[1], eyes=self.eyes)
        self.seq += 1
        self.stats.add(now)
        try:
            self._sock.send_multipart(frame.to_parts(), flags=zmq.NOBLOCK)
        except zmq.Again:
            pass
        return frame

    def run(self, report_s: float = 5.0, on_report: Callable[[str], None] = print) -> None:
        period = 1.0 / self.poll_hz
        next_report = time.monotonic() + report_s
        while not self._stop.is_set():
            t0 = time.monotonic()
            self.step()
            if t0 >= next_report:
                errors = getattr(self.source, "errors", 0)
                on_report(f"[camera relay] {self.source.name}: {self.stats.summary()}"
                          + (f", source errors {errors} (last code {self.source.last_error})"
                             if errors else ""))
                next_report = t0 + report_s
            self._stop.wait(max(0.0, period - (time.monotonic() - t0)))

    def stop(self) -> None:
        self._stop.set()

    def close(self) -> None:
        self.stop()
        if self._sock is not None:
            self._sock.close()
            self._sock = None
        self.source.close()


class CameraSubscriber:
    """Background SUB thread that keeps the newest frame of the relay."""

    def __init__(self, endpoint: str = DEFAULT_RELAY_ENDPOINT,
                 clock: Callable[[], float] = time.time):
        self.endpoint, self._clock = endpoint, clock
        self.stats = FrameStats()
        self._latest: CameraFrame | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "CameraSubscriber":
        self._thread = threading.Thread(target=self._run, name="camera-sub", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        import zmq

        sock = zmq.Context.instance().socket(zmq.SUB)
        sock.setsockopt(zmq.SUBSCRIBE, TOPIC)
        sock.setsockopt(zmq.RCVHWM, 4)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(self.endpoint)
        try:
            while not self._stop.is_set():
                if not sock.poll(100):
                    continue
                try:
                    frame = CameraFrame.from_parts(sock.recv_multipart())
                except ValueError:
                    continue
                now = self._clock()
                with self._lock:
                    self._latest = frame
                    self.stats.add(now, now - frame.t_capture)
        finally:
            sock.close()

    def latest(self) -> CameraFrame | None:
        with self._lock:
            return self._latest

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def make_source(args: argparse.Namespace) -> Any:
    if args.source == "videohub":
        return VideohubSource(iface=args.iface, domain=args.domain)
    return SimSource(endpoint=args.sim_endpoint, key=args.sim_key)


def view(endpoint: str, save_dir: str | None = None, headless: bool = False,
         duration_s: float = 0.0) -> None:
    """Show the newest frame with its statistics (q quits, s saves the current JPEG)."""
    sub = CameraSubscriber(endpoint).start()
    t_end = time.monotonic() + duration_s if duration_s > 0 else None
    last_seq, next_report = -1, time.monotonic() + 5.0
    print(f"[camera view] {endpoint}" + ("" if headless else ": q quits, s saves the frame"))
    try:
        if not headless:
            import cv2
            import numpy as np
        while t_end is None or time.monotonic() < t_end:
            frame = sub.latest()
            if time.monotonic() >= next_report:
                print(f"[camera view] {sub.stats.summary()}"
                      + (f", {frame.width}x{frame.height} {len(frame.jpeg) // 1024} kB {frame.source}"
                         if frame else ", no frame yet"), flush=True)
                next_report = time.monotonic() + 5.0
            if headless:
                time.sleep(0.05)
                continue
            if frame is not None and frame.seq != last_seq:
                last_seq = frame.seq
                img = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    scale = min(1.0, 1280 / img.shape[1])
                    if scale < 1.0:
                        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    age = sub.stats.age_ms()
                    if frame.eyes == 2:
                        # side-by-side stereo: divider between the two eyes
                        cv2.line(img, (img.shape[1] // 2, 0), (img.shape[1] // 2, img.shape[0]),
                                 (0, 255, 0), 2)
                    text = (f"{frame.source} {frame.width}x{frame.height}  {sub.stats.fps():.1f} fps"
                            + (f"  age {age[0]:.0f} ms" if age else "")
                            + ("  SBS" if frame.eyes == 2 else ""))
                    cv2.putText(img, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
                    cv2.putText(img, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.imshow("H2 head camera", img)
            key = cv2.waitKey(10) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s") and frame is not None and save_dir:
                import os

                os.makedirs(save_dir, exist_ok=True)
                path = os.path.join(save_dir, time.strftime("cam-%Y%m%d-%H%M%S.jpg"))
                with open(path, "wb") as f:
                    f.write(frame.jpeg)
                print(f"[camera view] saved {path}")
    except KeyboardInterrupt:
        pass
    finally:
        sub.stop()
        print(f"[camera view] final: {sub.stats.summary()}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("relay", "test"):
        p = sub.add_parser(name, help="read the camera and publish it" if name == "relay"
                           else "relay + viewer in one process (no headset)")
        p.add_argument("--source", choices=("videohub", "sim"), default="videohub")
        p.add_argument("--iface", default="enp132s0", help="robot Ethernet interface (videohub)")
        p.add_argument("--domain", type=int, default=0, help="DDS domain (videohub)")
        p.add_argument("--sim-endpoint", default=DEFAULT_SIM_ENDPOINT)
        p.add_argument("--sim-key", default=None, help="camera name in the sim message")
        p.add_argument("--port", type=int, default=DEFAULT_RELAY_PORT)
        p.add_argument("--poll-hz", type=float, default=60.0)
        p.add_argument("--eyes", type=int, choices=(1, 2), default=1)
    for p in (sub.add_parser("view", help="show the relay output"), sub.choices["test"]):
        p.add_argument("--endpoint", default=None)
        p.add_argument("--save-dir", default="/data/logs/camera")
        p.add_argument("--headless", action="store_true", help="statistics only, no window")
        p.add_argument("--duration", type=float, default=0.0, help="seconds (0 = until q/Ctrl+C)")
    args = parser.parse_args(argv)

    if args.cmd == "view":
        view(args.endpoint or DEFAULT_RELAY_ENDPOINT, args.save_dir, args.headless, args.duration)
        return

    relay = CameraRelay(make_source(args), port=args.port, poll_hz=args.poll_hz, eyes=args.eyes)
    relay.open()
    print(f"[camera relay] {relay.source.name} -> tcp://*:{args.port}", flush=True)
    if args.cmd == "relay":
        try:
            relay.run()
        except KeyboardInterrupt:
            pass
        finally:
            relay.close()
        return
    thread = threading.Thread(target=relay.run, name="camera-relay", daemon=True)
    thread.start()
    try:
        view(args.endpoint or f"tcp://127.0.0.1:{args.port}", args.save_dir, args.headless,
             args.duration)
    finally:
        relay.stop()  # the relay thread owns the sockets until it has left run()
        thread.join(timeout=2.0)
        relay.close()


if __name__ == "__main__":
    main()
