"""Stereo test pattern on the camera relay port (5570), for --isaac-camera quad without a camera.

Publishes side-by-side JPEG frames (eyes=2) in the camera_feed format, as the real relay and
isaac_robot_sim do. Left eye: blue with "LEFT", right eye: green with "RIGHT"; both have a grid
(10 % steps, to judge size), a white bar sweeping left to right and the frame number.
Ctrl+C stops: within 0.5 s the quad must disappear from the headset (stale frames are hidden).

    docker compose cp sonic_repo/scripts/camera_test_pattern.py sonic:/usr/local/bin/camera_test_pattern.py
    docker compose exec sonic bash -lc 'cd /workspace/sonic_repo; \
        PYTHONPATH=src .venv_quest/bin/python /usr/local/bin/camera_test_pattern.py'
"""

from __future__ import annotations

import argparse
import io
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from interface.teleop.camera_feed import DEFAULT_RELAY_PORT, CameraRelay, compose_sbs


def _font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


class PatternSource:
    name = "pattern"

    def __init__(self, width: int, height: int, hz: float):
        self.w, self.h, self.period = width, height, 1.0 / hz
        self.frame, self._next = 0, 0.0
        self._big, self._small = _font(height // 5), _font(height // 18)

    def open(self) -> None:
        self._next = time.monotonic()

    def close(self) -> None:
        pass

    def _eye(self, label: str, bg: tuple[int, int, int]) -> np.ndarray:
        img = Image.new("RGB", (self.w, self.h), bg)
        d = ImageDraw.Draw(img)
        for i in range(1, 10):
            x, y = self.w * i // 10, self.h * i // 10
            d.line([(x, 0), (x, self.h)], fill=(200, 200, 200), width=1)
            d.line([(0, y), (self.w, y)], fill=(200, 200, 200), width=1)
        d.rectangle([0, 0, self.w - 1, self.h - 1], outline=(255, 255, 0), width=6)
        d.text((self.w // 2, self.h // 2), label, font=self._big, fill="white", anchor="mm")
        d.text((20, 20), f"frame {self.frame}", font=self._small, fill="white")
        x = (self.frame * 8) % self.w
        d.rectangle([x, self.h - 60, x + 24, self.h - 20], fill="white")
        return np.asarray(img)

    def read(self) -> bytes | None:
        now = time.monotonic()
        if now < self._next:
            time.sleep(self._next - now)
        self._next += self.period
        sbs = compose_sbs(self._eye("LEFT", (20, 40, 160)), self._eye("RIGHT", (20, 130, 40)))
        buf = io.BytesIO()
        Image.fromarray(sbs).save(buf, format="JPEG", quality=85)
        self.frame += 1
        return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=DEFAULT_RELAY_PORT)
    ap.add_argument("--res", default="1280x720", help="per-eye resolution WxH")
    ap.add_argument("--hz", type=float, default=30.0)
    args = ap.parse_args()
    w, h = (int(v) for v in args.res.lower().split("x"))

    relay = CameraRelay(PatternSource(w, h, args.hz), port=args.port, poll_hz=1000.0, eyes=2)
    relay.open()
    print(f"[Pattern] publishing {2 * w}x{h} SBS at {args.hz:.0f} Hz on tcp://*:{args.port} "
          "(Ctrl+C stops)", flush=True)
    try:
        relay.run(report_s=5.0, on_report=lambda s: print(f"[Pattern] {s}", flush=True))
    except KeyboardInterrupt:
        pass
    finally:
        relay.close()


if __name__ == "__main__":
    main()
