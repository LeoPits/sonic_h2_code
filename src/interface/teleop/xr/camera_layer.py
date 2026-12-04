"""Camera decoding helpers and async decoder for SBS stereo input."""
from __future__ import annotations

import logging
import math
import os
import threading
import time

logger = logging.getLogger(__name__)

_IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)

# Robot / image frame (x forward = image centre, y left, z up) -> OpenXR stage space (x right, y up,
# -z forward). Row i = OpenXR axis i in robot coordinates. A proper rotation (det +1).
_ROBOT_TO_XR = ((0.0, -1.0, 0.0),
                (0.0, 0.0, 1.0),
                (-1.0, 0.0, 0.0))


def _quat_to_matrix(q):
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return ((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
            (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
            (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)))


def _matrix_to_quat(m):
    """(w, x, y, z) of a rotation matrix, w >= 0 (Shepperd's method)."""
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = (0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = 2.0 * math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2])
        q = ((m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s)
    elif m[1][1] > m[2][2]:
        s = 2.0 * math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2])
        q = ((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1])
        q = ((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s)
    return tuple(-v for v in q) if q[0] < 0 else q


def _matmul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def _transpose(a):
    return tuple(tuple(a[j][i] for j in range(3)) for i in range(3))


def pano_layer_quat(orientation=None, heading_yaw_rad: float = 0.0):
    """OpenXR orientation (w, x, y, z) of the EquirectLayer that keeps the panorama world-fixed.

    orientation: the frame's image orientation relative to the robot heading frame (robot axes,
    see CameraFrame.orientation); None = the image looks straight along the heading.
    heading_yaw_rad: yaw about +y (OpenXR) of the operator's heading at VR_3PT calibration, i.e.
    the stage direction that corresponds to the robot heading (0 = -z, positive = to the left).

    The sphere is rotated by the camera's own rotation: when the robot head turns 30 deg left
    following the headset, the image centre is drawn 30 deg to the left, where the operator looks,
    instead of straight ahead (which showed the world turned twice as much). Torso sway and head
    pitch cancel the same way; only the joystick turn (robot heading) still turns the world.
    """
    r = _quat_to_matrix(orientation if orientation is not None else _IDENTITY_QUAT)
    r_xr = _matmul(_matmul(_ROBOT_TO_XR, r), _transpose(_ROBOT_TO_XR))
    c, s = math.cos(heading_yaw_rad), math.sin(heading_yaw_rad)
    yaw = ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))
    return _matrix_to_quat(_matmul(yaw, r_xr))


def pano_comp_from_env(value: str | None = None) -> bool:
    """QUEST_PANO_COMP=0 turns the sphere compensation off (sphere fixed at -z, as before)."""
    value = value if value is not None else os.environ.get("QUEST_PANO_COMP", "1")
    return value.strip().lower() not in ("0", "off", "false", "no")


def heading_yaw_from_head_xyzw(pose) -> float:
    """Yaw about +y (OpenXR stage) of a headset pose [x, y, z, qx, qy, qz, qw]: 0 = facing -z."""
    qx, qy, qz, qw = (float(v) for v in pose[3:7])
    m = _quat_to_matrix((qw, qx, qy, qz))
    fx, fz = -m[0][2], -m[2][2]  # forward = R @ (0, 0, -1)
    if fx * fx + fz * fz < 1e-8:  # looking straight up/down: no heading
        return 0.0
    return math.atan2(-fx, -fz)


def split_sbs(img, eyes: int):
    """Split an SBS image into left/right eye halves (same image for mono)."""
    width = img.shape[1]
    if eyes == 1:
        return img, img
    if eyes == 2:
        if width % 2:
            raise ValueError("SBS width must be even")
        return img[:, :width // 2], img[:, width // 2:]
    raise ValueError("eyes must be 1 or 2")


def to_rgba(rgb):
    """Add an alpha=255 channel to an (H, W, 3) RGB image."""
    import numpy as np
    height, width, _ = rgb.shape
    out = np.empty((height, width, 4), dtype=np.uint8)
    out[..., :3] = rgb
    out[..., 3] = 255
    return out


def decode_jpeg(data):
    """Decode JPEG bytes to an (H, W, 3) RGB array (CPU, libjpeg-turbo via Pillow)."""
    from io import BytesIO
    from PIL import Image
    import numpy as np
    img = Image.open(BytesIO(data))
    if img.mode != "RGB":  # camera JPEGs are already RGB: skip the extra full-image copy
        img = img.convert("RGB")
    return np.asarray(img)


class GpuUploader:
    """Decoder-thread GPU path: JPEG or RGB SBS -> left/right RGBA cupy arrays, ready for layer.submit.

    Before this, the decoder thread decoded with PIL (~45 ms at 8192x2048) and padded RGBA with numpy
    (~54 ms), and the render thread did cupy.asarray() of the two host images on every new frame;
    the headset fell from ~72 to ~30 fps. Now:
    - from_jpeg(): nvjpeg (nvidia-nvimgcodec) decodes straight into GPU memory (~9 ms at 8192x2048,
      2026-12-04); used when the package is installed (Dockerfile, .venv_quest);
    - __call__(rgb): host RGB through a reused pinned buffer (when nvimgcodec is missing).
    Either way alpha is added on the GPU on a private stream and the output rotates over `slots`
    buffer pairs, so the decoder never writes the pair the layer is submitting (submit copies
    synchronously, and a pair is reused only `slots` frames later). Call from one thread only.
    """

    def __init__(self, slots: int = 3, gpu_decode: bool = True):
        import cupy as cp
        self.cp = cp
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.slots = slots
        self._key = None
        self._slot = 0
        self._pinned_shape = None
        self._nvdec = None
        self._nv_img = None
        if gpu_decode:
            try:
                from nvidia import nvimgcodec
                self._nvdec = nvimgcodec.Decoder()
            except Exception as exc:  # package missing or no nvjpeg backend: host decode + upload
                logger.warning("nvimgcodec unavailable (%r): JPEG decoded on the CPU", exc)

    @property
    def gpu_decode(self) -> bool:
        return self._nvdec is not None

    def _out_pair(self, shape, eyes):
        """Next output pair for an (H, W, 3) SBS/mono image, (re)allocated when the shape changes."""
        cp = self.cp
        if self._key != (shape, eyes):
            height, width, _ = shape
            eye_w = width // 2 if eyes == 2 else width
            self._out = [[cp.full((height, eye_w, 4), 255, dtype=cp.uint8) for _ in range(eyes)]
                         for _ in range(self.slots)]
            self._key = (shape, eyes)
        pair = self._out[self._slot]
        self._slot = (self._slot + 1) % self.slots
        return pair

    def _fill(self, dev_rgb, eyes):
        """Copy RGB (device) into the next RGBA pair on self.stream, wait, return (left, right)."""
        pair = self._out_pair(tuple(dev_rgb.shape), eyes)
        with self.stream:
            if eyes == 2:
                half = dev_rgb.shape[1] // 2
                pair[0][..., :3] = dev_rgb[:, :half]
                pair[1][..., :3] = dev_rgb[:, half:]
            else:
                pair[0][..., :3] = dev_rgb
        self.stream.synchronize()  # decoder thread: the layer gets finished arrays
        return (pair[0], pair[1]) if eyes == 2 else (pair[0], pair[0])

    def from_jpeg(self, data: bytes, eyes: int):
        """Decode JPEG bytes on the GPU (nvjpeg) and return (left_rgba, right_rgba)."""
        if eyes not in (1, 2):
            raise ValueError("eyes must be 1 or 2")
        # Decode on our own stream: synchronizing the legacy default stream instead waited for all
        # blocking-stream GPU work of the process (Televiz rendering), ~55 ms per frame in a session
        # against ~7 ms for the decode itself. The previous Image buffer is reused: _fill copies out
        # of it synchronously, so nothing reads it when the next decode overwrites it.
        img = self._nvdec.decode(data, image=self._nv_img, cuda_stream=self.stream.ptr)
        if img is None:
            raise ValueError("nvimgcodec could not decode the frame")
        self._nv_img = img
        dev_rgb = self.cp.asarray(img)  # zero-copy (H, W, 3) uint8 view, ordered on self.stream
        if eyes == 2 and dev_rgb.shape[1] % 2:
            raise ValueError("SBS width must be even")
        return self._fill(dev_rgb, eyes)

    def __call__(self, rgb, eyes: int):
        """Return (left_rgba, right_rgba) cupy arrays for a host (H, W, 3) SBS (eyes=2) or mono image."""
        import numpy as np
        cp = self.cp
        if self._pinned_shape != rgb.shape:
            n = rgb.shape[0] * rgb.shape[1] * 3
            self._pinned_mem = cp.cuda.alloc_pinned_memory(n)
            self._host = np.frombuffer(self._pinned_mem, np.uint8, n).reshape(rgb.shape)
            self._dev_rgb = cp.empty(rgb.shape, dtype=cp.uint8)
            self._pinned_shape = rgb.shape
        np.copyto(self._host, rgb)
        with self.stream:
            self._dev_rgb.set(self._host, stream=self.stream)
        return self._fill(self._dev_rgb, eyes)


def make_gpu_uploader():
    """GpuUploader, or None (with a log line) when cupy/CUDA is not usable: the layer then uploads."""
    try:
        uploader = GpuUploader()
        uploader.cp.cuda.runtime.getDeviceCount()
        print(f"[Quest] camera frames: {'GPU (nvjpeg)' if uploader.gpu_decode else 'CPU (PIL)'} decode, "
              "GPU upload in the decoder thread", flush=True)
        return uploader
    except Exception as exc:
        logger.warning("GPU upload in the decoder thread unavailable (%r): render-thread upload", exc)
        return None


def is_stale(frame_time: float, now: float, max_age_s: float = 0.5) -> bool:
    """True if the frame is older than max_age_s relative to now."""
    return (now - frame_time) > max_age_s


class CameraDecoder:
    """Decodes the newest frame from a subscriber in a background thread."""

    def __init__(self, subscriber, upload=None):
        """upload: optional GpuUploader; then get() returns cupy RGBA arrays made in this thread
        (decoded on the GPU too when the uploader has nvjpeg; decode ms then include the RGBA fill)."""
        self._sub = subscriber
        self._upload = upload
        self._lock = threading.Lock()
        self._latest = None
        self._last_seq = None
        self._stop = threading.Event()
        self._thread = None
        self.stats = {"decoded": 0, "failed": 0, "decode_s": 0.0, "upload_s": 0.0}

    def step(self) -> bool:
        """Decode the latest frame; True if a new frame was stored."""
        f = self._sub.latest()
        if f is None:
            return False
        if f.seq == self._last_seq:
            return False
        try:
            t0 = time.perf_counter()
            if self._upload is not None and getattr(self._upload, "gpu_decode", False):
                left, right = self._upload.from_jpeg(f.jpeg, f.eyes)  # decode + RGBA on the GPU
                t1 = t2 = time.perf_counter()
            else:
                rgb = decode_jpeg(f.jpeg)
                t1 = time.perf_counter()
                if self._upload is not None:
                    left, right = self._upload(rgb, f.eyes)
                else:
                    left, right = split_sbs(rgb, f.eyes)
                    left, right = to_rgba(left), to_rgba(right)
                t2 = time.perf_counter()
        except Exception:
            logger.warning("failed to decode frame seq=%s", f.seq, exc_info=True)
            with self._lock:
                self._last_seq = f.seq
                self.stats["failed"] += 1
            return False
        with self._lock:
            self._latest = (left, right, f.t_capture, f.seq, getattr(f, "projection", "rect"),
                            getattr(f, "orientation", None))
            self._last_seq = f.seq
            self.stats["decoded"] += 1
            self.stats["decode_s"] += t1 - t0
            self.stats["upload_s"] += t2 - t1
        return True

    def take_stats(self) -> dict:
        """Counters since the previous call (then reset)."""
        with self._lock:
            out = dict(self.stats)
            self.stats = {"decoded": 0, "failed": 0, "decode_s": 0.0, "upload_s": 0.0}
        return out

    def start(self):
        """Start the background thread; no-op if it is already alive."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        """Signal the thread to stop; detach after join only if it is dead."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
            if not self._thread.is_alive():
                self._thread = None

    def _run(self):
        while not self._stop.is_set():
            try:
                self.step()
            except Exception:
                logger.warning("unexpected error in CameraDecoder.step", exc_info=True)
            self._stop.wait(0.005)

    def get(self):
        """Return (left_rgba, right_rgba, t_capture, seq, projection, orientation) or None if nothing
        decoded yet."""
        with self._lock:
            return self._latest


class CameraQuadLayer:
    """Stereo layer showing the decoded SBS feed.

    The frame's projection picks the layer: "rect" (a normal camera) -> QuadLayer in front of the
    operator; "equirect" (a 360x180 panorama per eye, Isaac omni-directional stereo) -> EquirectLayer,
    an infinite sphere around the operator. Looking around then needs no new frame: the compositor
    shows the part of the sphere you look at, at display rate. The sphere is re-oriented with every
    new frame by the camera rotation in the frame header and the calibration heading
    (pano_layer_quat), so the robot's world stays still when the robot head follows the headset.
    compensate=False (QUEST_PANO_COMP=0): sphere fixed with its centre at -z (the robot's forward).

    t_capture is the host wall-clock time stamped by the relay (camera_feed.py:92).
    If the relay and this layer run on different machines, the clocks can differ
    and is_stale can falsify whether a frame is fresh.
    """

    def __init__(
        self,
        session,
        decoder,
        distance_m=1.5,
        size_m=1.0,
        upload=None,
        max_age_s=0.5,
        # clock must match the relay host wall-clock that stamps t_capture
        clock=time.time,
        # the reference-space origin is at eye level (Quest probe: head y ~ -0.1), not the floor
        height_m=0.0,
        # status line every report_s (frames decoded/shown, age, ms): makes a black headset diagnosable
        log=None,
        report_s=5.0,
        compensate=None,
        # callable -> operator heading yaw (rad, OpenXR stage) captured at VR_3PT calibration
        heading=None,
    ):
        self.session = session
        self.decoder = decoder
        self.distance_m = distance_m
        self.size_m = size_m
        self.upload = upload
        self.max_age_s = max_age_s
        self.clock = clock
        self.height_m = height_m
        self._layer = None
        self._res = None
        self._last_seq = None
        self._hidden = False
        self._log = log if log is not None else (lambda msg: print(msg, flush=True))
        self.report_s = report_s
        self._report_t = None
        self._shown = 0
        self._stale = 0
        self._stale_seq = None
        self._submit_s = 0.0
        self._ages = []
        self.compensate = pano_comp_from_env() if compensate is None else bool(compensate)
        self.heading = heading if heading is not None else (lambda: 0.0)
        self._pano_quat = _IDENTITY_QUAT
        self._pano_oriented = False  # last frame carried an orientation

    def _report(self, now):
        """Print the status line every report_s (render thread, cheap)."""
        if self._report_t is None:
            self._report_t = now
            return
        if now - self._report_t < self.report_s:
            return
        dec = self.decoder.take_stats() if hasattr(self.decoder, "take_stats") else {}
        n_dec = dec.get("decoded", 0)
        ages = sorted(self._ages)
        age = f"{ages[len(ages) // 2] * 1e3:.0f}" if ages else "-"
        layer = f"{self._res[2]} {self._res[0]}x{self._res[1]}" if self._res else "none"
        per = lambda total, n: f"{total / n * 1e3:.1f}" if n else "-"  # noqa: E731
        self._log(
            f"[Camera] decoded {n_dec} shown {self._shown} stale {self._stale}"
            f"{' failed ' + str(dec['failed']) if dec.get('failed') else ''} in {now - self._report_t:.0f} s | "
            f"age {age} ms | decode {per(dec.get('decode_s', 0.0), n_dec)} upload {per(dec.get('upload_s', 0.0), n_dec)} "
            f"submit {per(self._submit_s, self._shown)} ms | layer {layer}{' hidden' if self._hidden else ''}"
            f"{self._pano_status()}"
        )
        self._report_t = now
        self._shown = self._stale = 0
        self._submit_s = 0.0
        self._ages = []

    def _pano_status(self) -> str:
        if not self._res or self._res[2] != "equirect":
            return ""
        if not self.compensate:
            return " | sphere fixed"
        w, x, y, z = self._pano_quat
        # OpenXR: yaw about +y, pitch about +x (after yaw)
        yaw = math.degrees(math.atan2(2 * (w * y + x * z), 1 - 2 * (x * x + y * y)))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * x - y * z)))))
        src = "" if self._pano_oriented else " (no orientation in frames)"
        return f" | sphere yaw {yaw:+.0f} pitch {pitch:+.0f} deg{src}"

    def _pano_pose(self, orientation):
        if not self.compensate:
            return _IDENTITY_QUAT
        try:
            yaw = float(self.heading())
        except Exception:
            yaw = 0.0
        return pano_layer_quat(orientation, yaw)

    def _make_layer(self, width, height, projection="rect"):
        from isaacteleop import viz
        if callable(self.session):
            self.session = self.session()
        if projection == "equirect":
            config = viz.EquirectLayerConfig()
            config.name = "camera_pano"
            config.resolution = viz.Resolution(width, height)
            config.format = viz.PixelFormat.kRGBA8
            config.stereo = True
            # infinite sphere centred on the operator, texture centre straight ahead (-z)
            config.placement = viz.EquirectLayerPlacement(viz.Pose3D((0, 0, 0), self._pano_quat), 0.0)
            return self.session.add_equirect_layer(config)
        layer_config = viz.QuadLayerConfig()
        layer_config.name = "camera"
        layer_config.resolution = viz.Resolution(width, height)
        layer_config.format = viz.PixelFormat.kRGBA8
        layer_config.stereo = True
        layer_config.placement = viz.QuadLayerPlacement(
            viz.Pose3D((0, self.height_m, -self.distance_m), _IDENTITY_QUAT),
            (self.size_m, self.size_m * height / width),
        )
        return self.session.add_quad_layer(layer_config)

    def _hide(self):
        """Hide the layer (set_visible/remove/destroy); mark hidden only if done."""
        if self._layer is None or self._hidden:
            return
        if hasattr(self._layer, "set_visible"):
            self._layer.set_visible(False)
        elif hasattr(self._layer, "remove"):
            self._layer.remove()
            self._layer = None
            self._res = None
        elif hasattr(self._layer, "destroy"):
            self._layer.destroy()
            self._layer = None
            self._res = None
        else:
            return
        self._hidden = True

    def _teardown_layer(self):
        """Drop or hide the current layer before recreating it."""
        if self._layer is None:
            self._res = None
            return
        if hasattr(self.session, "remove_layer"):  # Televiz: VizSession.remove_layer(layer)
            self.session.remove_layer(self._layer)
        elif hasattr(self._layer, "remove"):
            self._layer.remove()
        elif hasattr(self._layer, "destroy"):
            self._layer.destroy()
        elif hasattr(self._layer, "set_visible"):
            self._layer.set_visible(False)
        self._layer = None
        self._res = None

    def _resolve_upload(self):
        """Resolve the GPU upload function, with a clear error if cupy is missing."""
        if self.upload is None:
            try:
                import cupy
            except ImportError as error:
                raise RuntimeError(
                    "cupy is required for GPU upload; pass upload= explicitly"
                ) from error
            self.upload = cupy.asarray

    def tick(self, now=None):
        """Refresh the layer from the decoder; submits only on a new seq."""
        if now is None:
            now = self.clock()
        frame = self.decoder.get()
        self._report(now)
        if frame is None:
            return
        left, right, t_capture, seq = frame[:4]
        projection = frame[4] if len(frame) > 4 else "rect"
        orientation = frame[5] if len(frame) > 5 else None
        if is_stale(t_capture, now, self.max_age_s):
            if seq != self._stale_seq:  # count each stale frame once, without touching _last_seq
                self._stale += 1
                self._stale_seq = seq
            self._hide()
            return
        height, width = left.shape[:2]
        new = seq != self._last_seq
        if projection == "equirect" and new:
            self._pano_quat = self._pano_pose(orientation)
            self._pano_oriented = orientation is not None
        if self._layer is None or self._res != (width, height, projection):
            self._teardown_layer()
            self._layer = (self._make_layer(width, height, projection) if projection != "rect"
                           else self._make_layer(width, height))
            self._res = (width, height, projection)
            self._last_seq = None
            self._hidden = False
        if self._hidden:
            if hasattr(self._layer, "set_visible"):
                self._layer.set_visible(True)
            self._hidden = False
        if seq != self._last_seq:
            self._resolve_upload()
            t0 = time.perf_counter()
            if projection == "equirect" and hasattr(self._layer, "set_placement"):
                # with the new image: both take effect on the same compositor frame
                from isaacteleop import viz
                self._layer.set_placement(
                    viz.EquirectLayerPlacement(viz.Pose3D((0, 0, 0), self._pano_quat), 0.0))
            self._layer.submit(self.upload(left), self.upload(right))
            self._submit_s += time.perf_counter() - t0
            self._shown += 1
            self._ages.append(now - t_capture)
            self._last_seq = seq
