"""Camera decoding helpers and async decoder for SBS stereo input."""
from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger(__name__)

_IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)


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


# TODO Fase 4: torchvision.io.decode_jpeg su GPU
def decode_jpeg(data):
    """Decode JPEG bytes to an (H, W, 3) RGB array."""
    from io import BytesIO
    from PIL import Image
    import numpy as np
    img = Image.open(BytesIO(data)).convert("RGB")
    return np.asarray(img)


def is_stale(frame_time: float, now: float, max_age_s: float = 0.5) -> bool:
    """True if the frame is older than max_age_s relative to now."""
    return (now - frame_time) > max_age_s


class CameraDecoder:
    """Decodes the newest frame from a subscriber in a background thread."""

    def __init__(self, subscriber):
        self._sub = subscriber
        self._lock = threading.Lock()
        self._latest = None
        self._last_seq = None
        self._stop = threading.Event()
        self._thread = None

    def step(self) -> bool:
        """Decode the latest frame; True if a new frame was stored."""
        f = self._sub.latest()
        if f is None:
            return False
        if f.seq == self._last_seq:
            return False
        try:
            rgb = decode_jpeg(f.jpeg)
            left, right = split_sbs(rgb, f.eyes)
        except Exception:
            logger.warning("failed to decode frame seq=%s", f.seq, exc_info=True)
            with self._lock:
                self._last_seq = f.seq
            return False
        with self._lock:
            self._latest = (to_rgba(left), to_rgba(right), f.t_capture, f.seq,
                            getattr(f, "projection", "rect"))
            self._last_seq = f.seq
        return True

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
        """Return (left_rgba, right_rgba, t_capture, seq, projection) or None if nothing decoded yet."""
        with self._lock:
            return self._latest


class CameraQuadLayer:
    """Stereo layer showing the decoded SBS feed.

    The frame's projection picks the layer: "rect" (a normal camera) -> QuadLayer in front of the
    operator; "equirect" (a 360x180 panorama per eye, Isaac omni-directional stereo) -> EquirectLayer,
    an infinite sphere around the operator whose centre (-z of the reference space, i.e. "forward"
    at recenter) is the robot's forward. Looking around then needs no new frame: the compositor
    shows the part of the sphere you look at, at display rate.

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
            config.placement = viz.EquirectLayerPlacement(viz.Pose3D((0, 0, 0), _IDENTITY_QUAT), 0.0)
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
        if frame is None:
            return
        left, right, t_capture, seq = frame[:4]
        projection = frame[4] if len(frame) > 4 else "rect"
        if is_stale(t_capture, now, self.max_age_s):
            self._hide()
            return
        height, width = left.shape[:2]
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
            self._layer.submit(self.upload(left), self.upload(right))
            self._last_seq = seq
