"""Meta Quest 3 (and other CloudXR/WebXR headsets) as an XRoboToolkit-compatible source.

The headset runs the Isaac Capture CloudXR web client in its browser. The CloudXR runtime and
an OpenXR session run in this process; DeviceIO trackers expose head, controllers, hands and
full-body tracking. Quest inside-out body tracking is delivered in the PICO/BD 24-joint layout
(``XR_BD_body_tracking``), which is exactly what ``interface.teleop.pico`` consumes, so this
object only has to answer the same calls as ``xrobotoolkit_sdk``.

Adapted from NVIDIA GR00T-WholeBodyControl
(``gear_sonic/utils/teleop/isaac_teleop_client.py`` and ``input_readers.py``),
Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache License 2.0.
"""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import math
import threading
import time
from typing import Any, Callable

import numpy as np

NUM_BODY_JOINTS = 24
DEFAULT_POSE = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Snapshot helpers (accept DeviceIO objects or plain dicts/sequences)
# ---------------------------------------------------------------------------
def _attr_or_item(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    sentinel = object()
    value = getattr(obj, name, sentinel)
    if value is not sentinel:
        return value
    if hasattr(obj, "get"):
        try:
            return obj.get(name, default)
        except Exception:
            return default
    return default


def _vec3(point: Any) -> tuple[float, float, float] | None:
    if point is None:
        return None
    x, y, z = (_attr_or_item(point, k) for k in ("x", "y", "z"))
    if x is not None and y is not None and z is not None:
        return float(x), float(y), float(z)
    try:
        return float(point[0]), float(point[1]), float(point[2])
    except Exception:
        return None


def _quat_xyzw(orientation: Any) -> tuple[float, float, float, float] | None:
    if orientation is None:
        return None
    q = [_attr_or_item(orientation, k) for k in ("x", "y", "z", "w")]
    if all(v is not None for v in q):
        return tuple(float(v) for v in q)
    try:
        return tuple(float(orientation[i]) for i in range(4))
    except Exception:
        return None


def _pose_vec(pose_like: Any) -> np.ndarray | None:
    """``[x, y, z, qx, qy, qz, qw]`` from an object with ``.is_valid`` and ``.pose``."""
    if pose_like is None or not _attr_or_item(pose_like, "is_valid", True):
        return None
    pose = _attr_or_item(pose_like, "pose")
    pos = _vec3(_attr_or_item(pose, "position"))
    quat = _quat_xyzw(_attr_or_item(pose, "orientation"))
    if pos is None or quat is None:
        return None
    return np.array([*pos, *quat], dtype=np.float64)


def controller_pose_vec(snapshot: Any) -> np.ndarray | None:
    """Controller pose: grip pose (the hand/palm) preferred, aim pose as fallback."""
    if snapshot is None:
        return None
    for key in ("grip_pose", "aim_pose"):
        pose = _pose_vec(_attr_or_item(snapshot, key))
        if pose is not None:
            return pose
    return None


def controller_inputs(snapshot: Any) -> dict[str, float] | None:
    inputs = _attr_or_item(snapshot, "inputs")
    if inputs is None:
        return None
    keys = ("trigger_value", "squeeze_value", "thumbstick_x", "thumbstick_y",
            "thumbstick_click", "primary_click", "secondary_click", "menu_click")
    return {key: float(_attr_or_item(inputs, key, 0.0) or 0.0) for key in keys}


def body_data_to_24x7(body_data: Any) -> np.ndarray | None:
    """Convert ``FullBodyTracker.get_body_pose()`` to a ``(24, 7)`` xyz+xyzw array.

    Returns None while no joint is valid (headset not connected or body not tracked), so the
    manager never streams a fake zero pose. Schema A: native DeviceIO ``FullBodyPose``
    (``joints.joints(i)`` -> ``BodyJointPose``). Schema B: dict/arrays with
    ``joint_positions`` / ``joint_orientations``.
    """
    if body_data is None:
        return None

    positions = _attr_or_item(body_data, "joint_positions")
    orientations = _attr_or_item(body_data, "joint_orientations")
    if positions is not None and orientations is not None:
        n = min(len(positions), len(orientations), NUM_BODY_JOINTS)
        if n == 0:
            return None
        poses = np.zeros((NUM_BODY_JOINTS, 7), dtype=np.float32)
        any_valid = False
        for i in range(n):
            pos, quat = _vec3(positions[i]), _quat_xyzw(orientations[i])
            if pos is None or quat is None:
                continue
            poses[i, :3], poses[i, 3:] = pos, quat
            any_valid = True
        return poses if any_valid else None

    get_joint = getattr(getattr(body_data, "joints", None), "joints", None)
    if not callable(get_joint):
        return None
    poses = np.zeros((NUM_BODY_JOINTS, 7), dtype=np.float32)
    any_valid = False
    for i in range(NUM_BODY_JOINTS):
        try:
            pose = _pose_vec(get_joint(i))
        except Exception:
            continue
        if pose is None:
            continue
        poses[i] = pose
        any_valid = True
    return poses if any_valid else None


# ---------------------------------------------------------------------------
# CloudXR + OpenXR + DeviceIO session
# ---------------------------------------------------------------------------
CAMERA_MODES = ("off", "quad")


class IsaacTeleopClient:
    """CloudXR runtime (started once) plus an OpenXR/DeviceIO session (retried until it opens).

    ``camera="off"`` (default): DeviceIO on its own ``oxr.OpenXRSession``, nothing is drawn.
    ``camera="quad"``: Televiz owns the OpenXR session (``viz_render.VizRenderThread``) and shows
    the robot head camera (ZMQ relay, ``camera_feed``) on a stereo quad; DeviceIO borrows the
    session handles. Teardown: frame loop -> DeviceIO -> Televiz session.
    """

    def __init__(self, app_name: str = "SonicH2QuestTeleop", use_adb: bool = False,
                 cloudxr_install_dir: str | Path | None = None,
                 cloudxr_env_config: str | Path | None = None,
                 camera: str = "off", camera_endpoint: str | None = None,
                 camera_distance_m: float = 1.5, camera_size_m: float = 3.0,
                 camera_height_m: float = 0.0,
                 viz_thread_factory: Callable[..., Any] | None = None):
        if camera not in CAMERA_MODES:
            raise ValueError(f"camera must be one of {CAMERA_MODES}, got {camera!r}")
        self._app_name = app_name
        self._use_adb = bool(use_adb)
        self._install_dir = str(cloudxr_install_dir or Path.home() / ".cloudxr")
        self._env_config = str(cloudxr_env_config or Path.home() / "cloudxr.env")
        self._launcher = None
        self._stack: ExitStack | None = None
        self._session = None
        self._trackers: dict[str, Any] = {}
        self._warned = False
        self.camera = camera
        self._camera_endpoint = camera_endpoint
        # operator heading at VR_3PT calibration (yaw about +y, OpenXR stage): panorama alignment
        self.camera_heading_yaw = 0.0
        self._camera_geom = dict(distance_m=camera_distance_m, size_m=camera_size_m,
                                 height_m=camera_height_m)
        self._viz_thread_factory = viz_thread_factory
        self._viz = None
        self._camera_sub = None
        self._decoder = None

    @property
    def connected(self) -> bool:
        return self._session is not None

    def start_runtime(self) -> None:
        from isaacteleop.cloudxr import CloudXRLauncher

        if self._launcher is None:
            self._launcher = CloudXRLauncher(
                install_dir=self._install_dir, env_config=self._env_config,
                accept_eula=True, run_embedded=True,
                setup_oob=self._use_adb, usb_local=self._use_adb,
            )
        if self.camera == "quad":
            self._start_camera()

    def _start_camera(self) -> None:
        """Relay subscriber + JPEG decoder, kept across session reopens."""
        if self._decoder is not None:
            return
        from interface.teleop.camera_feed import DEFAULT_RELAY_ENDPOINT, CameraSubscriber
        from interface.teleop.xr.camera_layer import CameraDecoder, make_gpu_uploader

        endpoint = self._camera_endpoint or DEFAULT_RELAY_ENDPOINT
        self._camera_sub = CameraSubscriber(endpoint).start()
        # GPU upload in the decoder thread, so the render thread only submits (None: old path)
        self._decoder = CameraDecoder(self._camera_sub, upload=make_gpu_uploader())
        self._decoder.start()
        print(f"[Quest] Head camera in the headset: quad, relay {endpoint}", flush=True)

    def _make_camera_hooks(self, session: Any) -> list:
        """Called on the render thread once the Televiz session exists."""
        from interface.teleop.xr.camera_layer import CameraQuadLayer

        if self._decoder is None:
            return []
        return [CameraQuadLayer(session, self._decoder, heading=lambda: self.camera_heading_yaw,
                                **self._camera_geom)]

    def set_camera_heading(self, yaw_rad: float) -> None:
        """Stage yaw that matches the robot heading (from the headset at VR_3PT calibration)."""
        self.camera_heading_yaw = float(yaw_rad)

    def _new_viz_thread(self, extensions: list[str]) -> Any:
        factory = self._viz_thread_factory
        if factory is None:
            from interface.teleop.xr.viz_render import VizRenderThread as factory
        return factory(extensions, self._app_name, make_hooks=self._make_camera_hooks)

    def try_open_session(self) -> bool:
        """Open the OpenXR + DeviceIO session; False while no XR client is available yet."""
        import isaacteleop.deviceio as deviceio
        import isaacteleop.oxr as oxr

        if self._session is not None:
            return True
        stack = ExitStack()
        try:
            trackers = {
                "head": deviceio.HeadTracker(), "hand": deviceio.HandTracker(),
                "controller": deviceio.ControllerTracker(), "body": deviceio.FullBodyTracker(),
            }
            extensions = deviceio.DeviceIOSession.get_required_extensions(list(trackers.values()))
            if self.camera == "quad":
                # ExitStack unwinds in reverse: stop_rendering, DeviceIO, then destroy.
                viz = self._new_viz_thread(extensions)
                stack.callback(viz.destroy)
                handles = viz.start()
                self._session = stack.enter_context(deviceio.DeviceIOSession.run(
                    list(trackers.values()), oxr.OpenXRSessionHandles(*handles)))
                stack.callback(viz.stop_rendering)
                viz.begin_rendering()
                self._viz = viz
            else:
                oxr_session = stack.enter_context(oxr.OpenXRSession(self._app_name, extensions))
                self._session = stack.enter_context(
                    deviceio.DeviceIOSession.run(list(trackers.values()),
                                                 oxr_session.get_handles()))
        except RuntimeError as exc:
            self._session, self._viz = None, None
            stack.close()
            if not self._warned:
                print(f"[Quest] Waiting for the headset to connect ({exc})", flush=True)
                self._warned = True
            return False
        self._stack, self._trackers = stack, trackers
        print("[Quest] Isaac Capture session initialized.", flush=True)
        return True

    def poll(self) -> dict[str, Any] | None:
        if self._session is None:
            return None
        if self._viz is not None and self._viz.error is not None:
            print(f"[Quest] Televiz stopped ({self._viz.error}); reopening session.", flush=True)
            self.close_session()
            return None
        try:
            self._session.update()
        except RuntimeError as exc:
            print(f"[Quest] DeviceIO update failed ({exc}); reopening session.", flush=True)
            self.close_session()
            return None
        s, t = self._session, self._trackers
        return {
            "left_controller": t["controller"].get_left_controller(s),
            "right_controller": t["controller"].get_right_controller(s),
            "head": t["head"].get_head(s),
            "left_hand": t["hand"].get_left_hand(s),
            "right_hand": t["hand"].get_right_hand(s),
            "full_body": t["body"].get_body_pose(s),
        }

    def close_session(self) -> None:
        if self._stack is not None:
            try:
                self._stack.close()
            except Exception:
                pass
        self._stack, self._session, self._trackers, self._viz = None, None, {}, None
        self._warned = False

    def close(self) -> None:
        self.close_session()
        for part in (self._decoder, self._camera_sub):
            if part is not None:
                try:
                    part.stop()
                except Exception:
                    pass
        self._decoder, self._camera_sub = None, None
        if self._launcher is not None:
            try:
                self._launcher.stop()
            except Exception:
                pass
            self._launcher = None


# ---------------------------------------------------------------------------
# xrobotoolkit_sdk-compatible facade
# ---------------------------------------------------------------------------
class IsaacXRoboToolkit:
    """Drop-in replacement for the ``xrobotoolkit_sdk`` module used by ``interface.teleop.pico``.

    A background thread polls DeviceIO and caches the latest snapshot; getters only read the
    cache. ``get_time_stamp_ns`` advances when a new valid body frame arrives, or (once body
    tracking has started) when both controllers and the headset are tracked: ``PicoReader`` uses
    it to de-duplicate samples, and VR_3PT is driven by the controllers, so a body-tracking
    dropout must not freeze the arms and then make them jump when the body comes back.
    """

    is_offline = True       # do not launch the PICO robotics service
    is_offline_3pt = False  # body path: POSE mode uses the 24-joint skeleton
    controller_3pt = True   # VR_3PT wrists/head come from the (precise) controllers + headset

    def __init__(self, client: Any = None, *, poll_hz: float = 90.0, stale_timeout_s: float = 0.5,
                 use_adb: bool = False, clock_ns: Callable[[], int] = time.monotonic_ns):
        self._client = client if client is not None else IsaacTeleopClient(use_adb=use_adb)
        self._period = 1.0 / max(1.0, float(poll_hz))
        self._stale_ns = int(stale_timeout_s * 1e9)
        self._clock_ns = clock_ns
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._body: np.ndarray | None = None
        self._body_ns = 0
        self._stamp_ns = 0
        self._controllers_ns = 0
        self._head: np.ndarray | None = None
        self._controllers: dict[str, np.ndarray | None] = {"left": None, "right": None}
        self._inputs: dict[str, dict[str, float] | None] = {"left": None, "right": None}
        self._last_report = 0.0

    # --- lifecycle ---------------------------------------------------------
    def init(self) -> None:
        if hasattr(self._client, "start_runtime"):
            self._client.start_runtime()
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="quest-xr", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._client.close()

    def _run(self) -> None:
        while not self._stop.is_set():
            if not self._client.try_open_session():
                self._stop.wait(1.0)
                continue
            try:
                self.ingest(self._client.poll())
            except Exception as exc:  # keep the reader alive on transient schema/SDK errors
                print(f"[Quest] read error: {exc}", flush=True)
            self._stop.wait(self._period)

    def ingest(self, raw: dict[str, Any] | None) -> None:
        """Update the cache from one ``IsaacTeleopClient.poll()`` dict (public for tests)."""
        if raw is None:
            return
        body = body_data_to_24x7(raw.get("full_body"))
        head = _pose_vec(raw.get("head"))
        now = self._clock_ns()
        with self._lock:
            for side in ("left", "right"):
                snapshot = raw.get(f"{side}_controller")
                self._controllers[side] = controller_pose_vec(snapshot)
                self._inputs[side] = controller_inputs(snapshot)
            if head is not None:
                self._head = head
            if body is not None:
                self._body = body
                self._body_ns = now
            controllers_ok = head is not None and all(
                self._controllers[side] is not None for side in ("left", "right"))
            if controllers_ok:
                self._controllers_ns = now
            if body is not None or (controllers_ok and self._body is not None):
                self._stamp_ns = max(now, self._stamp_ns + 1)
        if time.monotonic() - self._last_report > 5.0:
            self._last_report = time.monotonic()
            state = "body OK" if body is not None else "no body tracking yet"
            print(f"[Quest] head={'OK' if head is not None else '--'} {state}", flush=True)

    def mark_camera_heading(self) -> float | None:
        """At VR_3PT calibration: the headset yaw now = the robot heading for the panorama sphere."""
        from interface.teleop.xr.camera_layer import heading_yaw_from_head_xyzw

        with self._lock:
            head = None if self._head is None else self._head.copy()
        if head is None or not hasattr(self._client, "set_camera_heading"):
            return None
        yaw = heading_yaw_from_head_xyzw(head)
        self._client.set_camera_heading(yaw)
        if getattr(self._client, "camera", "off") != "off":
            print(f"[Quest] camera heading at calibration: {math.degrees(yaw):+.1f} deg", flush=True)
        return yaw

    # --- availability / timing --------------------------------------------
    def is_body_data_available(self) -> bool:
        with self._lock:
            return self._body is not None and self._clock_ns() - self._body_ns < self._stale_ns

    def is_vr_3pt_data_available(self) -> bool:
        with self._lock:
            return self._head is not None

    def controllers_valid(self) -> bool:
        with self._lock:
            return (self._head is not None and self._controllers["left"] is not None
                    and self._controllers["right"] is not None)

    def controller_tracking_live(self) -> bool:
        """Controllers + headset fresh (VR_3PT can run) after body tracking has started once."""
        with self._lock:
            return (self._body is not None and self._controllers_ns > 0
                    and self._clock_ns() - self._controllers_ns < self._stale_ns)

    def get_time_stamp_ns(self) -> int:
        with self._lock:
            return self._stamp_ns

    # --- poses -------------------------------------------------------------
    def get_body_joints_pose(self) -> list[list[float]]:
        with self._lock:
            if self._body is None:
                raise RuntimeError("no Quest body tracking data yet")
            return self._body.astype(np.float64).tolist()

    def _pose(self, value: np.ndarray | None) -> list[float]:
        return list(value) if value is not None else list(DEFAULT_POSE)

    def get_headset_pose(self) -> list[float]:
        with self._lock:
            return self._pose(self._head)

    def get_left_controller_pose(self) -> list[float]:
        with self._lock:
            return self._pose(self._controllers["left"])

    def get_right_controller_pose(self) -> list[float]:
        with self._lock:
            return self._pose(self._controllers["right"])

    def get_vr_3pt_poses(self) -> np.ndarray:
        return np.array([self.get_left_controller_pose(), self.get_right_controller_pose(),
                         self.get_headset_pose()], dtype=np.float64)

    # --- controller inputs ---------------------------------------------------
    def _input(self, side: str, key: str) -> float:
        with self._lock:
            inputs = self._inputs[side]
        return float(inputs[key]) if inputs else 0.0

    def get_left_trigger(self) -> float:
        return self._input("left", "trigger_value")

    def get_right_trigger(self) -> float:
        return self._input("right", "trigger_value")

    def get_left_grip(self) -> float:
        return self._input("left", "squeeze_value")

    def get_right_grip(self) -> float:
        return self._input("right", "squeeze_value")

    def get_left_axis(self) -> list[float]:
        return [self._input("left", "thumbstick_x"), self._input("left", "thumbstick_y")]

    def get_right_axis(self) -> list[float]:
        return [self._input("right", "thumbstick_x"), self._input("right", "thumbstick_y")]

    def get_A_button(self) -> bool:
        return self._input("right", "primary_click") > 0.5

    def get_B_button(self) -> bool:
        return self._input("right", "secondary_click") > 0.5

    def get_X_button(self) -> bool:
        return self._input("left", "primary_click") > 0.5

    def get_Y_button(self) -> bool:
        return self._input("left", "secondary_click") > 0.5

    def get_left_axis_click(self) -> bool:
        return self._input("left", "thumbstick_click") > 0.5

    def get_right_axis_click(self) -> bool:
        return self._input("right", "thumbstick_click") > 0.5

    # Quest: left controller menu button (the right one is reserved by the system).
    def get_left_menu_button(self) -> bool:
        return self._input("left", "menu_click") > 0.5

    def get_right_menu_button(self) -> bool:
        return self._input("right", "menu_click") > 0.5


def main() -> None:
    """Diagnostic: start CloudXR, wait for the headset and print what it streams (Ctrl+C stops)."""
    import argparse
    import faulthandler

    faulthandler.enable()
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--hz", type=float, default=2.0)
    parser.add_argument("--use-adb", action="store_true")
    args = parser.parse_args()

    xrt = IsaacXRoboToolkit(use_adb=args.use_adb)
    xrt.init()
    print("[Quest] CloudXR started; connect the headset (Ctrl+C to stop)", flush=True)
    try:
        while True:
            body = xrt.is_body_data_available()
            head = np.round(xrt.get_headset_pose()[:3], 2).tolist()
            pelvis = (np.round(np.asarray(xrt.get_body_joints_pose())[0, :3], 2).tolist()
                      if body else None)
            buttons = "".join(k for k, f in (("A", xrt.get_A_button), ("B", xrt.get_B_button),
                                              ("X", xrt.get_X_button), ("Y", xrt.get_Y_button)) if f())
            print(f"[Quest] head={head} body={'OK' if body else '--'} pelvis={pelvis} "
                  f"trig L/R={xrt.get_left_trigger():.2f}/{xrt.get_right_trigger():.2f} "
                  f"stickL={np.round(xrt.get_left_axis(), 2).tolist()} buttons={buttons or '-'}",
                  flush=True)
            time.sleep(1.0 / max(0.1, args.hz))
    except KeyboardInterrupt:
        pass
    finally:
        xrt.close()


if __name__ == "__main__":
    main()
