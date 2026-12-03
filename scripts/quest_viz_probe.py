"""Phase 0 probe: can we draw into the Quest AND keep DeviceIO tracking on the same session?

The OpenXR session is created by Televiz (``isaacteleop.viz``, DisplayMode.kXr, Vulkan), and
DeviceIO attaches to its handles: the same order as isaacteleop's ``TwinRunner``
(render thread creates the session -> DeviceIO opens -> frame loop starts; teardown reversed).

What you should see in the headset: a stereo quad ~1.5 m in front of you at eye level,
RED with "L" stripes in the left eye and BLUE in the right eye, with a white bar sweeping
left-to-right (proves per-frame updates). Close one eye at a time to check the eye split.
The terminal prints head/controller/body tracking at 2 Hz: it must keep updating.

No robot, simulator or policy. Run inside the container (image has no bind-mounted repo):

    docker compose cp sonic_repo/scripts/quest_viz_probe.py sonic:/usr/local/bin/quest_viz_probe.py
    docker compose exec sonic bash -lc 'source scripts/setup_env.sh; cd /workspace/sonic_repo; \
        PYTHONPATH=src .venv_quest/bin/python /usr/local/bin/quest_viz_probe.py [--use-adb]'

Then open the Isaac Capture client in the Quest browser as for teleop. Ctrl+C stops.
"""

from __future__ import annotations

import argparse
import faulthandler
import threading
import time

TEX_W, TEX_H = 512, 512


def make_eye_textures(cp, frame: int):
    """Left: red with vertical stripes; right: blue. White bar sweeps across both."""
    left = cp.zeros((TEX_H, TEX_W, 4), dtype=cp.uint8)
    right = cp.zeros((TEX_H, TEX_W, 4), dtype=cp.uint8)
    left[..., 0], left[..., 3] = 220, 255
    right[..., 2], right[..., 3] = 220, 255
    left[:, ::64, :3] = 255                          # "L" stripes, left eye only
    x = (frame * 4) % TEX_W
    for img in (left, right):
        img[:, x:x + 16, :3] = 255
    return left, right


class VizThread:
    """Owns the VizSession on one thread (TwinRunner lifecycle, reduced)."""

    def __init__(self, extensions: list[str], app_name: str, distance_m: float, size_m: float,
                 height_m: float = 0.0):
        self._ext, self._app = extensions, app_name
        self._distance, self._size, self._height = distance_m, size_m, height_m
        self.handles = None
        self.error: BaseException | None = None
        self.frames = 0
        self._created, self._go = threading.Event(), threading.Event()
        self._stop, self._loop_done, self._destroy = (threading.Event() for _ in range(3))
        self._thread = threading.Thread(target=self._run, name="viz-probe", daemon=False)

    def start(self) -> None:
        self._thread.start()
        self._created.wait()
        if self.error is not None:
            raise self.error

    def begin_rendering(self) -> None:
        self._go.set()

    def stop_rendering(self) -> None:
        self._stop.set()
        self._go.set()
        self._loop_done.wait(timeout=5.0)

    def destroy(self) -> None:
        self._stop.set()
        self._go.set()
        self._destroy.set()
        self._thread.join(timeout=5.0)

    def _run(self) -> None:
        try:
            import cupy as cp
            import isaacteleop.viz as viz

            cfg = viz.VizSessionConfig()
            cfg.mode = viz.DisplayMode.kXr
            cfg.app_name = self._app
            cfg.required_extensions = self._ext
            cfg.xr_system_wait_seconds = -1          # wait for the headset like oxr.OpenXRSession
            cfg.clear_color = (0.05, 0.05, 0.05, 1.0)
            session = viz.VizSession.create(cfg)
            try:
                print(f"[Probe] VizSession up, recommended view "
                      f"{session.get_recommended_resolution().width}x"
                      f"{session.get_recommended_resolution().height}", flush=True)
                lc = viz.QuadLayerConfig()
                lc.name = "probe"
                lc.resolution = viz.Resolution(TEX_W, TEX_H)
                lc.format = viz.PixelFormat.kRGBA8
                lc.stereo = True
                lc.placement = viz.QuadLayerPlacement(
                    viz.Pose3D((0.0, self._height, -self._distance), (1.0, 0.0, 0.0, 0.0)),
                    (self._size, self._size))
                layer = session.add_quad_layer(lc)
                self.handles = session.get_oxr_handles()
                self._created.set()

                self._go.wait()
                try:
                    last = time.monotonic()
                    while not self._stop.is_set():
                        left, right = make_eye_textures(cp, self.frames)
                        layer.submit(left, right)
                        session.render()
                        self.frames += 1
                        if time.monotonic() - last > 5.0:
                            st = session.get_frame_timing_stats()
                            print(f"[Probe] render {st.render_fps:.0f}/{st.target_fps:.0f} fps, "
                                  f"missed {st.missed_frames}, stale layers {st.stale_layers}, "
                                  f"state {session.get_state()}", flush=True)
                            last = time.monotonic()
                except BaseException as exc:  # keep the session alive for DeviceIO teardown
                    self.error = exc
                finally:
                    self._loop_done.set()
                self._destroy.wait()
            finally:
                session.destroy()
        except BaseException as exc:
            if self.error is None:
                self.error = exc
        finally:
            self._created.set()
            self._loop_done.set()


def fmt(v, n=2):
    return "--" if v is None else str([round(float(x), n) for x in v[:3]])


def main() -> None:
    faulthandler.enable()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--use-adb", action="store_true", help="Quest over USB (as QUEST_USB=1)")
    ap.add_argument("--distance", type=float, default=1.5, help="quad distance (m)")
    ap.add_argument("--size", type=float, default=1.0, help="quad side (m)")
    ap.add_argument("--height", type=float, default=0.0,
                    help="quad centre height (m); the reference-space origin is at eye level, not the floor")
    args = ap.parse_args()

    import isaacteleop.deviceio as deviceio
    import isaacteleop.oxr as oxr
    from interface.teleop.xr.isaac_xrt import IsaacTeleopClient, _pose_vec, body_data_to_24x7, \
        controller_pose_vec

    client = IsaacTeleopClient(app_name="SonicH2VizProbe", use_adb=args.use_adb)
    client.start_runtime()
    print("[Probe] CloudXR started; connect the Quest (same URLs as teleop).", flush=True)

    trackers = {"head": deviceio.HeadTracker(), "hand": deviceio.HandTracker(),
                "controller": deviceio.ControllerTracker(), "body": deviceio.FullBodyTracker()}
    extensions = deviceio.DeviceIOSession.get_required_extensions(list(trackers.values()))
    print(f"[Probe] extensions: {extensions}", flush=True)

    vt = VizThread(extensions, "SonicH2VizProbe", args.distance, args.size, args.height)
    dio_cm = None
    try:
        vt.start()
        print(f"[Probe] OpenXR handles from Viz: {vt.handles}", flush=True)
        dio_cm = deviceio.DeviceIOSession.run(list(trackers.values()),
                                              oxr.OpenXRSessionHandles(*vt.handles))
        s = dio_cm.__enter__()
        print("[Probe] DeviceIO attached to the Viz session. Rendering.", flush=True)
        vt.begin_rendering()
        last = 0.0
        while vt.error is None:
            s.update()
            if time.monotonic() - last > 0.5:
                last = time.monotonic()
                head = _pose_vec(trackers["head"].get_head(s))
                lc = controller_pose_vec(trackers["controller"].get_left_controller(s))
                rc = controller_pose_vec(trackers["controller"].get_right_controller(s))
                body = body_data_to_24x7(trackers["body"].get_body_pose(s))
                print(f"[Probe] frames={vt.frames} head={fmt(head)} L={fmt(lc)} R={fmt(rc)} "
                      f"body={'OK' if body is not None else '--'}", flush=True)
            time.sleep(1 / 90)
        print(f"[Probe] render loop failed: {vt.error!r}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        vt.stop_rendering()                      # 1. out of the frame loop
        if dio_cm is not None:                   # 2. DeviceIO off the borrowed handles
            try:
                dio_cm.__exit__(None, None, None)
            except Exception as exc:
                print(f"[Probe] DeviceIO close: {exc}", flush=True)
        vt.destroy()                             # 3. Viz session, on its own thread
        client.close()
        if vt.error is not None and not isinstance(vt.error, KeyboardInterrupt):
            print(f"[Probe] error: {vt.error!r}", flush=True)


if __name__ == "__main__":
    main()
