"""VizRenderThread lifecycle with a fake Televiz module (no GPU, no headset)."""
import threading
import time
from types import SimpleNamespace as NS

import pytest

from interface.teleop.xr.viz_render import VizRenderThread


class FakeSession:
    def __init__(self, log, state="kRunning", render_delay=0.0):
        self.log, self.state, self.render_delay = log, state, render_delay
        self.renders = 0
        self.destroy_thread = None

    def get_oxr_handles(self):
        return (1, 2, 3, 4)

    def get_state(self):
        return NS(name=self.state)

    def should_close(self):
        return False

    def render(self):
        if self.render_delay:
            time.sleep(self.render_delay)
        self.renders += 1

    def get_frame_timing_stats(self):
        return NS(render_fps=72.0, target_fps=72.0, missed_frames=0, stale_layers=0)

    def destroy(self):
        self.destroy_thread = threading.current_thread().name
        self.log.append("destroy")


def fake_viz(session=None, create_error=None):
    class Cfg:
        pass

    def create(cfg):
        create.cfg = cfg
        if create_error is not None:
            raise create_error
        return session

    return NS(VizSessionConfig=Cfg, DisplayMode=NS(kXr="kXr"),
              VizSession=NS(create=create)), create


class Hook:
    def __init__(self, fail=False):
        self.ticks, self.fail = 0, fail

    def tick(self):
        self.ticks += 1
        if self.fail:
            raise ValueError("bad frame")


def wait_until(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


def make(session=None, logs=None, **kw):
    viz, create = fake_viz(session, kw.pop("create_error", None))
    t = VizRenderThread(["XR_EXT_a"], "Test", viz_module=viz,
                        log=(logs.append if logs is not None else lambda m: None), **kw)
    return t, create


def test_lifecycle_hooks_tick_and_destroy_on_render_thread():
    log = []
    session = FakeSession(log)
    hook = Hook()
    t, create = make(session, make_hooks=lambda s: [hook])
    assert t.start() == (1, 2, 3, 4)
    assert create.cfg.mode == "kXr" and create.cfg.required_extensions == ["XR_EXT_a"]
    assert create.cfg.xr_system_wait_seconds == 1  # never -1: create must not block forever
    assert hook.ticks == 0  # nothing rendered before DeviceIO is attached
    t.begin_rendering()
    assert wait_until(lambda: session.renders >= 3 and hook.ticks >= 3)
    assert t.alive
    assert t.stop_rendering()
    assert log == []  # session survives the end of the frame loop (DeviceIO closes now)
    assert t.destroy()
    assert log == ["destroy"] and session.destroy_thread == "quest-viz"
    assert t.error is None


def test_create_failure_raises_runtime_error_from_start():
    t, _ = make(create_error=RuntimeError("no XR system"))
    with pytest.raises(RuntimeError, match="no XR system"):
        t.start()
    assert t.destroy()


def test_hook_errors_do_not_stop_rendering():
    logs = []
    session = FakeSession([])
    hook = Hook(fail=True)
    t, _ = make(session, logs=logs, make_hooks=lambda s: [hook])
    t.start()
    t.begin_rendering()
    assert wait_until(lambda: session.renders >= 5)
    assert t.alive and t.error is None
    t.stop_rendering()
    t.destroy()
    # rate limited: first error, then one line every 500
    assert sum("camera layer error" in m for m in logs) == 1 + hook.ticks // 500


def test_lost_session_ends_loop_with_error():
    session = FakeSession([], state="kLost")
    t, _ = make(session)
    t.start()
    t.begin_rendering()
    assert wait_until(lambda: t.error is not None)
    assert "kLost" in str(t.error) and not t.alive
    t.stop_rendering()
    assert t.destroy()


def test_stuck_render_does_not_block_shutdown():
    logs = []
    session = FakeSession([], render_delay=0.5)
    t, _ = make(session, logs=logs, join_timeout_s=0.05)
    t.start()
    t.begin_rendering()
    assert wait_until(lambda: session.renders >= 1)
    start = time.monotonic()
    t.stop_rendering()
    t.destroy()
    assert time.monotonic() - start < 0.5
    assert any("still busy" in m for m in logs)
    assert wait_until(lambda: session.destroy_thread == "quest-viz")  # cleans up afterwards
