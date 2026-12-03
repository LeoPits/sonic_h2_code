"""IsaacTeleopClient with QUEST_CAMERA=quad: Televiz owns the session, DeviceIO borrows it."""
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace as NS

import pytest

from interface.teleop.xr.isaac_xrt import IsaacTeleopClient


@pytest.fixture
def fake_isaacteleop(monkeypatch):
    log = []

    class Tracker:
        def get_head(self, s):
            return None

        get_left_controller = get_right_controller = get_left_hand = get_right_hand = \
            get_body_pose = get_head

    class DeviceIOSession:
        fail = False

        @staticmethod
        def get_required_extensions(trackers):
            return ["XR_EXT_x"]

        @staticmethod
        @contextmanager
        def run(trackers, handles):
            if DeviceIOSession.fail:
                raise RuntimeError("deviceio failed")
            log.append(("deviceio_open", handles))
            try:
                yield NS(update=lambda: log.append("update"))
            finally:
                log.append("deviceio_close")

    deviceio = ModuleType("isaacteleop.deviceio")
    deviceio.HeadTracker = deviceio.HandTracker = deviceio.ControllerTracker = \
        deviceio.FullBodyTracker = Tracker
    deviceio.DeviceIOSession = DeviceIOSession
    oxr = ModuleType("isaacteleop.oxr")
    oxr.OpenXRSessionHandles = lambda *h: ("handles", h)

    def no_plain_session(*a):
        raise AssertionError("quad mode must not open its own OpenXRSession")

    oxr.OpenXRSession = no_plain_session
    pkg = ModuleType("isaacteleop")
    pkg.deviceio, pkg.oxr = deviceio, oxr
    for name, mod in (("isaacteleop", pkg), ("isaacteleop.deviceio", deviceio),
                      ("isaacteleop.oxr", oxr)):
        monkeypatch.setitem(sys.modules, name, mod)
    return NS(log=log, DeviceIOSession=DeviceIOSession)


class FakeViz:
    instances = []

    def __init__(self, extensions, app_name, make_hooks=None, log=None, fail_start=False):
        self.extensions, self.make_hooks, self.log = extensions, make_hooks, log
        self.error, self.fail_start = None, fail_start
        FakeViz.instances.append(self)

    def start(self):
        if self.fail_start:
            raise RuntimeError("no XR system")
        self.log.append("viz_start")
        return (10, 20, 30, 40)

    def begin_rendering(self):
        self.log.append("viz_render")

    def stop_rendering(self):
        self.log.append("viz_stop_rendering")
        return True

    def destroy(self):
        self.log.append("viz_destroy")
        return True


def client(fake, **kw):
    fail = kw.pop("fail_start", False)
    return IsaacTeleopClient(camera="quad", viz_thread_factory=lambda e, a, make_hooks: FakeViz(
        e, a, make_hooks, fake.log, fail), **kw)


def test_rejects_unknown_camera_mode():
    with pytest.raises(ValueError):
        IsaacTeleopClient(camera="cylinder")


def test_default_camera_is_off():
    assert IsaacTeleopClient().camera == "off"


def test_quad_opens_deviceio_on_viz_handles_and_tears_down_in_order(fake_isaacteleop):
    log = fake_isaacteleop.log
    c = client(fake_isaacteleop)
    assert c.try_open_session()
    assert FakeViz.instances[-1].extensions == ["XR_EXT_x"]
    assert log == ["viz_start", ("deviceio_open", ("handles", (10, 20, 30, 40))), "viz_render"]
    assert c.poll() is not None
    log.clear()
    c.close_session()
    assert log == ["viz_stop_rendering", "deviceio_close", "viz_destroy"]
    assert not c.connected


def test_viz_start_failure_waits_for_headset(fake_isaacteleop):
    c = client(fake_isaacteleop, fail_start=True)
    assert not c.try_open_session()
    assert fake_isaacteleop.log == ["viz_destroy"]  # thread told to clean up whatever it made
    assert not c.connected


def test_deviceio_failure_destroys_viz(fake_isaacteleop):
    fake_isaacteleop.DeviceIOSession.fail = True
    c = client(fake_isaacteleop)
    assert not c.try_open_session()
    assert fake_isaacteleop.log == ["viz_start", "viz_destroy"]


def test_render_error_reopens_session(fake_isaacteleop):
    log = fake_isaacteleop.log
    c = client(fake_isaacteleop)
    c.try_open_session()
    FakeViz.instances[-1].error = RuntimeError("Televiz session ended (state kLost)")
    log.clear()
    assert c.poll() is None
    assert log == ["viz_stop_rendering", "deviceio_close", "viz_destroy"]
    assert not c.connected
    assert c.try_open_session()  # next attempt builds a fresh Televiz session
    assert FakeViz.instances[-1].error is None


def test_camera_hooks_build_quad_layer_with_geometry(fake_isaacteleop):
    c = client(fake_isaacteleop, camera_distance_m=2.0, camera_size_m=0.8, camera_height_m=-0.2)
    assert c._make_camera_hooks("session") == []  # no decoder before start_runtime
    c._decoder = object()
    (layer,) = c._make_camera_hooks("session")
    assert (layer.session, layer.distance_m, layer.size_m, layer.height_m) == \
        ("session", 2.0, 0.8, -0.2)
