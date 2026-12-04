"""Panorama sphere compensation: the EquirectLayer follows the camera rotation of each frame."""
import math
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

from interface.teleop.camera_feed import CameraFrame
from interface.teleop.xr.camera_layer import (
    CameraDecoder, CameraQuadLayer, _quat_to_matrix, heading_yaw_from_head_xyzw, pano_comp_from_env,
    pano_layer_quat)

np = pytest.importorskip("numpy")

NOW = 1000.0


def about(axis, deg):
    """(w, x, y, z) rotation of deg about a unit axis."""
    h = math.radians(deg) / 2
    return (math.cos(h), *(math.sin(h) * a for a in axis))


def xr_forward(q):
    """Where the image centre (sphere -z) ends up in OpenXR stage space."""
    m = np.array(_quat_to_matrix(q))
    return m @ np.array([0.0, 0.0, -1.0])


def test_identity_keeps_the_centre_straight_ahead():
    q = pano_layer_quat(None)
    assert q == pytest.approx((1.0, 0.0, 0.0, 0.0))
    assert pano_layer_quat((1.0, 0.0, 0.0, 0.0)) == pytest.approx(q)


def test_robot_head_turned_left_draws_the_centre_on_the_left():
    # robot z up: +30 deg yaw = looking left; OpenXR left = -x
    f = xr_forward(pano_layer_quat(about((0, 0, 1), 30)))
    assert f == pytest.approx([-math.sin(math.radians(30)), 0.0, -math.cos(math.radians(30))])


def test_robot_head_pitched_down_draws_the_centre_below():
    # robot y left: +20 deg about y tilts x (forward) down
    f = xr_forward(pano_layer_quat(about((0, 1, 0), 20)))
    assert f == pytest.approx([0.0, -math.sin(math.radians(20)), -math.cos(math.radians(20))])


def test_robot_roll_rolls_the_sphere_about_the_view_axis():
    # roll right (about robot x = forward): the image up vector leans to the right (+x in OpenXR)
    m = np.array(_quat_to_matrix(pano_layer_quat(about((1, 0, 0), 10))))
    assert m @ [0, 0, -1] == pytest.approx([0, 0, -1])
    assert (m @ [0, 1, 0])[0] == pytest.approx(math.sin(math.radians(10)))


def test_heading_yaw_turns_the_whole_sphere():
    f = xr_forward(pano_layer_quat(None, math.radians(90)))
    assert f == pytest.approx([-1.0, 0.0, 0.0], abs=1e-9)  # heading 90 deg left of -z
    f = xr_forward(pano_layer_quat(about((0, 0, 1), -30), math.radians(90)))
    assert f == pytest.approx([-math.cos(math.radians(30)), 0.0, -math.sin(math.radians(30))])


def test_quaternion_has_unit_norm_and_positive_w():
    q = pano_layer_quat(about((0.6, 0.0, 0.8), 170), 2.0)
    assert sum(v * v for v in q) == pytest.approx(1.0)
    assert q[0] >= 0


@pytest.mark.parametrize("deg", [0, 40, -120, 179])
def test_heading_from_headset_pose(deg):
    w, x, y, z = about((0, 1, 0), deg)  # OpenXR: yaw about +y
    pitch = about((1, 0, 0), -25)  # also looking down: does not change the heading
    m = np.array(_quat_to_matrix((w, x, y, z))) @ np.array(_quat_to_matrix(pitch))
    from interface.teleop.xr.camera_layer import _matrix_to_quat
    qw, qx, qy, qz = _matrix_to_quat(m.tolist())
    assert heading_yaw_from_head_xyzw([0, 1.6, 0, qx, qy, qz, qw]) == pytest.approx(math.radians(deg))


def test_comp_env_switch():
    assert pano_comp_from_env("1") is True
    assert pano_comp_from_env("0") is False and pano_comp_from_env("off") is False


def test_frame_header_carries_the_orientation():
    f = CameraFrame(seq=1, t_capture=2.0, source="isaac", jpeg=b"j", projection="equirect",
                    orientation=(1.0, 0.0, 0.0, 0.0))
    back = CameraFrame.from_parts(f.to_parts())
    assert back.orientation == (1.0, 0.0, 0.0, 0.0)
    plain = CameraFrame(seq=1, t_capture=2.0, source="sim", jpeg=b"j")
    assert "orientation" not in plain.header()
    assert CameraFrame.from_parts(plain.to_parts()).orientation is None


# --- layer ----------------------------------------------------------------------------------


class Cfg:
    pass


class FakeEquirect:
    def __init__(self, config):
        self.config, self.placements, self.submits = config, [], 0

    def submit(self, left, right):
        self.submits += 1

    def set_placement(self, placement):
        self.placements.append(placement)

    def set_visible(self, v):
        pass


class FakeSession:
    def __init__(self):
        self.layers = []

    def add_equirect_layer(self, config):
        self.layers.append(FakeEquirect(config))
        return self.layers[-1]

    def add_quad_layer(self, config):
        raise AssertionError("panorama must not use a quad")

    def remove_layer(self, layer):
        pass


@pytest.fixture
def fake_viz(monkeypatch):
    viz = ModuleType("isaacteleop.viz")
    viz.QuadLayerConfig = viz.EquirectLayerConfig = Cfg
    viz.Resolution = lambda w, h: (w, h)
    viz.PixelFormat = NS(kRGBA8="rgba8")
    viz.Pose3D = lambda pos, quat: (pos, quat)
    viz.EquirectLayerPlacement = lambda pose, radius: NS(pose=pose, radius=radius)
    pkg = ModuleType("isaacteleop")
    pkg.viz = viz
    monkeypatch.setitem(sys.modules, "isaacteleop", pkg)
    monkeypatch.setitem(sys.modules, "isaacteleop.viz", viz)
    return viz


class Decoder:
    frame = None

    def get(self):
        return self.frame


def pano(seq, orientation):
    img = np.zeros((32, 64, 4), dtype=np.uint8)
    return (img, img, NOW, seq, "equirect", orientation)


def test_layer_places_the_sphere_with_each_new_frame(fake_viz):
    session, dec = FakeSession(), Decoder()
    heading = [0.0]
    layer = CameraQuadLayer(session, dec, upload=lambda a: a, clock=lambda: NOW, compensate=True,
                            heading=lambda: heading[0], log=lambda m: None)
    q30 = about((0, 0, 1), 30)
    dec.frame = pano(1, q30)
    layer.tick()
    (eq,) = session.layers
    assert eq.config.placement.pose[1] == pytest.approx(pano_layer_quat(q30))
    assert eq.placements[-1].pose[1] == pytest.approx(pano_layer_quat(q30))
    layer.tick()  # same frame: nothing new
    assert len(eq.placements) == 1 and eq.submits == 1
    heading[0] = 0.5
    dec.frame = pano(2, None)  # source without orientation: heading only
    layer.tick()
    assert eq.placements[-1].pose[1] == pytest.approx(pano_layer_quat(None, 0.5))
    assert eq.submits == 2
    assert "no orientation" in layer._pano_status()


def test_layer_without_compensation_keeps_the_sphere_fixed(fake_viz):
    session, dec = FakeSession(), Decoder()
    layer = CameraQuadLayer(session, dec, upload=lambda a: a, clock=lambda: NOW, compensate=False,
                            heading=lambda: 1.0, log=lambda m: None)
    dec.frame = pano(1, about((0, 0, 1), 30))
    layer.tick()
    assert session.layers[0].placements[-1].pose[1] == (1.0, 0.0, 0.0, 0.0)
    assert layer._pano_status() == " | sphere fixed"


def test_decoder_passes_the_orientation(monkeypatch):
    import interface.teleop.xr.camera_layer as cl
    monkeypatch.setattr(cl, "decode_jpeg", lambda data: np.zeros((8, 16, 3), dtype=np.uint8))
    q = about((0, 0, 1), 10)
    sub = NS(latest=lambda: NS(seq=5, jpeg=b"x", eyes=2, t_capture=1.0, projection="equirect",
                               orientation=q))
    dec = CameraDecoder(sub)
    assert dec.step()
    assert dec.get()[5] == q


def test_toolkit_marks_the_heading_from_the_headset():
    from interface.teleop.xr.isaac_xrt import IsaacXRoboToolkit

    got = []
    client = NS(set_camera_heading=got.append, camera="quad", close=lambda: None)
    tk = IsaacXRoboToolkit(client=client)
    assert tk.mark_camera_heading() is None  # no headset pose yet
    w, x, y, z = about((0, 1, 0), 40)
    tk._head = np.array([0, 1.6, 0, x, y, z, w])
    assert tk.mark_camera_heading() == pytest.approx(math.radians(40))
    assert got == [pytest.approx(math.radians(40))]
