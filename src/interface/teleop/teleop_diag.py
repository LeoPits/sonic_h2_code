"""Read-only VR_3PT diagnostics: what the robot really does with the targets.

Listens to the runtime state (PUB :5559) and to the Quest manager packets (PUB :5556, topic
"planner") and writes one JSON line every 0.1 s:

  t          unix time
  vr         1 when the packet carries VR_3PT targets (else only robot state is logged)
  mode, speed  planner gait and stick speed sent by the Quest manager
  facing_yaw  commanded facing direction (deg, right stick turns it); since 2026-11-23
  pelvis_rpy  pelvis IMU (lowstate imu_state) roll, pitch, yaw (deg); pitch > 0 = leaning forward
  legs_dq    RMS of the 12 leg joint velocities (rad/s): steps and balance corrections
  pelvis_feet  pelvis position over the middle of the feet (cm, gravity-levelled, pelvis
             heading): x < 0 = pelvis behind the feet
  tgt_l, tgt_r  wrist targets sent to the encoder (G1 pelvis frame, m)
  g1_l, g1_r  measured wrists, measured joints through the G1 FK (same space as the targets)
  h2_l, h2_r  measured wrists through the H2 FK (real robot space, m)
  err_l, err_r  |target - measured G1 wrist| (cm)
  oerr_l, oerr_r  wrist orientation error, target vs measured G1 wrist (deg), and the same as a
             rotation vector in the target hand frame (oax_l, oax_r: about the wrist axes,
             x along the hand = roll, y = wrist pitch axis, z = wrist yaw axis; deg)
  wj_l, wj_r  measured H2 wrist roll, pitch, yaw (deg). The H2 wrist pitch only reaches +-33 deg
             and yaw +-70 deg (G1: +-92 deg), so a hand bent further must be reached otherwise

With QUEST_ARMS=ik (arms="ik", since 2026-11-24) the IK solves G1 angles in G1 space, so err
and oerr stay comparable with plain VR_3PT (measured joints through the G1 FK):
  tgt_l, tgt_r  hand targets given to the IK (G1 pelvis frame, m)
  ikres_l, ikres_r  |target - G1 FK of the angles sent| (cm): what the IK could not reach
  cmd_l, cmd_r  |G1 FK of the angles sent - measured G1 wrist| (cm): how well the policy follows
  qerr_l, qerr_r  largest |sent - measured| over the 7 arm joints (deg, measured H2 joints read
             as G1 angles, as the calibration does); qerr_w the same, waist

It never sends anything. Run: scripts/run_h2_teleop_head_adjust.sh diag --out FILE
`./start_simulation.sh analyze` reads the file (diag.log) next to quest.log.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import zmq
from scipy.spatial.transform import Rotation as sRot

from interface.kinematics.g1 import instantiate_g1_robot_model
from interface.kinematics.h2 import instantiate_h2_robot_model
from interface.teleop.bridge import unpack
from interface.teleop.arm_ik import ARM_NAMES, UPPER_NAMES, WAIST_NAMES
from interface.teleop.h2_vr3pt_kinematics import (
    g1_feedback_from_runtime_state,
    h2_configuration_from_g1_compatible_feedback,
    h2_local_joints_from_g1_compatible_feedback,
)
from interface.teleop.visualization import get_g1_key_frame_poses

# The 12 leg joints are DDS 0..11 in the H2 native order (see g1_feedback_from_runtime_state).
H2_DDS_LEGS = np.arange(12)
FOOT_FRAMES = ("left_ankle_roll_link", "right_ankle_roll_link")
# H2 local joint indices of wrist roll, pitch, yaw (H2_JOINT_NAMES_LOCAL)
H2_WRISTS = {"l": [21, 22, 23], "r": [28, 29, 30]}


def _r(values, scale=1.0, digits=3):
    return [round(float(v) * scale, digits) for v in values]


class Kinematics:
    def __init__(self):
        self.g1 = instantiate_g1_robot_model()
        self.h2 = instantiate_h2_robot_model()

    def wrists_and_feet(self, dds_q):
        feedback = g1_feedback_from_runtime_state(dds_q)
        q_g1 = self.g1.get_configuration_from_actuated_joints(body_actuated_joint_values=feedback)
        g1 = get_g1_key_frame_poses(self.g1, q=q_g1)
        q_h2 = h2_configuration_from_g1_compatible_feedback(self.h2, feedback)
        h2 = get_g1_key_frame_poses(self.h2, q=q_h2)
        self.h2.cache_forward_kinematics(q_h2)
        feet = [self.h2.frame_placement(name).translation.copy() for name in FOOT_FRAMES]
        local = h2_local_joints_from_g1_compatible_feedback(feedback)
        wrist_joints = {side: np.degrees(local[idx]) for side, idx in H2_WRISTS.items()}
        g1_rot = {side: sRot.from_quat(g1[f"{name}_wrist"]["orientation_wxyz"], scalar_first=True)
                  for side, name in (("l", "left"), ("r", "right"))}
        self.q_g1 = q_g1
        return ((g1["left_wrist"]["position"], g1["right_wrist"]["position"]),
                (h2["left_wrist"]["position"], h2["right_wrist"]["position"]), feet,
                g1_rot, wrist_joints)

    def ik_rows(self, upper_sent, g1_wrists, g1_rot, ik_target):
        """QUEST_ARMS=ik fields (G1 space); call after wrists_and_feet (uses the measured q)."""
        sent = dict(zip(UPPER_NAMES, np.asarray(upper_sent, dtype=np.float64)))
        q = self.q_g1.copy()
        for name, value in sent.items():
            q[self.g1.dof_index(name)] = value
        cmd = get_g1_key_frame_poses(self.g1, q=q)
        target = np.asarray(ik_target, dtype=np.float64).reshape(2, 7)
        row = {"arms": "ik"}
        for i, (side, name) in enumerate((("l", "left"), ("r", "right"))):
            tgt, quat = target[i, :3], target[i, 3:]
            cmd_pos = cmd[f"{name}_wrist"]["position"]
            row[f"tgt_{side}"] = _r(tgt)
            row[f"err_{side}"] = round(100 * float(np.linalg.norm(tgt - g1_wrists[i])), 1)
            row[f"ikres_{side}"] = round(100 * float(np.linalg.norm(tgt - cmd_pos)), 1)
            row[f"cmd_{side}"] = round(100 * float(np.linalg.norm(cmd_pos - g1_wrists[i])), 1)
            err = (sRot.from_quat(quat, scalar_first=True).inv() * g1_rot[side]).as_rotvec(degrees=True)
            row[f"oerr_{side}"] = round(float(np.linalg.norm(err)), 1)
            row[f"oax_{side}"] = _r(err, digits=1)
            arm = [abs(sent[n] - self.q_g1[self.g1.dof_index(n)]) for n in ARM_NAMES[name]]
            row[f"qerr_{side}"] = round(float(np.degrees(max(arm))), 1)
        waist = [abs(sent[n] - self.q_g1[self.g1.dof_index(n)]) for n in WAIST_NAMES]
        row["qerr_w"] = round(float(np.degrees(max(waist))), 1)
        return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", default="tcp://127.0.0.1:5559")
    parser.add_argument("--tracking", default="tcp://127.0.0.1:5556")
    parser.add_argument("--out", required=True)
    parser.add_argument("--period", type=float, default=0.1)
    args = parser.parse_args(argv)

    kin = Kinematics()
    context = zmq.Context.instance()
    state_sock = context.socket(zmq.SUB)
    state_sock.setsockopt(zmq.LINGER, 0); state_sock.setsockopt(zmq.CONFLATE, 1)
    state_sock.setsockopt_string(zmq.SUBSCRIBE, ""); state_sock.connect(args.state)
    track_sock = context.socket(zmq.SUB)
    track_sock.setsockopt(zmq.LINGER, 0); track_sock.setsockopt(zmq.RCVHWM, 16)
    track_sock.setsockopt_string(zmq.SUBSCRIBE, "planner"); track_sock.connect(args.tracking)

    state = state_at = packet = None
    packet_at = 0.0
    next_write = time.monotonic()
    errors = 0
    print(f"[Diag] logging VR_3PT diagnostics to {args.out} every {args.period:.2f} s", flush=True)
    with open(args.out, "a", buffering=1) as out:
        while True:
            now = time.monotonic()
            if state_sock.poll(10):
                try:
                    state = json.loads(state_sock.recv()); state_at = now
                except ValueError:
                    pass
            for _ in range(32):
                if not track_sock.poll(0):
                    break
                try:
                    topic, data = unpack(track_sock.recv())
                    if topic == "planner":
                        packet, packet_at = data, now
                except (ValueError, KeyError, TypeError):
                    pass
            if now < next_write:
                continue
            next_write = now + args.period
            if state is None or now - state_at > 0.5:
                continue
            try:
                q = np.asarray(state["joint_pos"], dtype=np.float64)
                dq = np.asarray(state["joint_vel"], dtype=np.float64)
                root = sRot.from_quat(state["root_quat"], scalar_first=True)
                (g1_l, g1_r), (h2_l, h2_r), feet, g1_rot, wrist_joints = kin.wrists_and_feet(q)
                yaw, pitch, roll = root.as_euler("ZYX", degrees=True)
                # Feet in a gravity-levelled frame that keeps the pelvis heading.
                level = sRot.from_euler("ZYX", [0.0, pitch, roll], degrees=True)
                mid = level.apply(0.5 * (feet[0] + feet[1]))
                row = {
                    "t": round(time.time(), 3),
                    "phase": state.get("phase"), "policy": bool(state.get("policy_enabled")),
                    "pelvis_rpy": _r([roll, pitch, yaw], digits=1),
                    "legs_dq": round(float(np.sqrt(np.mean(dq[H2_DDS_LEGS] ** 2))), 3),
                    "pelvis_feet": _r(-mid[:2], 100, 1),
                    "g1_l": _r(g1_l), "g1_r": _r(g1_r), "h2_l": _r(h2_l), "h2_r": _r(h2_r),
                    "wj_l": _r(wrist_joints["l"], digits=1), "wj_r": _r(wrist_joints["r"], digits=1),
                    "vr": 0,
                }
                if packet is not None and now - packet_at < 0.25:
                    row["mode"] = int(packet["mode"][0])
                    row["speed"] = round(float(packet.get("speed", [-1])[0]), 2)
                    if "facing" in packet:
                        fx, fy = (float(v) for v in np.asarray(packet["facing"]).reshape(-1)[:2])
                        row["facing_yaw"] = round(float(np.degrees(np.arctan2(fy, fx))), 1)
                    if "ik_target" in packet and "upper_body_position" in packet:
                        row["vr"] = 1
                        row.update(kin.ik_rows(packet["upper_body_position"], (g1_l, g1_r), g1_rot,
                                               packet["ik_target"]))
                    elif "vr_position" in packet:
                        tgt = packet["vr_position"].reshape(3, 3)
                        row.update(vr=1, tgt_l=_r(tgt[0]), tgt_r=_r(tgt[1]),
                                   err_l=round(100 * float(np.linalg.norm(tgt[0] - g1_l)), 1),
                                   err_r=round(100 * float(np.linalg.norm(tgt[1] - g1_r)), 1))
                        if "vr_orientation" in packet:
                            quats = packet["vr_orientation"].reshape(3, 4)
                            for i, side in enumerate(("l", "r")):
                                target = sRot.from_quat(quats[i], scalar_first=True)
                                # measured relative to target, in the target hand frame
                                err = (target.inv() * g1_rot[side]).as_rotvec(degrees=True)
                                row[f"oerr_{side}"] = round(float(np.linalg.norm(err)), 1)
                                row[f"oax_{side}"] = _r(err, digits=1)
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
            except (KeyError, ValueError, TypeError) as error:
                errors += 1
                if errors <= 5:
                    print(f"[Diag] skipped a sample: {error}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
