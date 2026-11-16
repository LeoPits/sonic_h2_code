# Meta Quest 3 teleoperation (Isaac Capture / CloudXR)

[Deployment guide](DEPLOYMENT.md) · [VR setup (PICO)](VR_SETUP.md)

The Quest 3 has no XRoboToolkit full-body stream. Instead it runs the Isaac Capture CloudXR web
client in the Quest Browser; the CloudXR runtime runs on this PC inside the teleop process and
delivers head, controllers and **inside-out body tracking already mapped to the PICO/BD 24-joint
layout**. `interface.teleop.pico --input-source isaac` uses it through
`src/interface/teleop/xr/isaac_xrt.py`, so calibration, modes, the bridge and the runtime are the
same as with PICO. The approach and the client code are adapted from NVIDIA GR00T-WholeBodyControl
(Apache-2.0).

Differences from PICO:
- Legs come from Meta's body tracking (generated, no ankle trackers): POSE-mode lower body is less
  accurate. VR_3PT (upper body from tracking, legs from the planner) is the robust mode.
- VR_3PT wrists and head come from the Quest controllers and headset (precise); the body
  skeleton drives POSE mode only.
- Body tracking may lose fidelity while controllers are held; keep the controllers in hand
  anyway, all mode switches use them.
- POSE is locked out for the Quest (`run_h2_teleop_head_adjust.sh quest` passes
  `--disable-pose-mode` unless `ALLOW_POSE=1`): the estimated legs cannot balance the robot, and
  Quest body-joint axes differ from PICO's, so POSE also needs a joint-frame calibration
  (`--smpl-joint-frame-calibration`, made by the sonic_h2_env `quest-body-record` command).
- Live three-point tracking goes through `TrackingJumpFilter`
  (`src/interface/teleop/tracking_jump_filter.py`): single-sample glitches where the controllers
  and headset jump by ~1 m are dropped and the last good sample is held.

## Requirements
- PC with NVIDIA GPU (NVENC), Quest 3 and PC on the **same Wi-Fi**, no client isolation.
- Environment `.venv_quest` (Python 3.11, `isaacteleop[cloudxr]`), `~/cloudxr.env` with
  `NV_DEVICE_PROFILE=Quest3`. The Docker image builds both.
- Firewall: if `ufw` is active, allow TCP 48322 and UDP for WebRTC from the Wi-Fi subnet, e.g.
  `sudo ufw allow from 192.168.1.0/24 to any port 48322 proto tcp` and
  `sudo ufw allow from 192.168.1.0/24 proto udp` (replace the subnet). Blocked UDP is the typical
  cause of a client that connects but shows no stream.

## Launch (simulation)
One terminal each, in this order:

```bash
bash scripts/run_h2_paper_sim.sh --sim-frequency 500 --realtime-max-lag-ms 250  # 1 simulator
bash scripts/run_sonic_h2_runtime.sh sim          # 2 runtime: wait [READY], press ] or s
bash scripts/run_h2_teleop_head_adjust.sh planner # 3 planner service (locomotion)
bash scripts/run_h2_teleop_head_adjust.sh quest   # 4 CloudXR + Quest tracking manager
bash scripts/run_h2_teleop_head_adjust.sh bridge  # 5 forwards tracking to the runtime
```

On the Quest 3 (Quest Browser), with terminal 4 running:
1. Open `https://<PC-IP>:48322` and accept the self-signed certificate (once; the certificate is
   kept in `~/.cloudxr/certs`).
2. Open the Isaac Capture web client
   `https://nvidia.github.io/IsaacCapture/client/#/real/gear/sonic`, enter the PC IP, set the
   video codec to H.264 if the stream fails, press **Connect** and enter the immersive session.
   Allow hand/body tracking when the browser asks.
3. Terminal 4 prints `[Quest] head=OK body OK` once body tracking arrives.

## Controls (same as PICO)
| Buttons | Action |
|---|---|
| A+B+X+Y (from OFF) | Calibrate (copy the robot's pose: upright, arms along the sides, elbows slightly bent, hands at the same height) and start PLANNER mode |
| Left stick | Walk (starts in slow walk); right stick X turns |
| Left stick click | PLANNER ↔ VR_3PT (arms/head follow you, legs from the planner) |
| A+X | PLANNER ↔ POSE (full body follows you). Ignored with the Quest unless `ALLOW_POSE=1` |
| B+Y | POSE ↔ upper body frozen. Ignored with the Quest unless `ALLOW_POSE=1` |
| A+B / X+Y (press and release) | Next / previous locomotion style |
| Hold left menu (POSE) | Pause full-body tracking |
| Triggers | Close hands |
| A+B+X+Y (any mode) | Stop: runtime goes to damping (restart it to continue) |

Release the simulator elastic band (`9` in the MuJoCo window) only after the policy runs and the
robot stands.

## Troubleshooting
- Terminal 4 always shows `waiting for body tracking data...` until the headset is in the
  immersive session with body tracking granted; `head=OK` alone is printed even without a headset.
- Certificate page does not open: port 48322 blocked (firewall) or wrong IP.
- Client connects, `head=OK` but `no body tracking yet`: body tracking not granted/supported by
  the browser; VR_3PT/POSE need it. Check the Quest Browser permissions and Movement tracking in
  the Quest settings.
- No stream / instant disconnect: UDP blocked by the firewall or Wi-Fi client isolation.
