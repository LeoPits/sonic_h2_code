#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ROLE="${1:-}"
[[ $# -gt 0 ]] && shift
cd "$ROOT"
# HEAD_CONTROL from the environment (teleop_terminator.sh) wins over the config file
HEAD_CONTROL_ENV="${HEAD_CONTROL:-}"
source "$ROOT/config/h2_head_adjust.env"
HEAD_CONTROL="${HEAD_CONTROL_ENV:-$HEAD_CONTROL}"
# Quest/CloudXR needs Python 3.11 (.venv_quest); PICO uses .venv_teleop. The bridge runs in either.
TELEOP_PYTHON="$ROOT/.venv_teleop/bin/python"
[[ -x "$TELEOP_PYTHON" ]] || TELEOP_PYTHON="$ROOT/.venv_quest/bin/python"
export PYTHONFAULTHANDLER=1   # print the Python stack if a native library segfaults
case "$ROLE" in
  quest-check) exec "$ROOT/.venv_quest/bin/python" -m interface.teleop.xr.isaac_xrt "$@" ;;
  deploy) exec bash "$ROOT/scripts/run_sonic_h2_runtime.sh" real "$@" ;;
  bridge) exec "$TELEOP_PYTHON" -m interface.teleop.bridge "$@" ;;
  # Read-only VR_3PT diagnostics (runtime state + Quest packets -> JSON lines); needs Pinocchio
  diag) exec "$ROOT/.venv_quest/bin/python" -m interface.teleop.teleop_diag "$@" ;;
  planner) exec bash "$ROOT/scripts/run_planner.sh" --publish-only "$@" ;;
  pico|quest)
    PYTHON="$ROOT/.venv_teleop/bin/python"; SOURCE=()
    if [[ "$ROLE" == quest ]]; then
      PYTHON="$ROOT/.venv_quest/bin/python"; SOURCE=(--input-source isaac)
      # Quest legs are estimated, not measured: full-body POSE is locked out unless ALLOW_POSE=1
      [[ "${ALLOW_POSE:-0}" == 1 ]] || SOURCE+=(--disable-pose-mode)
    fi
    COMMAND=("$PYTHON" -m interface.teleop.pico "${SOURCE[@]}"
      --manager --vr3pt-robot-profile g1 --smpl-wrist-source g1
      --head-control "$HEAD_CONTROL" --head-yaw-deg "$HEAD_YAW_DEG"
      --head-pitch-deg "$HEAD_PITCH_DEG" --head-pitch-rate-deg-s "$HEAD_PITCH_RATE_DEG_S"
      --head-stick-deadzone "$HEAD_STICK_DEADZONE")
    if [[ "${1:-}" == --print-command ]]; then printf '%q ' "${COMMAND[@]}"; printf '\n'; exit 0; fi
    exec "${COMMAND[@]}" "$@" ;;
  *) echo "Usage: $0 {pico|quest|quest-check|bridge|diag|planner|deploy} [options]" >&2; exit 2 ;;
esac
