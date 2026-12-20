#!/usr/bin/env bash
# One graphical-Unity transport experiment: starts the competition controller and the
# GUI player (simulation/tuning/launch_competition_unity_gui.sh), waits for the operator to press
# Connect, then records sensor timing, the bridge pipeline counters, GPU load, CPU
# clocks and per-thread CPU use for SECONDS seconds and prints a summary.
#
#   simulation/transport/capture_unity_transport.sh LABEL [SECONDS]
#
# Variants are chosen with the launcher's environment, for example
#   SDU_APEX_SIM_CPUS=0-3 simulation/transport/capture_unity_transport.sh unity_p_cores
#   SDU_APEX_SIM_EXTRA_ENV="__GL_SYNC_TO_VBLANK=0 vblank_mode=0" ... novsync
#   SDU_APEX_SIM_WINDOW_WIDTH=640 SDU_APEX_SIM_WINDOW_HEIGHT=480 ... small_window
# Output: live_runs/gui_experiments/<time>_LABEL/
set -Eeuo pipefail

label="${1:?usage: capture_unity_transport.sh LABEL [SECONDS]}"
seconds="${2:-60}"
[[ "$label" =~ ^[A-Za-z0-9_-]+$ && "$seconds" =~ ^[0-9]+$ ]] || { echo 'invalid arguments' >&2; exit 2; }
repo_root="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$repo_root/docker/host/select_host_docker_daemon.sh"
controller="${SDU_APEX_CONTAINER:-sdu_apex_autodrive_competition}"
out="$repo_root/live_runs/gui_experiments/$(date +%Y%m%d_%H%M%S)_$label"
mkdir -p "$out"
env | grep -E '^SDU_APEX_' | sort > "$out/environment.txt" || true

# MPC diagnostics (per-cycle status and rejection reasons) for crash analysis: a copy of
# the competition config with diagnostics on replaces the installed YAML for this run.
if [[ "${SDU_APEX_EXPERIMENT_MPC_DIAGNOSTICS:-1}" == 1 && -z "${SDU_APEX_MPC_CONFIG_OVERRIDE:-}" ]]; then
  sed 's/^\(\s*publish_diagnostics:\s*\).*/\1true/' "$repo_root/f1tenth_mpc/config/mpc_competition.yaml" > "$out/mpc_competition_diagnostics.yaml"
  export SDU_APEX_MPC_CONFIG_OVERRIDE="$out/mpc_competition_diagnostics.yaml"
fi

# Refuse to start next to anything left over from an earlier session.
leftover="$(docker ps -a --format '{{.Names}}' | grep -E "^(${controller}|sdu_apex_sim_iros_gui|sdu_apex_recorder_.*)$" || true)"
[[ -z "$leftover" ]] || { echo "Stop these containers first: $leftover" >&2; exit 1; }

launcher=0
pids=()
cleanup() {
  trap - EXIT INT TERM
  for pid in "${pids[@]}"; do kill "$pid" >/dev/null 2>&1 || true; done
  # SIGTERM: a non-interactive shell ignores SIGINT for background jobs. The launcher stops
  # the controller and the player; the recorder runs in its own container.
  if (( launcher > 0 )); then kill -TERM "$launcher" >/dev/null 2>&1 || true; wait "$launcher" 2>/dev/null || true; fi
  docker stop --time 5 "sdu_apex_recorder_$label" >/dev/null 2>&1 || true
  docker rm -f "$controller" sdu_apex_sim_iros_gui >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

"$repo_root/simulation/tuning/launch_competition_unity_gui.sh" > "$out/launcher.log" 2>&1 &
launcher=$!
for _ in $(seq 1 120); do
  docker ps --format '{{.Names}}' | grep -Fxq "$controller" && break
  kill -0 "$launcher" 2>/dev/null || { cat "$out/launcher.log" >&2; exit 1; }
  sleep 1
done
echo "Unity is starting. PRESS CONNECT in the Unity window now (waiting up to 10 minutes)."
if command -v notify-send >/dev/null; then notify-send "Unity transport experiment" "Press Connect ($label)"; fi

ros='source /opt/ros/humble/setup.bash; source /workspace/install/setup.bash'
# Full recording of the run (MCAP) for offline analysis of the drive and any crash.
SDU_APEX_BAG_DIR="$out" SDU_APEX_BAG_NAME=bag SDU_APEX_RECORDER_CONTAINER="sdu_apex_recorder_$label" \
  "$repo_root/docker/competition/record_competition_mcap.sh" > "$out/recorder.log" 2>&1 &
pids+=($!)
docker exec "$controller" bash -c "$ros; ros2 topic echo /odom/bridge_stats std_msgs/msg/String --field data" \
  > "$out/bridge_stats.raw" 2>"$out/bridge_stats.err" &
pids+=($!)
for _ in $(seq 1 600); do
  grep -q '"connected":true' "$out/bridge_stats.raw" 2>/dev/null &&
    grep -Eq '"responses":[1-9]' "$out/bridge_stats.raw" && break
  kill -0 "$launcher" 2>/dev/null || { echo 'launcher exited before Connect' >&2; exit 1; }
  sleep 1
done
grep -Eq '"responses":[1-9]' "$out/bridge_stats.raw" 2>/dev/null || { echo 'Unity never connected; aborting.' >&2; exit 1; }
echo "Connected. Recording for ${seconds} s."

nvidia-smi --query-gpu=utilization.gpu,utilization.memory,clocks.sm,clocks.mem,power.draw,temperature.gpu \
  --format=csv,noheader,nounits -l 1 > "$out/gpu.csv" 2>/dev/null &
pids+=($!)
( for _ in $(seq 1 "$seconds"); do
    printf '%s\n' "$(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq 2>/dev/null | tr '\n' ' ')"
    sleep 1
  done ) > "$out/cpu_freq_khz.txt" &
pids+=($!)
top -H -b -d 1 -n "$seconds" -w 200 > "$out/top_threads.txt" 2>/dev/null &
pids+=($!)
docker exec -i "$controller" bash -c "$ros; python3 - --seconds $seconds --wait-for-imu --json-output /tmp/transport.json" \
  < "$repo_root/simulation/transport/measure_ros_topic_latency.py" > "$out/transport.txt" 2>&1 || true
docker cp "$controller:/tmp/transport.json" "$out/transport.json" >/dev/null 2>&1 || true
python3 "$repo_root/simulation/transport/summarize_unity_transport_capture.py" "$out" | tee "$out/summary.txt"
