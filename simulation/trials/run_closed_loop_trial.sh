#!/usr/bin/env bash
# Supervised closed-loop MPC trial against the Unity simulator.
#
#   simulation/trials/run_closed_loop_trial.sh {practice|competition|icra} RUN_ID
#
# The controller is built from the bind-mounted working tree inside the
# development image, so every run exercises the current source. Results are
# written to live_runs/RUN_ID (ignored by git).
#
# Optional environment:
#   SDU_APEX_TRIAL_TOTAL_LAPS         warm-up lap plus scored laps (default 6)
#   SDU_APEX_TRIAL_TRAJECTORY_FILE    raceline override for either track (inside the repository)
#   SDU_APEX_TRIAL_WALL_TIMEOUT_S     supervisor wall-clock limit (default 240)
#   SDU_APEX_MPC_PARAMETER_OVERLAY    MPC YAML overlay inside the repository
#   SDU_APEX_TRIAL_AMCL_OVERLAY       complete AMCL track override inside the repository
#   SDU_APEX_MPC_NATIVE_TUNING / SDU_APEX_MPC_LTO   "true" for -march=native/LTO
#   SDU_APEX_MPC_HORIZON             prediction stages of 25 ms (default 30)
#   SDU_APEX_TRIAL_CPU_ISOLATION     "false" disables the detected CPU profile
set -euo pipefail
repo_root="$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
cd "$repo_root"
source docker/host/select_host_docker_daemon.sh
if [[ $# -ne 2 ]]; then
  echo "Usage: run_closed_loop_trial.sh {practice|competition|icra} RUN_ID" >&2
  exit 2
fi
track="$1"
run_id="$2"
[[ "$run_id" =~ ^[[:alnum:]_-]+$ ]] || exit 2
amcl_config=f1tenth_localization/config/gpu_amcl_cpp_params.yaml
case "$track" in
  practice)
    map=f1tenth_planning/maps/practice.yaml
    trajectory=${SDU_APEX_TRIAL_TRAJECTORY_FILE:-f1tenth_planning/trajectories/practice/raceline.csv}
    mpc_config=f1tenth_mpc/config/mpc_practice.yaml
    amcl_overlay=
    initial_pose='{"x":0.8,"y":3.1592,"yaw":-1.5708251687330668}'
    min_lap_distance_m=0
    ;;
  competition)
    map=f1tenth_planning/maps/competition.yaml
    trajectory=${SDU_APEX_TRIAL_TRAJECTORY_FILE:-f1tenth_planning/trajectories/competition/raceline.csv}
    mpc_config=f1tenth_mpc/config/mpc_competition.yaml
    amcl_overlay=f1tenth_localization/config/amcl_iros.yaml
    initial_pose='{"x":-0.4476,"y":-3.7823,"yaw":-1.5471}'
    min_lap_distance_m=25
    ;;
  icra)
    map=f1tenth_planning/maps/icra.yaml
    trajectory=${SDU_APEX_TRIAL_TRAJECTORY_FILE:-f1tenth_planning/trajectories/icra/raceline.csv}
    mpc_config=f1tenth_mpc/config/mpc_competition.yaml
    amcl_overlay=f1tenth_localization/config/amcl_icra.yaml
    initial_pose='{"x":0.0,"y":0.0,"yaw":-1.5708779766}'
    min_lap_distance_m=25
    ;;
  *) echo "Unknown track: $track" >&2; exit 2 ;;
esac
# Resolve once so the manifest and launcher use the same simulator image.
sim_track="$track"
[[ "$track" != competition ]] || sim_track=iros
manifest_sim_image="${SDU_APEX_SIM_IMAGE_OVERRIDE:-$(awk -v track="$sim_track" '$1 == track {print $2; exit}' "$repo_root/simulation/unity_images.tsv")}"
[[ -n "$manifest_sim_image" ]] || { echo "No Unity image configured for $sim_track." >&2; exit 2; }
# The hardware is compute constrained: trials never run on a throttled profile.
if command -v powerprofilesctl >/dev/null &&
    [[ "$(powerprofilesctl get)" != performance ]]; then
  echo "Trials require the host Performance power profile (powerprofilesctl set performance)." >&2
  exit 2
fi
# An experiment overlay replaces the track-specific layer, not the shared base.
track_amcl_overlay="$amcl_overlay"
if [[ -n "${SDU_APEX_TRIAL_AMCL_OVERLAY:-}" ]]; then
  [[ -f "$SDU_APEX_TRIAL_AMCL_OVERLAY" ]] || { echo 'Missing AMCL experiment overlay' >&2; exit 2; }
  override="$(realpath -- "$SDU_APEX_TRIAL_AMCL_OVERLAY")"
  case "$override" in
    "$repo_root"/*) ;;
    *) echo 'AMCL experiment overlay must be inside the repository' >&2; exit 2 ;;
  esac
  amcl_overlay="$override"
fi
mpc_overlay="${SDU_APEX_MPC_PARAMETER_OVERLAY:-}"
if [[ -n "$mpc_overlay" ]]; then
  [[ -f "$mpc_overlay" ]] || { echo 'Missing MPC overlay' >&2; exit 2; }
  mpc_overlay="$(realpath -- "$mpc_overlay")"
  case "$mpc_overlay" in
    "$repo_root"/*) ;;
    *) echo 'MPC parameter overlay must be inside the repository bind mount.' >&2; exit 2 ;;
  esac
fi
trial_timeout_s="${SDU_APEX_TRIAL_WALL_TIMEOUT_S:-240}"
[[ "$trial_timeout_s" =~ ^[1-9][0-9]*$ ]] || {
  echo 'SDU_APEX_TRIAL_WALL_TIMEOUT_S must be a positive integer' >&2; exit 2;
}
# This profile belongs to the trial supervisor, which owns all three containers.
# Reserve complete physical cores; never assume this numbering on another host.
trial_cpu_topology_supported() {
  [[ -r /sys/devices/system/cpu/online &&
     "$(</sys/devices/system/cpu/online)" == 0-15 ]] || return 1
  local cpu siblings
  for cpu in 0 2 4 6 8 10 12 13 14 15; do
    siblings="/sys/devices/system/cpu/cpu${cpu}/topology/thread_siblings_list"
    [[ -r "$siblings" ]] || return 1
    if (( cpu < 12 )); then
      [[ "$(<"$siblings")" == "$cpu-$((cpu + 1))" ]] || return 1
    else
      [[ "$(<"$siblings")" == "$cpu" ]] || return 1
    fi
  done
}
case "${SDU_APEX_TRIAL_CPU_ISOLATION:-true}" in
  true)
    if trial_cpu_topology_supported; then
      export SDU_APEX_CPUSET_CPUS="${SDU_APEX_CPUSET_CPUS-0,2,4,6,8-11}"
      export SDU_APEX_MPC_RUNTIME_AFFINITY_CPUS="${SDU_APEX_MPC_RUNTIME_AFFINITY_CPUS-9,11}"
      export SDU_APEX_MPC_CPUSET_CPUS="${SDU_APEX_MPC_CPUSET_CPUS-0,2,4,6,8,10}"
      export SDU_APEX_MPC_JACOBIAN_THREADS="${SDU_APEX_MPC_JACOBIAN_THREADS-6}"
      export SDU_APEX_SIM_CPUSET_CPUS="${SDU_APEX_SIM_CPUSET_CPUS-12-15}"
      export SDU_APEX_SIM_RUNTIME_AFFINITY_CPUS="${SDU_APEX_SIM_RUNTIME_AFFINITY_CPUS-$SDU_APEX_SIM_CPUSET_CPUS}"
      export SDU_APEX_RECORDER_CPUSET_CPUS="${SDU_APEX_RECORDER_CPUSET_CPUS-12-15}"
      export OMP_NUM_THREADS="${OMP_NUM_THREADS-6}"
      export OMP_PROC_BIND="${OMP_PROC_BIND-spread}"
      if [[ ! -v OMP_PLACES ]]; then
        export OMP_PLACES='{0},{2},{4},{6},{8},{10}'
      fi
      export OMP_WAIT_POLICY="${OMP_WAIT_POLICY-active}"
      export GOMP_SPINCOUNT="${GOMP_SPINCOUNT-1000000}"
    fi
    ;;
  false) ;;
  *) echo 'SDU_APEX_TRIAL_CPU_ISOLATION must be true or false' >&2; exit 2 ;;
esac
controller_cpuset="${SDU_APEX_TRIAL_CONTROLLER_CPUSET_CPUS:-${SDU_APEX_CPUSET_CPUS:-0-11}}"
runtime_affinity="${SDU_APEX_TRIAL_RUNTIME_AFFINITY_CPUS:-${SDU_APEX_MPC_RUNTIME_AFFINITY_CPUS:-}}"
# The Unity bridge, ROS topics and 40 Hz controller are one shared simulation
# domain; concurrent trials would corrupt each other's command epochs.
exec {trial_lock_fd}>"${TMPDIR:-/tmp}/sdu_apex_trial.lock"
if ! flock -n "$trial_lock_fd"; then
  echo "Another trial already owns the simulator/ROS domain" >&2
  exit 73
fi
mkdir -p live_runs
if [[ ( -n "$amcl_overlay" || -n "$mpc_overlay" ) && "$(realpath -- live_runs)" != "$repo_root/"* ]]; then
  echo 'Parameter overlay snapshots require live_runs inside the repository bind mount' >&2
  exit 2
fi
touch live_runs/COLCON_IGNORE
run_dir="live_runs/$run_id"
[[ ! -e "$run_dir" ]] || { echo "Run already exists: $run_dir" >&2; exit 2; }
# These are artificial delays in the DEVELOPMENT bridge, not MPC prediction
# parameters. Record them for every trial: runs with different latency models
# must never be compared as if they came from the same experimental plant.
export SDU_APEX_DEV_SENSOR_DELAY_MS="${SDU_APEX_DEV_SENSOR_DELAY_MS:-0}"
export SDU_APEX_DEV_SENSOR_MIN_AGE_MS="${SDU_APEX_DEV_SENSOR_MIN_AGE_MS:-0}"
export SDU_APEX_DEV_ACTUATOR_DELAY_MS="${SDU_APEX_DEV_ACTUATOR_DELAY_MS:-0}"
python3 - <<'PY_VALIDATE_LATENCY'
import math,os
for key in ('SDU_APEX_DEV_SENSOR_DELAY_MS','SDU_APEX_DEV_SENSOR_MIN_AGE_MS','SDU_APEX_DEV_ACTUATOR_DELAY_MS'):
    try:value=float(os.environ[key])
    except ValueError:raise SystemExit(f'{key} must be numeric')
    if not math.isfinite(value) or not 0 <= value <= 75:
        raise SystemExit(f'{key} must be finite in [0,75] ms')
if (float(os.environ['SDU_APEX_DEV_SENSOR_MIN_AGE_MS'])>0 and
        float(os.environ['SDU_APEX_DEV_SENSOR_DELAY_MS'])>0):
    raise SystemExit('Choose sensor minimum age OR additional sensor delay, not both')
PY_VALIDATE_LATENCY
total_laps="${SDU_APEX_TRIAL_TOTAL_LAPS:-6}"
[[ "$total_laps" =~ ^[0-9]+$ && "$total_laps" -ge 2 ]] || {
  echo 'SDU_APEX_TRIAL_TOTAL_LAPS must include warm-up plus >=1 scored lap' >&2
  exit 2
}
controller="${run_id}_controller"
simulator="${run_id}_sim"
recorder="rec_${run_id}"
mkdir -p "$run_dir"
python3 - "$run_dir" "$track" <<'PY_LATENCY_MANIFEST'
import json,os,pathlib,sys
path=pathlib.Path(sys.argv[1])/'latency_profile.json'
path.write_text(json.dumps({
    'schema_version':1,
    'simulator_track':sys.argv[2],
    'mode':'development_bridge_transport_injection',
    'sensor_publish_extra_delay_ms':float(os.environ['SDU_APEX_DEV_SENSOR_DELAY_MS']),
    'sensor_publish_minimum_age_ms':float(os.environ['SDU_APEX_DEV_SENSOR_MIN_AGE_MS']),
    'command_application_extra_delay_ms':float(os.environ['SDU_APEX_DEV_ACTUATOR_DELAY_MS']),
    'note':'Additional delays over unmodified batchmode; synthetic delay alone does not establish GUI/physics parity',
},indent=2)+'\n')
PY_LATENCY_MANIFEST
set -- --config "mpc=$mpc_config" --config "amcl=$amcl_config"
cp -- "$mpc_config" "$run_dir/mpc_parameters.yaml"
cp -- "$amcl_config" "$run_dir/amcl_parameters.yaml"
if [[ -n "$amcl_overlay" ]]; then
  cp -- "$amcl_overlay" "$run_dir/amcl_overlay.yaml"
  amcl_overlay="$run_dir/amcl_overlay.yaml"
  if [[ -n "${SDU_APEX_TRIAL_AMCL_OVERLAY:-}" ]]; then
    python3 - "$amcl_overlay" "$track_amcl_overlay" <<'PY_AMCL_OVERLAY'
from pathlib import Path
import sys
import yaml
from apex_studio.analysis.write_run_manifest import validate_node_overlay

candidate = Path(sys.argv[1])
validate_node_overlay(candidate, "gpu_amcl_cpp")
if sys.argv[2]:
    def keys(path):
        sections = yaml.safe_load(path.read_text(encoding="utf-8"))
        return {key for section in sections.values() for key in section["ros__parameters"]}
    missing = keys(Path(sys.argv[2])) - keys(candidate)
    if missing:
        sys.exit("AMCL experiment overlay must preserve track keys: " + ", ".join(sorted(missing)))
PY_AMCL_OVERLAY
  fi
  set -- "$@" --config "amcl_overlay=$amcl_overlay"
fi
if [[ -n "$mpc_overlay" ]]; then
  cp -- "$mpc_overlay" "$run_dir/mpc_overlay.yaml"
  mpc_overlay="$run_dir/mpc_overlay.yaml"
  set -- "$@" --config "overlay=$mpc_overlay"
fi
# Record the actual worker parameter, including the runtime default and overlay.
jacobian_workers="$(python3 - "$mpc_config" "$mpc_overlay" <<'PY'
import os, sys, yaml
from pathlib import Path
from apex_studio.analysis.write_run_manifest import validate_mpc_overlay
parameters = yaml.safe_load(Path(sys.argv[1]).read_text())["/**"]["ros__parameters"]
if os.environ.get("SDU_APEX_MPC_JACOBIAN_THREADS"):
    parameters["jacobian_threads"] = int(os.environ["SDU_APEX_MPC_JACOBIAN_THREADS"])
if sys.argv[2]:
    validate_mpc_overlay(Path(sys.argv[2]))
    for entry in yaml.safe_load(Path(sys.argv[2]).read_text()).values():
        parameters.update(entry["ros__parameters"])
print(parameters["jacobian_threads"])
PY
)"
{
  printf 'controller_container=%s\nros_background=%s\nmpc=%s\nsimulator=%s\nrecorder=%s\njacobian_workers=%s\n' \
    "$controller_cpuset" "$runtime_affinity" "${SDU_APEX_MPC_CPUSET_CPUS:-}" \
    "${SDU_APEX_SIM_RUNTIME_AFFINITY_CPUS:-}" "${SDU_APEX_RECORDER_CPUSET_CPUS:-}" "$jacobian_workers"
  printf 'power_profile=%s\n' "$(powerprofilesctl get 2>/dev/null || echo unavailable)"
  env | sort | rg '^(OMP_|GOMP_)' || true
} > "$run_dir/cpu_isolation.txt"
python3 apex_studio/analysis/write_run_manifest.py --run-id "$run_id" \
  --output "$run_dir/run_manifest.json" --acknowledge-not-started \
  --track "$track" --unity-mode batchmode \
  --simulator-image "$manifest_sim_image" \
  --controller-image "${SDU_APEX_IMAGE:-sdu-apex-autodrive:dev}" \
  --simulator-container "$simulator" --controller-container "$controller" \
  --map "$map" --trajectory "$trajectory" "$@" \
  --initial-pose "$initial_pose" \
  --supervisor "simulation/trials/supervise_trial_containers.sh $controller $simulator $recorder mpc-lap-$total_laps $trial_timeout_s" \
  --diagnostics on --ros-executor-threads 4 \
  --openmp-threads "${OMP_NUM_THREADS:-8}" \
  --jacobian-workers "$jacobian_workers"

cleanup() {
  if [[ -n "${host_monitor_job:-}" ]]; then
    kill "$host_monitor_job" 2>/dev/null || true
    wait "$host_monitor_job" 2>/dev/null || true
  fi
  docker stop --timeout 0 "$simulator" >/dev/null 2>&1 || true
  docker kill --signal SIGINT "$recorder" "$controller" >/dev/null 2>&1 || true
}
trap cleanup EXIT
env AUTODRIVE_REBUILD=0 SDU_APEX_MPC_PARAMETER_OVERLAY="$mpc_overlay" \
  SDU_APEX_AMCL_PARAMETER_OVERLAY="$amcl_overlay" \
  SDU_APEX_CONTAINER="$controller" \
  SDU_APEX_CPUSET_CPUS="$controller_cpuset" \
  SDU_APEX_MPC_RUNTIME_AFFINITY_CPUS="$runtime_affinity" \
  SDU_APEX_MPC_PUBLISH_DIAGNOSTICS=true \
  SDU_APEX_MPC_START_DELAY_SEC=2 SDU_APEX_DEV_SIM_RESET_ENABLED=true \
  SDU_APEX_MAP_YAML="$map" SDU_APEX_TRAJECTORY_FILE="$trajectory" \
  simulation/trials/launch_development_controller.sh >"$run_dir/controller.log" 2>&1 &
controller_job=$!
env SDU_APEX_RUN_ID="$run_id" SDU_APEX_RECORDER_CONTAINER="$recorder" \
  simulation/trials/record_trial_rosbag.sh >"$run_dir/recorder.log" 2>&1 &
recorder_job=$!
watcher_job=
reset_job=
check_watcher() {
  if [[ -n "$watcher_job" ]] && ! kill -0 "$watcher_job" 2>/dev/null; then
    echo "Trial watcher exited during startup; see $run_dir/watcher.log." >&2
    return 1
  fi
}
wait_log() {
  local log_file="$1" pattern="$2"
  for _ in $(seq 1 240); do
    check_watcher || return 1
    if [[ -f "$log_file" ]] && rg -q "$pattern" "$log_file"; then return; fi
    if [[ -n "$reset_job" ]] && ! kill -0 "$reset_job" 2>/dev/null && ! wait "$reset_job"; then
      echo "Trial reset command failed; see $run_dir/reset.log." >&2
      return 1
    fi
    kill -0 "$controller_job" && kill -0 "$recorder_job" || return 1
    sleep 1
  done
  echo "Timed out waiting for $pattern in $log_file" >&2
  return 1
}
wait_log "$run_dir/controller.log" 'Loaded MPC trajectory'
wait_log "$run_dir/recorder.log" Recording
env SDU_APEX_WATCH_STALL_TIMEOUT_S=30 \
  SDU_APEX_MPC_RUNTIME_AFFINITY_CPUS="$runtime_affinity" \
  SDU_APEX_WATCH_MIN_DISTANCE_PER_LAP_M="$min_lap_distance_m" \
  simulation/trials/supervise_trial_containers.sh "$controller" "$simulator" "$recorder" \
  "mpc-lap-$total_laps" "$trial_timeout_s" >"$run_dir/watcher.log" 2>&1 &
watcher_job=$!
wait_log "$run_dir/watcher.log" WATCHER_READY
# A reset pulse makes the live modules start from a clean spawn state.
reset_prefix=()
if [[ -n "$runtime_affinity" ]]; then
  reset_prefix=(taskset --cpu-list "$runtime_affinity")
fi
docker exec "$controller" "${reset_prefix[@]}" bash -lc \
  'source /opt/ros/humble/setup.bash; timeout 10s ros2 topic pub -r 5 /autodrive/reset_command std_msgs/msg/Bool "{data: true}" >/dev/null; ros2 topic pub --once /autodrive/reset_command std_msgs/msg/Bool "{data: false}" >/dev/null' \
  >"$run_dir/reset.log" 2>&1 &
reset_job=$!
wait_log "$run_dir/controller.log" 'reset ROS callback: True'
monitor_args=()
if [[ -n "${SDU_APEX_MPC_CPUSET_CPUS:-}" ]]; then
  monitor_args+=(--mpc-cpus "$SDU_APEX_MPC_CPUSET_CPUS")
fi
if [[ -n "${SDU_APEX_SIM_RUNTIME_AFFINITY_CPUS:-}" ]]; then
  monitor_args+=(--monitor-cpus "$SDU_APEX_SIM_RUNTIME_AFFINITY_CPUS")
fi
python3 simulation/trials/sample_host_scheduler.py "${monitor_args[@]}" "$run_dir/host_scheduler.jsonl" \
  >"$run_dir/host_scheduler.log" 2>&1 &
host_monitor_job=$!
check_watcher
env SDU_APEX_SIM_TRACK="$sim_track" SDU_APEX_SIM_MODE=batchmode \
  SDU_APEX_SIM_IMAGE_OVERRIDE="$manifest_sim_image" \
  SDU_APEX_SIM_CONTAINER="$simulator" SDU_APEX_SIM_CPUSET_CPUS="${SDU_APEX_SIM_CPUSET_CPUS:-12-15}" \
  simulation/trials/launch_unity_player.sh >"$run_dir/simulator.log" 2>&1 &
simulator_job=$!
set +e
wait "$watcher_job"
trial_status=$?
# A killed watcher can bypass its own cleanup and leave these jobs running.
if (( trial_status >= 128 )); then
  cleanup
  trap - EXIT
fi
wait "$controller_job" "$recorder_job" "$simulator_job" "$reset_job" 2>/dev/null
set -e
echo "Trial $run_id ($track): supervisor exit $trial_status; $run_dir"
exit "$trial_status"
