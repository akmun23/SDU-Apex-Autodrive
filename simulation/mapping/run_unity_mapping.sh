#!/usr/bin/env bash
# Supervised, recorded FTG/SLAM mapping of one simulator image's track.
#
#   simulation/mapping/run_unity_mapping.sh {iros|icra}
#
# Starts that track's simulator in batchmode, drives one slow lap with Follow
# the Gap while SLAM builds the grid, and stops the simulator when the lap is
# done. Both tracks write map.pgm and map.yaml into the run directory by
# default, leaving the organisers' maps in place.
set -euo pipefail
repo_root="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${repo_root}/docker/host/select_host_docker_daemon.sh"
if [[ $# -ne 1 ]]; then
  echo "Usage: run_unity_mapping.sh {iros|icra}" >&2
  exit 2
fi
track="$1"
case "$track" in
  iros|icra) ;;
  *) echo "Unknown track: $track (use iros or icra)" >&2; exit 2 ;;
esac
# The simulator, bridge and ROS topics are one shared domain: a mapping run and a
# trial must never overlap.
exec {trial_lock_fd}>"${TMPDIR:-/tmp}/sdu_apex_trial.lock"
if ! flock -n "$trial_lock_fd"; then
  echo "Another trial or mapping run already owns the simulator/ROS domain" >&2
  exit 73
fi
image="${SDU_APEX_MAPPING_IMAGE:-sdu-apex-autodrive:mapping}"
container="${SDU_APEX_MAPPING_CONTAINER:-sdu_apex_autodrive_mapping}"
simulator="${SDU_APEX_SIM_CONTAINER:-sdu_apex_sim_${track}}"
output="${SDU_APEX_MAPPING_OUTPUT:-${repo_root}/live_runs/${track}_mapping_$(date +%Y%m%d_%H%M%S)}"
mkdir -p -- "$output"
output="$(realpath -- "$output")"
for marker in stop_requested report.json .report.json.tmp; do
  if [[ -e "$output/$marker" || -L "$output/$marker" ]]; then
    echo "Mapping output already in use; choose a fresh directory: $output" >&2
    exit 2
  fi
done
cp -- "${repo_root}/f1tenth_control/config/ftg_mapping.yaml" "$output/ftg_parameters.yaml"
cp -- "${repo_root}/sdu_apex_autodrive/config/slam_mapping.yaml" "$output/slam_parameters.yaml"
for name in "$container" "$simulator"; do
  if docker container inspect "$name" >/dev/null 2>&1; then
    echo "Container already exists: $name" >&2
    exit 2
  fi
done
# Check source identity on every launch; Docker caches unchanged build inputs.
SDU_APEX_IMAGE="$image" "${repo_root}/docker/competition/build_runtime_image.sh"
cleanup() {
  docker stop --timeout 0 "$simulator" >/dev/null 2>&1 || true
  docker stop --timeout 3 "$container" >/dev/null 2>&1 || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "Mapping output: $output"
env SDU_APEX_SIM_TRACK="$track" SDU_APEX_SIM_MODE=batchmode SDU_APEX_SIM_CONTAINER="$simulator" \
  "${repo_root}/simulation/trials/launch_unity_player.sh" >"$output/simulator.log" 2>&1 &
docker run --rm --name "$container" \
  --network=host --ipc=host --privileged --gpus all \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display \
  -e "SDU_APEX_MAPPING_MAP_PREFIX=${SDU_APEX_MAPPING_MAP_PREFIX:-/mapping/map}" \
  -v "${repo_root}/f1tenth_planning/maps:/workspace/src/f1tenth_planning/maps:rw" \
  -v "$output:/mapping:rw" \
  --entrypoint /bin/bash "$image" -lc '
    source /opt/ros/humble/setup.bash &&
    source /home/autodrive_devkit/install/setup.bash &&
    source /workspace/install/setup.bash &&
    exec ros2 launch sdu_apex_autodrive mapping.launch.py "map_prefix:=${SDU_APEX_MAPPING_MAP_PREFIX}"
  ' > >(tee "$output/runtime.log") 2>&1 &
runner_pid=$!
while kill -0 "$runner_pid" 2>/dev/null; do
  if [[ -e "$output/stop_requested" ]]; then
    docker stop --timeout 0 "$simulator" >/dev/null 2>&1 || true
    break
  fi
  sleep 0.1
done
set +e
wait "$runner_pid"
runtime_status=$?
set -e
if [[ -f "$output/report.json" ]]; then
  python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); print(json.dumps(r,indent=2)); sys.exit(0 if r["result"]=="completed_laps" else 3)' "$output/report.json"
else
  echo "Mapping runtime ended without a report; see $output/runtime.log" >&2
  exit "$((runtime_status == 0 ? 2 : runtime_status))"
fi
