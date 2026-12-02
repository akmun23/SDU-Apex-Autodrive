#!/usr/bin/env bash
# Local-only recorder (not part of the image's autonomous startup). Stop with Ctrl-C:
# the recording is finalized and rewritten in the same container as one MCAP that
# Foxglove opens directly, with every message definition embedded and a /tf tree added
# (see foxglove_bag.py). The finished bag is bags/<name>/.
#   local/record.sh                       -> bags/competition_<timestamp>/
#   SDU_APEX_BAG_NAME=lap_test local/record.sh
#   SDU_APEX_RECORDER_CPUSET_CPUS=12-15 local/record.sh     keep it off the MPC cores
#   SDU_APEX_RECORD_SCORING=1 local/record.sh               also record the simulator's lap and collision counters (local analysis only)
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "${root}/docker_env.sh"
image="${SDU_APEX_IMAGE:-sdu-apex-competition}"
name="${SDU_APEX_BAG_NAME:-competition_$(date +%Y%m%d_%H%M%S)}"
[[ "${name}" =~ ^[[:alnum:]_-]+$ ]] || { echo "Bag name: letters, digits, _ and - only." >&2; exit 2; }
docker image inspect "${image}" >/dev/null 2>&1 || { echo "Build ${image} first: ./build.sh" >&2; exit 1; }
mkdir -p "${root}/bags"
[[ ! -e "${root}/bags/${name}" ]] || { echo "Bag exists: bags/${name}" >&2; exit 1; }

cpuset=()
[[ -z "${SDU_APEX_RECORDER_CPUSET_CPUS:-}" ]] || cpuset=(--cpuset-cpus "${SDU_APEX_RECORDER_CPUSET_CPUS}")
topics=(
  /autodrive/roboracer_1/lidar /autodrive/roboracer_1/imu
  /autodrive/roboracer_1/left_encoder /autodrive/roboracer_1/right_encoder
  /autodrive/roboracer_1/steering /autodrive/roboracer_1/throttle
  /autodrive/roboracer_1/steering_command /autodrive/roboracer_1/throttle_command
  /odom /current_map_pose /odom/unity_plant_state
  /odom/bridge_request_command /odom/bridge_actuator_feedback
  /mpc/drive_command /actuators/drive_command /map)
if [[ "${SDU_APEX_RECORD_SCORING:-0}" == 1 ]]; then
  topics+=(/autodrive/roboracer_1/lap_count /autodrive/roboracer_1/last_lap_time
           /autodrive/roboracer_1/collision_count)
fi

exec docker run --rm --log-driver=none --name sdu_apex_recorder "${cpuset[@]}" \
  --network=host --ipc=host \
  --tmpfs /run/ros:rw,nosuid,nodev,noexec,size=16m -e ROS_HOME=/run/ros \
  -v "${root}/bags:/bags:rw" -v "${root}/local/foxglove_bag.py:/foxglove_bag.py:ro" \
  --entrypoint /bin/bash "${image}" -c '
    source /opt/ros/humble/setup.bash
    source /home/autodrive_devkit/install/setup.bash
    source /workspace/install/setup.bash
    ros2 bag record --storage mcap --storage-preset-profile zstd_fast \
      --max-cache-size 268435456 -o "/bags/'"${name}"'" '"${topics[*]}"' >/dev/null 2>&1 &
    recorder=$!
    trap "kill -INT $recorder" INT TERM
    wait $recorder || wait $recorder
    mkdir -p /bags/.convert
    if python3 /foxglove_bag.py "/bags/'"${name}"'" "/bags/.convert/'"${name}"'"; then
      rm -rf "/bags/'"${name}"'" && mv "/bags/.convert/'"${name}"'" "/bags/'"${name}"'" && rmdir /bags/.convert
    else
      echo "Foxglove conversion failed; the raw bag stays in bags/'"${name}"'" >&2
    fi'
