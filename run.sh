#!/usr/bin/env bash
# Starts the competition container. SDU_APEX_TRACK=competition|practice picks the track.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${root}/docker_env.sh"
image="${SDU_APEX_IMAGE:-sdu-apex-competition}"
container="${SDU_APEX_CONTAINER:-sdu_apex_competition}"
docker image inspect "${image}" >/dev/null 2>&1 || { echo "Build ${image} first: ./build.sh" >&2; exit 1; }

# On the 6 P-core / 4 E-core host the MPC and its OpenMP workers get their own
# cores, the other ROS processes cores 9 and 11, the simulator and recorder 12-15.
# Docker cpusets alone are discarded by the rootless runtime, so the entrypoint
# and the launch pin with taskset. Other hosts run unpinned.
pin_args=()
if [[ "${SDU_APEX_COMPETITION_CPU_ISOLATION:-auto}" == auto ]]; then
  topology_ok=true
  for cpu in 0 2 4 6 8 10 12 13 14 15; do
    siblings="/sys/devices/system/cpu/cpu${cpu}/topology/thread_siblings_list"
    [[ -r "$siblings" ]] || { topology_ok=false; break; }
    if (( cpu < 12 )); then expected="${cpu}-$((cpu + 1))"
    elif (( cpu < 14 )); then expected=12-13; else expected=14-15; fi
    [[ "$(<"$siblings")" == "$expected" ]] || { topology_ok=false; break; }
  done
  if [[ "$topology_ok" == true ]]; then
    pin_args=(-e SDU_APEX_COMPETITION_RUNTIME_CPUS=9,11 -e SDU_APEX_MPC_CPUSET_CPUS=0,2,4,6,8,10
      -e "OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}" -e OMP_PROC_BIND=spread
      -e 'OMP_PLACES={0},{2},{4},{6},{8},{10}'
      -e "OMP_WAIT_POLICY=${OMP_WAIT_POLICY:-active}" -e "GOMP_SPINCOUNT=${GOMP_SPINCOUNT:-1000000}")
  fi
fi

exec docker run --rm --log-driver=none --name "${container}" \
  --network=host --ipc=host --privileged --gpus all \
  --tmpfs /run/ros:rw,nosuid,nodev,noexec,size=32m \
  -e ROS_HOME=/run/ros -e "SDU_APEX_TRACK=${SDU_APEX_TRACK:-competition}" \
  "${pin_args[@]}" "${image}"
