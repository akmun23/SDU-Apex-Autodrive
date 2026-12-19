#!/usr/bin/env bash
set -euo pipefail

repo_root="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${repo_root}/docker/host/select_host_docker_daemon.sh"

track="${SDU_APEX_SIM_TRACK:-icra}"
mode="${SDU_APEX_SIM_MODE:-batchmode}"
case "${track}" in
  practice)
    image="autodriveecosystem/autodrive_roboracer_sim@sha256:b4bbda41fdb1da7a2eadba4350ed3a0cb5020e7eb783454e78399ef5852dbd76"
    container="${SDU_APEX_SIM_CONTAINER:-sdu_apex_sim_practice}"
    ;;
  icra)
    image="autodriveecosystem/autodrive_roboracer_sim:2026-icra-compete"
    container="${SDU_APEX_SIM_CONTAINER:-sdu_apex_sim_icra}"
    ;;
  iros)
    image="autodriveecosystem/autodrive_roboracer_sim@sha256:749fbef07942109d18497cbcf6ffe9452e06ae487f2bfc915e92440bc4b4663d"
    container="${SDU_APEX_SIM_CONTAINER:-sdu_apex_sim_iros}"
    ;;
  *)
    echo "SDU_APEX_SIM_TRACK must be practice, icra, or iros." >&2
    exit 2
    ;;
esac

if [[ -n "${SDU_APEX_SIM_IMAGE_OVERRIDE:-}" ]]; then
  image="${SDU_APEX_SIM_IMAGE_OVERRIDE}"
fi

container_player_binary="./AutoDRIVE Simulator.x86_64"
simulator_log_file="${SDU_APEX_SIM_LOG_FILE:--}"
# Some container relays discard Docker --cpuset-cpus.
# Apply Linux process affinity before starting Xvfb and Unity so all their
# workers stay off the controller cores even without Docker cpuset support.
simulator_affinity=""
if [[ -n "${SDU_APEX_SIM_RUNTIME_AFFINITY_CPUS:-}" ]]; then
  if [[ ! "${SDU_APEX_SIM_RUNTIME_AFFINITY_CPUS}" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]]; then
    echo 'Invalid SDU_APEX_SIM_RUNTIME_AFFINITY_CPUS' >&2
    exit 2
  fi
  simulator_affinity="taskset --pid --cpu-list ${SDU_APEX_SIM_RUNTIME_AFFINITY_CPUS} \$\$ >/dev/null || exit; "
  echo "Running Unity/PhysX on CPUs ${SDU_APEX_SIM_RUNTIME_AFFINITY_CPUS}"
fi
case "${mode}" in
  gui)
    simulator_command="${simulator_affinity}exec \"${container_player_binary}\" -ip 127.0.0.1 -port 4567 -logFile \"${simulator_log_file}\""
    tty_args=(-it)
    ;;
  batchmode)
    simulator_command="${simulator_affinity}Xvfb :123 -screen 0 1920x1080x24 -ac >/dev/null 2>&1 & xvfb_pid=\$!; export DISPLAY=:123; for attempt in \$(seq 1 50); do [[ -S /tmp/.X11-unix/X123 ]] && break; sleep 0.1; done; kill -0 \"\$xvfb_pid\"; exec \"${container_player_binary}\" -batchmode -ip 127.0.0.1 -port 4567 -logFile \"${simulator_log_file}\""
    tty_args=()
    ;;
  *)
    echo "SDU_APEX_SIM_MODE must be gui or batchmode." >&2
    exit 2
    ;;
esac

if [[ "${mode}" == "gui" && -z "${DISPLAY:-}" ]]; then
  echo "DISPLAY is unset; start this from the graphical desktop session." >&2
  exit 1
fi

xauthority_args=()
if [[ "${mode}" == "gui" ]]; then
  if [[ -z "${XAUTHORITY:-}" || ! -f "${XAUTHORITY}" ]]; then
    echo "XAUTHORITY does not name a readable desktop authorization file." >&2
    exit 1
  fi
  xauthority_path="$(realpath -- "${XAUTHORITY}")"
  xauthority_args=(-e "XAUTHORITY=${xauthority_path}" \
    -v "${xauthority_path}:${xauthority_path}:ro")
fi

player_args=()
if [[ -n "${SDU_APEX_SIM_PLAYER_DIR:-}" ]]; then
  requested_player_directory="${SDU_APEX_SIM_PLAYER_DIR}"
  if [[ "${requested_player_directory}" != /* ]]; then
    requested_player_directory="${repo_root}/${requested_player_directory}"
  fi
  player_directory="$(realpath -- "${requested_player_directory}")"
  case "${player_directory}" in
    "${repo_root}"/*) ;;
    *) echo "SDU_APEX_SIM_PLAYER_DIR must be inside ${repo_root}." >&2; exit 2 ;;
  esac
  if [[ ! -x "${player_directory}/AutoDRIVE Simulator.x86_64" ||
        ! -d "${player_directory}/AutoDRIVE Simulator_Data" ]]; then
    echo "SDU_APEX_SIM_PLAYER_DIR must contain the Linux player and its _Data directory." >&2
    exit 2
  fi
  player_args=(-v "${player_directory}:/home/autodrive_simulator:ro")
  echo "Using workspace development player: ${player_directory}"
fi

trace_args=()
if [[ -n "${SDU_APEX_SIM_TRACE_DIR:-}" ]]; then
  if [[ "${track}" != "practice" ]]; then
    echo "Development fixed-step tracing is restricted to the practice simulator." >&2
    exit 2
  fi
  requested_trace_directory="${SDU_APEX_SIM_TRACE_DIR}"
  if [[ "${requested_trace_directory}" != /* ]]; then
    requested_trace_directory="${repo_root}/${requested_trace_directory}"
  fi
  mkdir -p -- "${requested_trace_directory}"
  trace_directory="$(realpath -- "${requested_trace_directory}")"
  case "${trace_directory}" in
    "${repo_root}"/*) ;;
    *) echo "SDU_APEX_SIM_TRACE_DIR must be inside ${repo_root}." >&2; exit 2 ;;
  esac
  trace_max_steps="${SDU_APEX_SIM_TRACE_MAX_STEPS:-60000}"
  if [[ ! "${trace_max_steps}" =~ ^[1-9][0-9]*$ ]]; then
    echo "SDU_APEX_SIM_TRACE_MAX_STEPS must be a positive integer." >&2
    exit 2
  fi
  trace_args=(-e "SDU_APEX_PHYSICS_TRACE_PATH=/sdu_apex_trace/unity_fixedstep.csv"
    -e "SDU_APEX_PHYSICS_TRACE_MAX_STEPS=${trace_max_steps}"
    -v "${trace_directory}:/sdu_apex_trace:rw")
  echo "Development fixed-step trace: ${trace_directory}/unity_fixedstep.csv (max ${trace_max_steps} steps)"
fi

simulator_cpuset_args=()
if [[ -n "${SDU_APEX_SIM_CPUSET_CPUS:-}" ]]; then
  if [[ ! "${SDU_APEX_SIM_CPUSET_CPUS}" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]]; then
    echo "SDU_APEX_SIM_CPUSET_CPUS must be a comma-separated list/range such as 12-15." >&2
    exit 2
  fi
  simulator_cpuset_args=(--cpuset-cpus "${SDU_APEX_SIM_CPUSET_CPUS}")
fi

if ! docker image inspect "${image}" >/dev/null 2>&1; then
  docker pull "${image}"
fi
if docker container inspect "${container}" >/dev/null 2>&1; then
  echo "Container ${container} already exists; stop it before starting this simulator." >&2
  exit 1
fi

echo "Starting ${track} simulator image in ${mode} mode: ${image}"
echo "Unity log destination: ${simulator_log_file}"
exec docker run --rm --name "${container}" "${tty_args[@]}" \
  "${simulator_cpuset_args[@]}" \
  --log-opt max-size=10m --log-opt max-file=3 \
  --ulimit core=0 \
  --network=host --ipc=host --privileged --gpus all \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display \
  ${DISPLAY:+-e DISPLAY} \
  "${xauthority_args[@]}" \
  "${player_args[@]}" \
  "${trace_args[@]}" \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  --entrypoint /bin/bash \
  "${image}" -lc "${simulator_command}"
