#!/usr/bin/env bash
set -euo pipefail

repo_root="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${repo_root}/docker/host/select_host_docker_daemon.sh"
cd "${repo_root}"

image="${SDU_APEX_IMAGE:-sdu-apex-autodrive:dev}"
container="${SDU_APEX_CONTAINER:-sdu_apex_autodrive_dev}"
api_image="${AUTODRIVE_API_IMAGE:-autodriveecosystem/autodrive_roboracer_api@sha256:ce081910948c3f30898322358d682b79cf165aa287a3dc27128dbacae99178c7}"

if docker container inspect "${container}" >/dev/null 2>&1; then
  echo "Container ${container} already exists; stop it before starting another development stack." >&2
  exit 1
fi

echo "Starting the ROS 2 development stack..."
if [[ "${SDU_APEX_MPC_ENABLED:-true}" == "false" ]]; then
  echo "MPC disabled; the bridge, localization and actuator will run without it."
else
  echo "The bridge, PhysX odometry, localization, MPC, and direct actuator are one launch."
fi
echo "The simulator may already be connected or may connect while this starts."

python3 sdu_apex_autodrive/verify_runtime_topic_policy.py

# Resolve a CLI override against the same checkout mounted into the container.
# Validate ROS overlays before checking containment, as in the direct launcher.
resolve_mounted_file() {
  local result="$1" value="$2" missing="$3" outside="$4" node="${5:-}" host_path
  printf -v "$result" '%s' ""
  [[ -n "$value" ]] || return 0
  if [[ ! -f "$value" ]]; then
    printf '%s\n' "$missing" >&2
    return 1
  fi
  host_path="$(realpath -- "$value")"
  if [[ -n "$node" ]]; then
    python3 -c 'from pathlib import Path; import sys; from apex_studio.analysis.write_run_manifest import validate_node_overlay; validate_node_overlay(Path(sys.argv[1]), sys.argv[2])' "$host_path" "$node"
  fi
  case "$host_path" in
    "$repo_root"/*) printf -v "$result" '%s' "/workspace/src/${host_path#"$repo_root"/}" ;;
    *) printf '%s\n' "$outside" >&2; return 1 ;;
  esac
}

resolve_mounted_file mpc_parameter_overlay "${SDU_APEX_MPC_PARAMETER_OVERLAY:-}" \
  "MPC parameter overlay does not exist: ${SDU_APEX_MPC_PARAMETER_OVERLAY:-}" \
  'MPC parameter overlay must be inside the repository bind mount.' mpc_controller_node
resolve_mounted_file actuator_parameter_overlay "${SDU_APEX_ACTUATOR_PARAMETER_OVERLAY:-}" \
  "Actuator parameter overlay does not exist: ${SDU_APEX_ACTUATOR_PARAMETER_OVERLAY:-}" \
  'Actuator parameter overlay must be inside the repository bind mount.'
resolve_mounted_file odom_parameter_overlay "${SDU_APEX_ODOM_PARAMETER_OVERLAY:-}" \
  "SDU_APEX_ODOM_PARAMETER_OVERLAY does not exist: ${SDU_APEX_ODOM_PARAMETER_OVERLAY:-}" \
  'SDU_APEX_ODOM_PARAMETER_OVERLAY must be inside the repository bind mount.'
resolve_mounted_file amcl_parameter_overlay "${SDU_APEX_AMCL_PARAMETER_OVERLAY:-}" \
  'AMCL parameter overlay does not exist' \
  'AMCL parameter overlay must be inside the repository bind mount' gpu_amcl_cpp

ros_domain_args=()
if [[ -n "${ROS_DOMAIN_ID:-}" ]]; then
  ros_domain_args+=(-e "ROS_DOMAIN_ID=${ROS_DOMAIN_ID}")
fi
openmp_wait_args=()
if [[ -n "${GOMP_SPINCOUNT:-}" ]]; then
  [[ "${GOMP_SPINCOUNT}" =~ ^[0-9]+$ ]] || {
    echo 'GOMP_SPINCOUNT must be a nonnegative integer' >&2
    exit 2
  }
  # Explicit timing experiment only; preserve libgomp defaults when unset.
  openmp_wait_args+=(-e "GOMP_SPINCOUNT=${GOMP_SPINCOUNT}")
fi

# Forward explicit OpenMP settings; the trial supervisor supplies CPU defaults.
for omp_var in OMP_NUM_THREADS OMP_PROC_BIND OMP_PLACES OMP_WAIT_POLICY; do
  if [[ -n "${!omp_var:-}" ]]; then
    openmp_wait_args+=(-e "${omp_var}=${!omp_var}")
  fi
done

controller_cpuset_args=()
if [[ -n "${SDU_APEX_CPUSET_CPUS:-}" ]]; then
  if [[ ! "${SDU_APEX_CPUSET_CPUS}" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]]; then
    echo "SDU_APEX_CPUSET_CPUS must be a comma-separated list/range such as 0-7." >&2
    exit 2
  fi
  controller_cpuset_args=(--cpuset-cpus "${SDU_APEX_CPUSET_CPUS}")
fi

resolve_mounted_file map_yaml_override "${SDU_APEX_MAP_YAML:-}" \
  "SDU_APEX_MAP_YAML does not name an existing file: ${SDU_APEX_MAP_YAML:-}" \
  'SDU_APEX_MAP_YAML must be inside the repository bind mount.'
resolve_mounted_file trajectory_file_override "${SDU_APEX_TRAJECTORY_FILE:-}" \
  "SDU_APEX_TRAJECTORY_FILE does not name an existing file: ${SDU_APEX_TRAJECTORY_FILE:-}" \
  'SDU_APEX_TRAJECTORY_FILE must be inside the repository bind mount.'

build_mounted_source=1
if [[ "${AUTODRIVE_REBUILD:-1}" == "1" ]]; then
  docker build --network=host \
    --build-arg "AUTODRIVE_API_IMAGE=${api_image}" -t "${image}" .
  build_mounted_source=0
elif ! docker image inspect "${image}" >/dev/null 2>&1; then
  echo "Image ${image} is not available locally; rebuild or choose an existing SDU_APEX_IMAGE." >&2
  exit 1
fi

# Cache colcon build/install trees by image ID to avoid incompatible reuse.
# Recompiling MPC and localization costs about 38 s of a 100 s trial;
# persistent volumes let parameter-only trials reuse those build products.
build_cache_key="$(docker image inspect --format '{{.Id}}' "${image}")"
build_cache_key="${build_cache_key#sha256:}"
build_cache_key="${build_cache_key:0:12}"

exec docker run --rm --name "${container}" \
  -v "sdu_apex_build_${build_cache_key}:/workspace/build" \
  -v "sdu_apex_install_${build_cache_key}:/workspace/install" \
  "${controller_cpuset_args[@]}" \
  --network=host --ipc=host --privileged --gpus all \
  --log-opt max-size=10m --log-opt max-file=3 \
  "${ros_domain_args[@]}" \
  "${openmp_wait_args[@]}" \
  -e SDU_APEX_AUTOSTART=1 \
  -e SDU_APEX_WITH_RVIZ="${SDU_APEX_WITH_RVIZ:-false}" \
  -e SDU_APEX_MPC_NATIVE_TUNING="${SDU_APEX_MPC_NATIVE_TUNING:-false}" \
  -e SDU_APEX_MPC_LTO="${SDU_APEX_MPC_LTO:-false}" \
  -e SDU_APEX_MPC_HORIZON="${SDU_APEX_MPC_HORIZON:-30}" \
  -e "SDU_APEX_MPC_RUNTIME_AFFINITY_CPUS=${SDU_APEX_MPC_RUNTIME_AFFINITY_CPUS:-}" \
  -e "SDU_APEX_MPC_CPUSET_CPUS=${SDU_APEX_MPC_CPUSET_CPUS:-}" \
  -e "SDU_APEX_MPC_JACOBIAN_THREADS=${SDU_APEX_MPC_JACOBIAN_THREADS:-}" \
  -e SDU_APEX_MPC_PUBLISH_DIAGNOSTICS="${SDU_APEX_MPC_PUBLISH_DIAGNOSTICS:-false}" \
  -e "SDU_APEX_MPC_START_DELAY_SEC=${SDU_APEX_MPC_START_DELAY_SEC:-2.0}" \
  -e "SDU_APEX_CONTROLLER_MAX_SPEED=${SDU_APEX_CONTROLLER_MAX_SPEED:-}" \
  -e "SDU_APEX_BUILD_MOUNTED_SOURCE=${build_mounted_source}" \
  -e "SDU_APEX_MPC_PARAMETER_OVERLAY=${mpc_parameter_overlay}" \
  -e "SDU_APEX_ACTUATOR_PARAMETER_OVERLAY=${actuator_parameter_overlay}" \
  -e "SDU_APEX_ODOM_PARAMETER_OVERLAY=${odom_parameter_overlay}" \
  -e "SDU_APEX_AMCL_PARAMETER_OVERLAY=${amcl_parameter_overlay}" \
  -e "SDU_APEX_MAP_YAML=${map_yaml_override}" \
  -e "SDU_APEX_TRAJECTORY_FILE=${trajectory_file_override}" \
  -e "SDU_APEX_DEV_SIM_RESET_ENABLED=${SDU_APEX_DEV_SIM_RESET_ENABLED:-false}" \
  -e "SDU_APEX_DEV_SENSOR_DELAY_MS=${SDU_APEX_DEV_SENSOR_DELAY_MS:-0}" \
  -e "SDU_APEX_DEV_SENSOR_MIN_AGE_MS=${SDU_APEX_DEV_SENSOR_MIN_AGE_MS:-0}" \
  -e "SDU_APEX_DEV_ACTUATOR_DELAY_MS=${SDU_APEX_DEV_ACTUATOR_DELAY_MS:-0}" \
  -e "SDU_APEX_MPC_ENABLED=${SDU_APEX_MPC_ENABLED:-true}" \
  -v "${repo_root}:/workspace/src:rw" \
  --entrypoint /bin/bash \
  "${image}" /workspace/src/docker/development_entrypoint.sh
