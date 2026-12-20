#!/usr/bin/env bash
set -euo pipefail

repo_root="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${repo_root}/docker/host/select_host_docker_daemon.sh"
image="${SDU_APEX_IMAGE:-sdu-apex-autodrive:competition}"
map_rel="${AUTODRIVE_MAP_REL:-maps/competition.yaml}"
trajectory_rel="${AUTODRIVE_TRAJECTORY_REL:-trajectories/competition/raceline.csv}"

for track_asset in "${map_rel}" "${trajectory_rel}"; do
  if [[ "${track_asset}" == /* || "${track_asset}" == *".."* ||
        ! -f "${repo_root}/f1tenth_planning/${track_asset}" ]]; then
    echo "Track asset must be a repository-relative file under f1tenth_planning: ${track_asset}" >&2
    exit 2
  fi
done

cd "${repo_root}"
python3 sdu_apex_autodrive/verify_runtime_topic_policy.py
api_image_args=()
[[ -z "${AUTODRIVE_API_IMAGE:-}" ]] || api_image_args=(--build-arg "AUTODRIVE_API_IMAGE=${AUTODRIVE_API_IMAGE}")
exec docker build \
  --network=host \
  "${api_image_args[@]}" \
  --build-arg "AUTODRIVE_MAP_REL=${map_rel}" \
  --build-arg "AUTODRIVE_TRAJECTORY_REL=${trajectory_rel}" \
  -t "${image}" "${repo_root}"
