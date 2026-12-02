#!/usr/bin/env bash
# Rewrites a recorded bag (db3 or MCAP) as a Foxglove-ready MCAP with a transform tree.
#   local/foxglove_bag.sh bags/<name> [output directory]      default: bags/<name>_foxglove
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "${root}/docker_env.sh"
image="${SDU_APEX_IMAGE:-sdu-apex-competition}"
[[ $# -ge 1 && -d "$1" ]] || { echo "Usage: $0 <bag directory> [output directory]" >&2; exit 2; }
source_dir="$(realpath -- "$1")"
output_dir="$(realpath -m -- "${2:-${source_dir}_foxglove}")"
[[ ! -e "${output_dir}" ]] || { echo "Output exists: ${output_dir}" >&2; exit 1; }
exec docker run --rm --log-driver=none --network=none --entrypoint /bin/bash \
  -v "${source_dir}:/in:ro" -v "$(dirname "${output_dir}"):/out:rw" \
  -v "${root}/local/foxglove_bag.py:/foxglove_bag.py:ro" "${image}" -c '
    source /opt/ros/humble/setup.bash
    source /home/autodrive_devkit/install/setup.bash
    source /workspace/install/setup.bash
    python3 /foxglove_bag.py /in "/out/'"$(basename "${output_dir}")"'"'
