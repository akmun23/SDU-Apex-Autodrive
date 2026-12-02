#!/usr/bin/env bash
# Checks the runtime topic policy, builds the competition image, then runs a
# readiness smoke test inside it.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${root}/docker_env.sh"
image="${SDU_APEX_IMAGE:-sdu-apex-competition}"
python3 "${root}/check_rules.py"
docker build --network=host -t "${image}" "${root}"
docker run --rm --network=none -v "${root}/local/smoke_readiness.py:/smoke_readiness.py:ro" \
  --entrypoint /bin/bash "${image}" -c '
    source /opt/ros/humble/setup.bash
    source /home/autodrive_devkit/install/setup.bash
    source /workspace/install/setup.bash
    python3 /smoke_readiness.py'
