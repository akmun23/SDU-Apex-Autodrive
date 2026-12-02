#!/usr/bin/env bash
# Fixed competition startup: independent of ~/.bashrc, Compose, host mounts and
# environment overrides other than SDU_APEX_TRACK and the optional CPU pinning.
set -eo pipefail
source /opt/ros/humble/setup.bash
source /home/autodrive_devkit/install/setup.bash
source /workspace/install/setup.bash
set -u

launch=(python3 -c '
import logging
import launch.logging
from ros2cli.cli import main
launch.logging.launch_config.log_handler_factory = lambda *a, **k: logging.NullHandler()
raise SystemExit(main(argv=["launch", "sdu_apex_autodrive", "competition.launch.py"]))
')
if [[ -n "${SDU_APEX_COMPETITION_RUNTIME_CPUS:-}" ]]; then
  launch=(taskset --cpu-list "${SDU_APEX_COMPETITION_RUNTIME_CPUS}" "${launch[@]}")
fi
exec "${launch[@]}" >/dev/null 2>&1
