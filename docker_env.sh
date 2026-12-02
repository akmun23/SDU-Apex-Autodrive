#!/usr/bin/env bash
# Prefer the local rootless Docker daemon unless DOCKER_HOST is set explicitly.
if [[ -z "${DOCKER_HOST:-}" ]]; then
  runtime_dir="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
  if [[ -S "${runtime_dir}/docker.sock" ]]; then
    export DOCKER_HOST="unix://${runtime_dir}/docker.sock"
  elif [[ -S /tmp/apex-rootless/docker.sock ]]; then
    export DOCKER_HOST="unix:///tmp/apex-rootless/docker.sock"
  fi
fi
