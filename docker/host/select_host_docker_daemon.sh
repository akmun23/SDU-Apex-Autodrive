#!/usr/bin/env bash

# Prefer the local rootless daemon, but respect an explicit
# Docker host or context explicitly selected by the caller.
if [[ -z "${DOCKER_HOST:-}" && -z "${DOCKER_CONTEXT:-}" ]]; then
  docker_runtime_dir="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
  if [[ -S "${docker_runtime_dir}/docker.sock" ]]; then
    export DOCKER_HOST="unix://${docker_runtime_dir}/docker.sock"
  elif [[ -S /tmp/apex-rootless/docker.sock ]]; then
    export DOCKER_HOST="unix:///tmp/apex-rootless/docker.sock"
  fi
fi
