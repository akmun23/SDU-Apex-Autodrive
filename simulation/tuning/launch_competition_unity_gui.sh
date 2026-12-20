#!/usr/bin/env bash
# Host-side single-command graphical IROS test of the cleaned competition image.
# Unity's Connect button is pressed by the operator, or automatically with
#   SDU_APEX_GUI_AUTOCONNECT=1   press Connect in the player's menu
#   SDU_APEX_GUI_BATCHMODE=1     add -batchmode (comparison runs; connects by itself)
#   SDU_APEX_GUI_VIRTUAL=1       run the player on a private Xvfb display (software
#                                rendering; the desktop is not touched). Without it the
#                                player runs on your desktop and AUTOCONNECT moves your
#                                pointer for about three seconds.
# AMCL/MPC wait for fresh
# ROS samples in competition.launch.py; never use a fixed startup sleep.
set -Eeuo pipefail

repo_root="$(CDPATH= cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$repo_root/docker/host/select_host_docker_daemon.sh"
image="${SDU_APEX_IMAGE:-sdu-apex-autodrive:competition}"
controller="${SDU_APEX_CONTAINER:-sdu_apex_autodrive_competition}"
sim="${SDU_APEX_SIM_CONTAINER:-sdu_apex_sim_iros_gui}"
simulator_image="$(awk '$1 == "iros" {print $2; exit}' "$repo_root/simulation/unity_images.tsv")"
[[ -n "$simulator_image" ]] || { echo 'No Unity image configured for iros.' >&2; exit 2; }
# Unity's CPU pool, and optional extra `docker run` environment for experiments:
# SDU_APEX_SIM_EXTRA_ENV="__GL_SYNC_TO_VBLANK=0 vblank_mode=0".
sim_cpus="${SDU_APEX_SIM_CPUS:-12-15}"
if [[ ! "$sim_cpus" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]]; then
    echo 'SDU_APEX_SIM_CPUS must be a CPU list such as 12-15.' >&2
    exit 2
fi
sim_extra_env=()
for assignment in ${SDU_APEX_SIM_EXTRA_ENV:-}; do
    [[ "$assignment" =~ ^[A-Za-z_][A-Za-z0-9_]*=[^[:space:]]*$ ]] || {
        echo "Invalid SDU_APEX_SIM_EXTRA_ENV entry: $assignment" >&2
        exit 2
    }
    sim_extra_env+=(-e "$assignment")
done
# Avoid tying the Unity graphics workload to a full-desktop resolution.
sim_width="${SDU_APEX_SIM_WINDOW_WIDTH:-1280}"
sim_height="${SDU_APEX_SIM_WINDOW_HEIGHT:-720}"
if [[ ! "$sim_width" =~ ^[0-9]+$ || ! "$sim_height" =~ ^[0-9]+$ ]] ||
        (( sim_width < 640 || sim_width > 1920 || sim_height < 480 || sim_height > 1080 )); then
    echo 'Unity GUI dimensions must be between 640x480 and 1920x1080.' >&2
    exit 2
fi

if command -v powerprofilesctl >/dev/null &&
        [[ "$(powerprofilesctl get)" != performance ]]; then
    echo 'GUI test requires the host Performance power profile.' >&2
    exit 2
fi
virtual="${SDU_APEX_GUI_VIRTUAL:-0}"
autoconnect="${SDU_APEX_GUI_AUTOCONNECT:-0}"
[[ "${SDU_APEX_GUI_BATCHMODE:-0}" == 1 ]] && autoconnect=0   # batchmode connects by itself
if [[ "$virtual" != 1 && ( -z "${DISPLAY:-}" || -z "${XAUTHORITY:-}" || ! -r "$XAUTHORITY" ) ]]; then
    echo 'An active graphical X11 desktop session and XAUTHORITY are required.' >&2
    exit 2
fi
if ! docker image inspect "$image" >/dev/null 2>&1; then
    echo "Competition image missing: $image" >&2
    exit 2
fi
for name in "$controller" "$sim"; do
    if docker container inspect "$name" >/dev/null 2>&1; then
        echo "Container $name exists; stop the prior test first." >&2
        exit 2
    fi
done
if ss -lnt | grep -Eq ':4567[[:space:]]'; then
    echo 'Bridge port 4567 is already occupied.' >&2
    exit 2
fi

controller_started=false
sim_started=false
cleanup() {
    trap - EXIT INT TERM
    if "$sim_started"; then docker stop --timeout 3 "$sim" >/dev/null 2>&1 || true; fi
    if "$controller_started"; then docker stop --timeout 3 "$controller" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT INT TERM

cd "$repo_root"
SDU_APEX_IMAGE="$image" SDU_APEX_CONTAINER="$controller" ./docker/competition/launch_competition_controller.sh &
controller_pid=$!
controller_started=true
ready=false
for _ in $(seq 1 90); do
    if ! kill -0 "$controller_pid" >/dev/null 2>&1; then
        echo 'Competition controller exited before bridge startup.' >&2
        exit 1
    fi
    if docker ps --format '{{.Names}}' | grep -Fxq "$controller" &&
            ss -lnt | grep -Eq ':4567[[:space:]]'; then
        ready=true
        break
    fi
    sleep 1
done
if ! "$ready"; then
    echo 'Competition bridge failed to start.' >&2
    exit 1
fi

# Docker -d is required: GUI mode must not allocate a terminal. This is the
# official IROS player with -batchmode omitted, not a modified simulator.
batch_flag=""; [[ "${SDU_APEX_GUI_BATCHMODE:-0}" == 1 ]] && batch_flag="-batchmode "
player_cmd="exec './AutoDRIVE Simulator.x86_64' ${batch_flag}-ip 127.0.0.1 -port 4567 -logFile /dev/null -screen-width ${sim_width} -screen-height ${sim_height} -screen-fullscreen 0"
pin="if command -v taskset >/dev/null; then taskset --pid --all-tasks --cpu-list ${sim_cpus} \$\$ >/dev/null || exit 1; fi; "
if [[ "$virtual" == 1 ]]; then
    mkdir -p /tmp/sdu_xvfb && chmod 1777 /tmp/sdu_xvfb
    display_args=(-v /tmp/sdu_xvfb:/tmp/.X11-unix:rw)
    xvfb="rm -f /tmp/.X11-unix/X123 /tmp/.X123-lock; Xvfb :123 -screen 0 $((sim_width + 28))x$((sim_height + 66))x24 -ac >/dev/null 2>&1 & xv=\$!; export DISPLAY=:123; for a in \$(seq 1 50); do [[ -S /tmp/.X11-unix/X123 ]] && break; sleep 0.1; done; "
else
    authority_file="$(realpath "$XAUTHORITY")"
    display_args=(-e "DISPLAY=$DISPLAY" -e "XAUTHORITY=$authority_file"
                  -v "$authority_file:$authority_file:ro" -v /tmp/.X11-unix:/tmp/.X11-unix:rw)
    xvfb=""
fi
docker run -d --rm --log-driver=none --name "$sim" \
    --network=host --ipc=host --privileged --gpus all --ulimit core=0 \
    -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display \
    "${display_args[@]}" \
    "${sim_extra_env[@]}" \
    -w /home/autodrive_simulator --entrypoint /bin/bash \
    "$simulator_image" -lc "${pin}${xvfb}${player_cmd}" >/dev/null
sim_started=true

echo 'Clean competition controller and graphical IROS Unity are running.'
if [[ "$autoconnect" == 1 ]]; then
    where=desktop; [[ "$virtual" == 1 ]] && where=virtual
    [[ "$where" == desktop ]] && echo 'Connecting through the Unity menu: keep your hands off the mouse for a few seconds.'
    connected=false
    for attempt in $(seq 1 8); do
        sleep 10   # the player takes a while to start; retry until the bridge sees responses
        "$repo_root/simulation/tuning/click_unity_gui_control.sh" connect "$where" || true
        sleep 3
        if docker exec "$controller" bash -c 'source /opt/ros/humble/setup.bash; timeout 5 ros2 topic echo --once /odom/bridge_stats std_msgs/msg/String --field data' 2>/dev/null |
                grep -Eq '"responses":[1-9]'; then
            connected=true
            break
        fi
    done
    "$connected" || { echo 'Unity did not connect through its menu.' >&2; exit 1; }
    # A freshly started player has the car at the start line. Reset drops the socket,
    # so inside a running session click reset first and connect again afterwards.
    echo 'Connected. AMCL waits for fresh IMU/odometry; MPC waits for AMCL.'
else
    echo 'Press Connect in Unity. AMCL waits for fresh IMU/odometry; MPC waits for AMCL.'
fi
echo 'Close Unity or press Ctrl+C here to stop this test.'
while docker ps --format '{{.Names}}' | grep -Fxq "$sim"; do
    if ! docker ps --format '{{.Names}}' | grep -Fxq "$controller"; then
        echo 'Competition controller stopped unexpectedly.' >&2
        exit 1
    fi
    sleep 2
done
echo 'Unity exited; stopping the competition controller.'
