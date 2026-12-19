#!/usr/bin/env bash
# Press a button in the AutoDRIVE Unity GUI: connect or reset.
#
#   simulation/tuning/click_unity_gui_control.sh connect|reset|view|camera|quality|light [virtual|desktop]
#
# virtual: the player runs on the private Xvfb display started by
#          launch_competition_unity_gui.sh with SDU_APEX_GUI_VIRTUAL=1; nothing on the desktop is touched.
# desktop: the player runs on your own X11 desktop. The pointer is moved for about
#          three seconds and put back; keep your hands off the mouse meanwhile.
# The buttons sit in the left menu: open it, click the row, close it again.
# Reset drops the player's socket: after a reset, run connect again.
set -Eeuo pipefail
action="${1:?connect or reset}"
where="${2:-virtual}"
repo_root="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
helper=sdu-apex-x11tools
docker image inspect "$helper" >/dev/null 2>&1 ||
  docker build -q -t "$helper" "$repo_root/simulation/tuning/x11-click-helper" >/dev/null

# Button rows in the 1280x720 player area (see the left menu of the player).
case "$action" in
  connect) row_y=274 ;;
  view) row_y=341 ;;        # Autonomous / manual
  camera) row_y=407 ;;      # Driver's Eye camera
  quality) row_y=474 ;;     # Low / high quality
  light) row_y=540 ;;       # Scene light
  reset) row_y=606 ;;
  *) echo 'action must be connect, view, camera, quality, light or reset' >&2; exit 2 ;;
esac

docker_args=(--rm --network=host)
case "$where" in
  virtual)
    display=':123'
    docker_args+=(-e "DISPLAY=$display" -v /tmp/sdu_xvfb:/tmp/.X11-unix:rw)
    ;;
  desktop)
    [[ -n "${DISPLAY:-}" && -r "${XAUTHORITY:-}" ]] || { echo 'no X11 desktop session' >&2; exit 2; }
    authority="$(realpath "$XAUTHORITY")"
    docker_args+=(-e "DISPLAY=$DISPLAY" -e "XAUTHORITY=$authority" -v "$authority:$authority:ro"
                  -v /tmp/.X11-unix:/tmp/.X11-unix:rw)
    ;;
  *) echo 'where must be virtual or desktop' >&2; exit 2 ;;
esac

# The player scales its interface with the window: coordinates below are for 1280x720.
docker_args+=(-e "PLAYER_W=${SDU_APEX_SIM_WINDOW_WIDTH:-1280}" -e "PLAYER_H=${SDU_APEX_SIM_WINDOW_HEIGHT:-720}")

exec docker run "${docker_args[@]}" "$helper" bash -c '
  set -e
  window=""
  for _ in $(seq 1 60); do
    window="$(xdotool search --name "^AutoDRIVE Simulator$" | head -1 || true)"
    [[ -n "$window" ]] && break
    sleep 1
  done
  [[ -n "$window" ]] || { echo "Unity window not found" >&2; exit 1; }
  eval "$(xdotool getwindowgeometry --shell "$window")"
  win_x=$X; win_y=$Y
  # A decorated desktop window has a 15 px left and 48 px top offset to the 1280x720 player area.
  if (( WIDTH > 1280 )); then ox=$(( (WIDTH - 1280) / 2 + 1 )); oy=48; else ox=0; oy=0; fi
  eval "$(xdotool getmouselocation --shell)"; saved_x=$X; saved_y=$Y
  X0=$((win_x + ox)); Y0=$((win_y + oy))
  click() {  # x y, in player coordinates
    xdotool windowfocus "$window" 2>/dev/null || true
    xdotool mousemove $((X0 + $1 * PLAYER_W / 1280)) $((Y0 + $2 * PLAYER_H / 720)); sleep 0.5
    xdotool mousedown 1; sleep 0.8; xdotool mouseup 1; sleep 0.8
  }
  # The menu is open when its IP address field (a white box) is visible.
  menu_open() {
    import -window "$window" /tmp/shot.png 2>/dev/null
    local pixel; pixel="$(convert /tmp/shot.png -crop 1x1+$((ox + 127 * PLAYER_W / 1280))+$((oy + 124 * PLAYER_H / 720)) -format "%[fx:int(255*r)] %[fx:int(255*g)] %[fx:int(255*b)]" info: 2>/dev/null)"
    set -- $pixel
    [[ "${1:-0}" -gt 235 && "${2:-0}" -gt 235 && "${3:-0}" -gt 235 ]]
  }
  for _ in 1 2 3 4; do menu_open && break; click 50 29; done
  menu_open || { echo "could not open the player menu" >&2; xdotool mousemove "$saved_x" "$saved_y"; exit 1; }
  click 50 '"$row_y"'
  for _ in 1 2 3 4; do menu_open || break; click 50 29; done
  xdotool mousemove "$saved_x" "$saved_y"
'
