#!/bin/sh
set -eu
entry=$(readlink -f -- "$0")
root=${entry%/*}
venv="$root/raceline_optimizer/.venv/bin/python"
if [ -n "${RACELINE_PYTHON:-}" ]; then
    case "$RACELINE_PYTHON" in
        /*) python=$RACELINE_PYTHON ;;
        *) printf '%s\n' 'RACELINE_PYTHON must be an absolute executable path.' >&2; exit 2 ;;
    esac
elif [ -e "$venv" ] || [ -L "$venv" ]; then
    python=$venv
else
    python=$(command -v python3) || { printf '%s\n' 'Python 3 is required.' >&2; exit 1; }
fi
if [ ! -f "$python" ] || [ ! -x "$python" ]; then
    printf 'Python is not executable: %s\n' "$python" >&2
    exit 1
fi
cd "$root"
PYTHONPATH="$root" exec "$python" -B -m apex_studio "$@"
