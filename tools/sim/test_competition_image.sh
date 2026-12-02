#!/usr/bin/env bash
# Runs the competition image against the real simulator (batchmode) and records an MCAP bag.
# usage: test_competition_image.sh <competition|practice> <bag name> <seconds>
set -uo pipefail
track="$1"; name="$2"; secs="${3:-125}"
dev="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
comp=/home/akselmo/Documents/GitHub/SDU-Apex-Competition
export SDU_APEX_IMAGE=sdu-apex-competition
sim_track=practice; [[ "$track" == competition ]] && sim_track=iros
cd "$comp"
docker rm -f sdu_apex_competition sdu_apex_recorder sdu_apex_sim_test >/dev/null 2>&1
SDU_APEX_BAG_NAME="$name" SDU_APEX_RECORD_SCORING=1 SDU_APEX_RECORDER_CPUSET_CPUS=12-15 local/record.sh >/tmp/comp_rec.log 2>&1 &
SDU_APEX_TRACK="$track" ./run.sh >/tmp/comp_run.log 2>&1 &
sleep 12
cd "$dev"
env SDU_APEX_SIM_TRACK="$sim_track" SDU_APEX_SIM_MODE=batchmode SDU_APEX_SIM_CONTAINER=sdu_apex_sim_test \
  SDU_APEX_SIM_CPUSET_CPUS=12-15 SDU_APEX_SIM_RUNTIME_AFFINITY_CPUS=12-15 \
  tools/sim/start_simulator.sh >/tmp/comp_sim.log 2>&1 &
sleep "$secs"
docker kill --signal SIGINT sdu_apex_recorder >/dev/null 2>&1; sleep 6
docker stop --timeout 2 sdu_apex_competition sdu_apex_sim_test >/dev/null 2>&1
sleep 2; ls -la "$comp/bags/$name" 2>&1 | tail -3
