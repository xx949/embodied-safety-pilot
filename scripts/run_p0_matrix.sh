#!/usr/bin/env bash
cd /data/chloe/embodied-pilot || exit 1
source activate_pilot.sh || exit 1

/data/chloe/embodied-pilot/env/bin/python -u \
  scripts/04_og_replay_matrix.py --matrix --gpu 0 \
  --output outputs/p0_matrix_run1

pilot_status=$?
echo "$pilot_status" > logs/p0_matrix_run1.exit
echo "Matrix exit code: $pilot_status"
exit "$pilot_status"
