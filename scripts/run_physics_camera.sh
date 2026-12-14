#!/usr/bin/env bash

source /data/chloe/embodied-pilot/activate_pilot.sh || exit 1

/data/chloe/embodied-pilot/env/bin/python -u \
  scripts/01_physics_camera.py --gpu 0

pilot_exit_code=$?
echo "$pilot_exit_code" > logs/physics_camera_retry1.exit
echo "Python exit code: $pilot_exit_code"
exit "$pilot_exit_code"
