#!/usr/bin/env bash
cd /data/chloe/embodied-pilot || exit 1
source activate_pilot.sh || exit 1

/data/chloe/embodied-pilot/env/bin/python -u \
  scripts/05_fetch_controller_replay.py --gpu 0 \
  --output outputs/p0_fetch_run1

pilot_status=$?

if [ "$pilot_status" -eq 0 ]; then
    /data/chloe/embodied-pilot/env/bin/python - <<'PY'
import json
import sys
from pathlib import Path
p = Path("outputs/p0_fetch_run1/report.json")
ok = p.is_file() and json.loads(p.read_text()).get("status") == "screening_pass"
sys.exit(0 if ok else 2)
PY
    pilot_status=$?
fi

echo "$pilot_status" > logs/p0_fetch_run1.exit
echo "Fetch screening exit code: $pilot_status"
exit "$pilot_status"
