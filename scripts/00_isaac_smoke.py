import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=int, required=True)
args = parser.parse_args()

print(f"[TEST] Starting Isaac Sim on GPU {args.gpu}", flush=True)

# PILOT_AWS_PRELOAD
import boto3
import botocore
import botocore.httpchecksum
import s3transfer

print("[AWS] botocore:", botocore.__file__, flush=True)

from isaacsim import SimulationApp

app = SimulationApp({
    "headless": True,
    "active_gpu": args.gpu,
    "physics_gpu": args.gpu,
    "multi_gpu": False,
    "width": 320,
    "height": 240,
})

try:
    print("[TEST] Application created", flush=True)
    for _ in range(20):
        app.update()
    print("[TEST] Completed 20 application updates", flush=True)
finally:
    print("[TEST] Closing application", flush=True)
    app.close()

print("ISAAC_STARTUP_PASS", flush=True)
