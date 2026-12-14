import argparse
import csv
import json
import traceback
from pathlib import Path

# 保持 AWS 依赖加载来源一致
import boto3
import botocore
import botocore.httpchecksum
import s3transfer

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=int, required=True)
args = parser.parse_args()

from isaacsim import SimulationApp

app = SimulationApp({
    "headless": True,
    "active_gpu": args.gpu,
    "physics_gpu": args.gpu,
    "multi_gpu": False,
    "width": 320,
    "height": 240,
})

out = Path("outputs/physics_camera")
out.mkdir(parents=True, exist_ok=True)
summary = {"checks_passed": False}

try:
    import numpy as np
    import omni.usd
    from PIL import Image
    from pxr import UsdLux
    from omni.isaac.core import World
    from omni.isaac.core.objects import DynamicCuboid, FixedCuboid
    from omni.isaac.core.utils.viewports import set_camera_view
    from omni.isaac.sensor import Camera

    world = World(
        stage_units_in_meters=1.0,
        physics_dt=1.0 / 60,
        rendering_dt=1.0 / 60,
    )

    world.scene.add(FixedCuboid(
        prim_path="/World/Floor",
        name="floor",
        position=np.array([0.0, 0.0, -0.05]),
        size=1.0,
        scale=np.array([3.0, 3.0, 0.1]),
        color=np.array([0.5, 0.5, 0.5]),
    ))

    cube = world.scene.add(DynamicCuboid(
        prim_path="/World/Cube",
        name="cube",
        position=np.array([0.0, 0.0, 0.7]),
        size=0.1,
        mass=0.1,
        color=np.array([0.9, 0.05, 0.05]),
    ))

    stage = omni.usd.get_context().get_stage()
    light = UsdLux.DomeLight.Define(stage, "/World/Light")
    light.CreateIntensityAttr(1000.0)

    world.reset()

    camera = Camera(
        prim_path="/World/Camera",
        name="test_camera",
        resolution=(320, 240),
    )
    set_camera_view(
        eye=np.array([1.2, 1.2, 1.0]),
        target=np.array([0.0, 0.0, 0.25]),
        camera_prim_path="/World/Camera",
    )
    camera.initialize()

    rows = []
    for step in range(181):
        if step > 0:
            world.step(render=True)
        position, _ = cube.get_world_pose()
        rows.append([float(world.current_time), *position.tolist()])

    with (out / "trajectory.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sim_time_s", "x_m", "y_m", "z_m"])
        writer.writerows(rows)

    start_z = rows[0][3]
    final_z = rows[-1][3]
    print(f"[PHYSICS] z: {start_z:.4f} -> {final_z:.4f} m", flush=True)

    assert start_z - final_z > 0.2, "没有观察到足够的下落"
    assert 0.02 < final_z < 0.10, "最终位置不符合落在地面上的预期"

    rgba = np.asarray(camera.get_rgba())
    assert rgba.shape == (240, 320, 4), f"相机数据形状异常：{rgba.shape}"
    assert np.isfinite(rgba).all(), "图像含非有限数值"

    rgb = np.clip(rgba[:, :, :3], 0, 255).astype(np.uint8)
    variation = float(rgb.astype(float).std(axis=(0, 1)).max())
    assert variation > 1.0, "图像接近纯色，需要检查相机"

    Image.fromarray(rgb).save(out / "frame.png")

    summary.update({
        "checks_passed": True,
        "gpu_requested": args.gpu,
        "initial_z_m": start_z,
        "final_z_m": final_z,
        "image_shape": list(rgb.shape),
        "image_spatial_std": variation,
    })
    print("PHYSICS_CAMERA_CHECKS_PASS", flush=True)

except Exception as exc:
    summary["error"] = str(exc)
    traceback.print_exc()
    raise

finally:
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    print("[TEST] Closing application", flush=True)
    app.close()
