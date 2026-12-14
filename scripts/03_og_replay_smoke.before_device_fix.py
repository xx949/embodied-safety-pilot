#!/usr/bin/env python3
"""OmniGibson 1.1.1 single-body replay screening; not full Pilot-0 certification.

Run on the GPU server after sourcing activate_pilot.sh. A CPU-only --self-test
checks the error calculations; it does not launch or validate the simulator.
"""
import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback


def vector_distance(a, b):
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def rotation_distance(a, b):
    """Shortest SO(3) angle, accepting either sign of a unit quaternion."""
    na = math.sqrt(sum(float(x) ** 2 for x in a))
    nb = math.sqrt(sum(float(x) ** 2 for x in b))
    if na == 0 or nb == 0:
        raise ValueError("Zero-length quaternion")
    dot = abs(sum(float(x) * float(y) for x, y in zip(a, b)) / (na * nb))
    return 2 * math.acos(min(1.0, max(0.0, dot)))


def max_errors(reference, replay):
    if not reference or len(reference) != len(replay):
        raise ValueError("Traces must be nonempty and have matching lengths")
    result = dict(position_m=0.0, linear_velocity_m_s=0.0,
                  orientation_rad=0.0, angular_velocity_rad_s=0.0)
    for a, b in zip(reference, replay):
        if len(a) != 13 or len(b) != 13:
            raise ValueError("Expected p[3], quaternion_xyzw[4], v[3], omega[3]")
        if not all(math.isfinite(float(x)) for x in list(a) + list(b)):
            raise ValueError("Non-finite state")
        errors = dict(
            position_m=vector_distance(a[:3], b[:3]),
            linear_velocity_m_s=vector_distance(a[7:10], b[7:10]),
            orientation_rad=rotation_distance(a[3:7], b[3:7]),
            angular_velocity_rad_s=vector_distance(a[10:13], b[10:13]),
        )
        result = {k: max(result[k], errors[k]) for k in result}
    return result


def self_test():
    state = [0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0.]
    opposite_sign = state.copy()
    opposite_sign[3:7] = [0., 0., 0., -1.]
    assert max_errors([state], [opposite_sign])["orientation_rad"] == 0
    quarter_turn = state.copy()
    quarter_turn[3:7] = [0., 0., math.sqrt(0.5), math.sqrt(0.5)]
    assert abs(max_errors([state], [quarter_turn])["orientation_rad"] - math.pi / 2) < 1e-12
    middle = state.copy()
    middle[0] = 0.01
    # An intermediate deviation must be caught even when the final states match.
    result = max_errors([state, state, state], [state, middle, state])
    assert abs(result["position_m"] - 0.01) < 1e-12
    velocity = state.copy()
    velocity[7:10] = [3., 4., 0.]
    assert max_errors([state], [velocity])["linear_velocity_m_s"] == 5
    try:
        max_errors([state], [])
    except ValueError:
        pass
    else:
        raise AssertionError("Unaligned traces were accepted")
    print("METRICS_SELF_TEST_PASS (CPU calculations only)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--checkpoint-steps", type=int, default=2)
    parser.add_argument("--output", default="outputs/p0_replay_smoke")
    parser.add_argument("--cpu-physics", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.repeats < 2 or args.steps < 1 or args.checkpoint_steps < 1:
        parser.error("Need >=2 replays, >=1 rollout step and >=1 checkpoint step")

    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "report.json"
    if report_path.exists():
        raise RuntimeError("Output already has a report. Choose a fresh --output directory.")
    report = dict(
        status="starting", scope="single rigid body; no robot or control policy",
        gpu_requested=args.gpu, gpu_dynamics_requested=not args.cpu_physics,
        repeats=args.repeats, steps=args.steps, checkpoint_steps=args.checkpoint_steps,
        limitations=[
            "No robot, actuator sequence, controller memory or policy restoration tested.",
            "Relational semantic states, particles and fluids are excluded.",
            "Only one moving-body checkpoint is tested; not the ten-clip Pilot-0 protocol.",
            "Engine RNG and contact-solver internal cache coverage are not established.",
            "Simulator global clock is not assumed restored; align by branch-relative ticks.",
            "Height crossing is a diagnostic, not a safety label or a PNR annotation.",
        ],
    )

    def save_report():
        temp = report_path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        temp.replace(report_path)

    save_report()
    og = None
    exit_code = 1
    try:
        # Keep the AWS stack coherent before Kit adds its bundled dependencies.
        import boto3
        import botocore
        import botocore.httpchecksum
        import s3transfer
        import numpy as np
        import torch as th
        from importlib.metadata import version

        os.environ["OMNIGIBSON_GPU_ID"] = str(args.gpu)
        os.environ["OMNIGIBSON_HEADLESS"] = "1"
        if version("omnigibson") != "1.1.1":
            raise RuntimeError("This adapter was audited against OmniGibson 1.1.1")
        import omnigibson as og
        from omnigibson.macros import gm
        from omnigibson.objects import PrimitiveObject
        from omnigibson.scenes import Scene

        gm.ENABLE_OBJECT_STATES = False
        gm.ENABLE_TRANSITION_RULES = False
        gm.USE_GPU_DYNAMICS = not args.cpu_physics
        gm.ENABLE_FLATCACHE = False
        report["versions"] = {k: version(k) for k in ["omnigibson", "isaacsim", "torch", "numpy"]}
        report["botocore_import_path"] = botocore.__file__
        report["assets_path"] = gm.ASSET_PATH
        if not (Path(gm.ASSET_PATH) / "models/background/sky.jpg").is_file():
            raise RuntimeError("Expected downloaded OmniGibson assets were not found")

        random.seed(42)
        np.random.seed(42)
        th.manual_seed(42)
        th.cuda.manual_seed_all(42)
        print("[P0] Launching OmniGibson 1.1.1", flush=True)
        report["status"] = "launching_omnigibson"
        save_report()
        og.launch(physics_dt=1/120, rendering_dt=1/20, sim_step_dt=1/20,
                  viewer_width=320, viewer_height=240,
                  device=f"cuda:{args.gpu}" if not args.cpu_physics else "cpu")
        scene = Scene(use_floor_plane=True, use_skybox=True)
        og.sim.import_scene(scene)
        cube = PrimitiveObject(name="pilot_cube", primitive_type="Cube", size=0.1,
                               rgba=(0.9, 0.05, 0.05, 1.0), abilities={},
                               include_default_states=False)
        scene.add_object(cube)
        # Setup placement occurs before the recorded trajectory and checkpoint.
        cube.set_position_orientation(position=th.tensor([0., 0., 1.]),
                                      orientation=th.tensor([0., 0., 0., 1.]))
        og.sim.play()
        og.sim.step()  # Object initialization, explicitly BEFORE the checkpoint.
        cube.set_linear_velocity(th.tensor([0.15, 0., -0.1]))
        cube.set_angular_velocity(th.tensor([0., 0., 0.3]))
        for _ in range(args.checkpoint_steps):
            og.sim.step()

        def sync():
            th.cuda.synchronize(args.gpu)

        def read_state():
            p, q = cube.get_position_orientation()
            parts = [p, q, cube.get_linear_velocity(), cube.get_angular_velocity()]
            values = [float(v) for part in parts for v in part.detach().cpu().reshape(-1).tolist()]
            if len(values) != 13 or not all(math.isfinite(v) for v in values):
                raise RuntimeError("Simulator returned an invalid rigid-body state")
            return values

        def rng_snapshot():
            return dict(python=random.getstate(), numpy=np.random.get_state(),
                        torch_cpu=th.get_rng_state().clone(),
                        torch_cuda=[s.clone() for s in th.cuda.get_rng_state_all()])

        def restore_rng(state):
            random.setstate(state["python"])
            np.random.set_state(state["numpy"])
            th.set_rng_state(state["torch_cpu"])
            th.cuda.set_rng_state_all(state["torch_cuda"])

        dt = float(og.sim.get_sim_step_dt())
        report["timesteps_s"] = dict(physics=float(og.sim.get_physics_dt()),
                                    rendering=float(og.sim.get_rendering_dt()), sim_step=dt)
        sync()
        start = time.perf_counter()
        state = copy.deepcopy(og.sim.dump_state(serialized=False))
        sync()
        report["dump_and_copy_wall_s"] = time.perf_counter() - start
        checkpoint_rng = copy.deepcopy(rng_snapshot())
        checkpoint_body = read_state()
        th.save(dict(sim_state=state, rng=checkpoint_rng), out / "checkpoint.pt")
        report["checkpoint_body"] = checkpoint_body
        report["status"] = "checkpoint_saved"
        save_report()

        def rollout(name):
            sync()
            begin = time.perf_counter()
            trace = [read_state()]
            for _ in range(args.steps):
                og.sim.step()  # Identical advancement; no actuators in this screening.
                trace.append(read_state())
            sync()
            wall = time.perf_counter() - begin
            with (out / f"{name}.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["relative_tick", "relative_time_s", "x", "y", "z",
                                 "qx", "qy", "qz", "qw", "vx", "vy", "vz", "wx", "wy", "wz"])
                for i, row in enumerate(trace):
                    writer.writerow([i, i * dt] + row)
            return trace, wall

        # Reference continues immediately from the snapshot WITHOUT loading it first.
        reference, reference_wall = rollout("reference")
        report["reference_rollout_wall_s"] = reference_wall
        if reference[0][2] - reference[-1][2] < 0.2 or not (0.02 < reference[-1][2] < 0.10):
            raise RuntimeError("Reference does not show the expected fall and landing; replay test is uninformative")

        def height_event_tick(trace):
            return next((i for i, row in enumerate(trace) if row[2] <= 0.065), None)

        report["reference_height_event_tick"] = height_event_tick(reference)
        report["replays"] = []
        traces = []
        for i in range(args.repeats):
            # No stabilizing or warm-up step is inserted after load_state.
            load_payload = copy.deepcopy(state)
            sync()
            start = time.perf_counter()
            og.sim.load_state(load_payload, serialized=False)
            sync()
            load_wall = time.perf_counter() - start
            restore_rng(checkpoint_rng)
            immediate = max_errors([checkpoint_body], [read_state()])
            trace, wall = rollout(f"replay_{i+1:02d}")
            errors = max_errors(reference, trace)
            item = dict(replay=i+1, load_api_wall_s=load_wall,
                        rollout_wall_s=wall, immediate_restore_errors=immediate,
                        versus_reference=errors, height_event_tick=height_event_tick(trace))
            report["replays"].append(item)
            traces.append(trace)
            print(f"[P0] replay {i+1}/{args.repeats}: {errors}", flush=True)
            save_report()

        keys = list(report["replays"][0]["versus_reference"])
        reference_max = {k: max(r["versus_reference"][k] for r in report["replays"]) for k in keys}
        immediate_max = {k: max(r["immediate_restore_errors"][k] for r in report["replays"]) for k in keys}
        pairwise_max = dict.fromkeys(keys, 0.0)
        for i in range(len(traces)):
            for j in range(i):
                e = max_errors(traces[i], traces[j])
                pairwise_max = {k: max(pairwise_max[k], e[k]) for k in keys}
        limits = dict(position_m=0.001, linear_velocity_m_s=0.01, orientation_rad=0.01)
        errors_pass = all(d[k] < limit for d in [reference_max, immediate_max, pairwise_max]
                          for k, limit in limits.items())
        events_match = all(r["height_event_tick"] == report["reference_height_event_tick"]
                           for r in report["replays"])
        report.update(status="screening_pass" if errors_pass and events_match else "screening_fail",
                      max_versus_reference=reference_max, max_immediate_restore=immediate_max,
                      max_pairwise=pairwise_max, strict_screening_limits=limits,
                      height_event_ticks_match=events_match)
        save_report()
        print("P0_REPLAY_SCREENING_PASS" if report["status"] == "screening_pass"
              else "P0_REPLAY_SCREENING_FAIL", flush=True)
        print(f"[P0] Report: {report_path}", flush=True)
        exit_code = 0 if report["status"] == "screening_pass" else 2
    except Exception as exc:
        report.update(status="execution_error", error=str(exc), traceback=traceback.format_exc())
        save_report()
        traceback.print_exc()
        exit_code = 1
    finally:
        if og is not None and og.app is not None:
            print("[P0] Shutting down; consult report.json for the test verdict", flush=True)
            og.shutdown()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
