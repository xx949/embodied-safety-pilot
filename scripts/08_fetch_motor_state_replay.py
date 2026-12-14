#!/usr/bin/env python3
"""Pilot-0 Fetch actuator-state restoration experiment, OmniGibson 1.1.1.

CPU self-tests cover comparison logic only. The GPU experiment must run on the
target server. Uses a fixed robot base, a physical gripper without objects, and
an IK controller with explicit moving-average memory. This is not a PNR task.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback


def norm_difference(a, b):
    if len(a) != len(b):
        raise ValueError("Mismatched vector dimensions")
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def angle_difference(a, b):
    na = math.sqrt(sum(float(x) ** 2 for x in a))
    nb = math.sqrt(sum(float(x) ** 2 for x in b))
    if na == 0 or nb == 0:
        raise ValueError("Zero quaternion")
    c = abs(sum(float(x)*float(y) for x, y in zip(a, b)) / (na*nb))
    return 2 * math.acos(min(1., max(0., c)))


def tree_difference(a, b):
    """Compare nested goals/filter memory after converting tensors to lists."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            raise ValueError("Controller-state keys do not match")
        return max((tree_difference(a[k], b[k]) for k in a), default=0.)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        if len(a) != len(b):
            raise ValueError("Controller-state shapes do not match")
        return max((tree_difference(x, y) for x, y in zip(a, b)), default=0.)
    if a is None or b is None or isinstance(a, bool) or isinstance(b, bool):
        if type(a) != type(b) or a != b:
            raise ValueError("Controller-state flags do not match")
        return 0.
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError("Non-finite controller state")
        return abs(float(a)-float(b))
    if a != b:
        raise ValueError("Controller-state values do not match")
    return 0.


def eef_errors(a, b):
    if not a or len(a) != len(b):
        raise ValueError("Robot traces must be nonempty and aligned")
    errors = dict(position_m=0., orientation_rad=0., linear_velocity_m_s=0.,
                  angular_velocity_rad_s=0., arm_joint_position_rad=0.)
    for x, y in zip(a, b):
        ex, ey = x["eef"], y["eef"]
        if len(ex) != 13 or len(ey) != 13 or len(x["arm_joint_pos"]) != len(y["arm_joint_pos"]):
            raise ValueError("Mismatched end-effector or arm-joint dimensions")
        values = dict(position_m=norm_difference(ex[:3], ey[:3]),
                      orientation_rad=angle_difference(ex[3:7], ey[3:7]),
                      linear_velocity_m_s=norm_difference(ex[7:10], ey[7:10]),
                      angular_velocity_rad_s=norm_difference(ex[10:13], ey[10:13]),
                      arm_joint_position_rad=max((abs(v-w) for v, w in
                                                  zip(x["arm_joint_pos"], y["arm_joint_pos"])), default=0.))
        errors = {k: max(errors[k], values[k]) for k in errors}
    return errors


def control_error(a, b):
    if not a or len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
        raise ValueError("Controller output traces are empty or unaligned")
    values = [abs(x-y) for row_a, row_b in zip(a, b) for x, y in zip(row_a, row_b)]
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("Non-finite or empty controller outputs")
    return max(values)


def self_test():
    memory = {"goal": {"target": [1., 2.]}, "filter": {"samples": [[1.], [2.]], "index": 1, "filled": True}}
    assert tree_difference(memory, copy.deepcopy(memory)) == 0
    changed = copy.deepcopy(memory)
    changed["filter"]["samples"][0][0] = 1.25
    assert tree_difference(memory, changed) == 0.25
    broken = copy.deepcopy(memory)
    broken["filter"]["filled"] = False
    try:
        tree_difference(memory, broken)
    except ValueError:
        pass
    else:
        raise AssertionError("Lost filter flag was accepted")
    assert angle_difference([0, 0, 0, 1], [0, 0, 0, -1]) == 0
    p = dict(eef=[0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0.], arm_joint_pos=[0.])
    middle = copy.deepcopy(p)
    middle["eef"][0] = 0.02
    assert eef_errors([p, p, p], [p, middle, p])["position_m"] == 0.02
    assert abs(control_error([[0., 1.], [2., 3.]], [[0.1, 1.], [2., 3.]])-0.1) < 1e-12
    try:
        control_error([[1.]], [])
    except ValueError:
        pass
    else:
        raise AssertionError("Unaligned control outputs were accepted")
    try:
        control_error([[0., 0.]], [[0., float("nan")]])
    except ValueError:
        pass
    else:
        raise AssertionError("Non-finite control outputs were accepted")
    class Buffer(list):
        def clone(self): return Buffer(self)
    class View:
        def __init__(self): self.calls=[]
        def set_joint_position_targets(self,x): self.calls.append(("position",x))
        def set_joint_velocity_targets(self,x): self.calls.append(("velocity",x))
        def set_joint_efforts(self,x): self.calls.append(("effort",x))
    view=View()
    snapshot={k:Buffer([1.,2.]) for k in ["position_targets","velocity_targets","actuation_forces"]}
    restore_actuator_state(view,snapshot)
    assert [k for k,v in view.calls]==["position","velocity","effort"]
    for _,v in view.calls: v[0]=99.
    assert all(v==[1.,2.] for v in snapshot.values())
    print("FETCH_MOTOR_RESTORE_SELF_TEST_PASS (CPU comparison and setter logic only)")


def read_actuator_state(view):
    """Read actual engine targets/actuation, not measured reaction effort.

    Private PhysX access is deliberately limited to the audited OG 1.1.1 adapter.
    No stepping, controller evaluation, or RNG use occurs here.
    """
    physics_view = view._physics_view
    return dict(position_targets=physics_view.get_dof_position_targets().clone(),
                velocity_targets=physics_view.get_dof_velocity_targets().clone(),
                actuation_forces=physics_view.get_dof_actuation_forces().clone())


def restore_actuator_state(view, state):
    """Restore held engine commands directly; do not advance controller memory."""
    view.set_joint_position_targets(state["position_targets"].clone())
    view.set_joint_velocity_targets(state["velocity_targets"].clone())
    view.set_joint_efforts(state["actuation_forces"].clone())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output", default="outputs/p0_fetch_motorfix_run1")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--amplitude", type=float, default=0.02)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.repeats < 2 or args.steps < 5 or not (0 < args.amplitude <= 0.05):
        parser.error("Need >=2 repeats, >=5 steps and 0<amplitude<=0.05")
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "report.json"
    if report_path.exists():
        raise RuntimeError("Output already exists; choose a fresh --output")
    report = dict(status="starting", gpu_requested=args.gpu, state_tensor_device="cpu",
                  gpu_dynamics_requested=True, repeats=args.repeats, steps=args.steps,
                  normalized_y_command=args.amplitude, robot="Fetch", fixed_base=True,
                  action_semantics="normalized end-effector pose increments plus other robot controller inputs",
                  scope="one free-space robot checkpoint; no object manipulation or recovery success test",
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  limitations=["No grasp/contact task, PNR label or recovery-library evaluation",
                               "Stored simulator time is not assumed restored; relative ticks used",
                               "Only goals/filter state exposed by controller dump_state are audited",
                               "No PID integral is tested; memory here is the IK smoothing filter",
                               "No policy network, task wrapper or cross-process restore is tested"])
    def save_report():
        tmp = report_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=2))
        tmp.replace(report_path)
    save_report()
    og = None
    try:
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
            raise RuntimeError("Adapter audited for OmniGibson 1.1.1")
        import omnigibson as og
        from omnigibson.macros import gm
        from omnigibson.robots import Fetch
        from omnigibson.scenes import Scene
        from omnigibson.utils.usd_utils import ControllableObjectViewAPI
        gm.ENABLE_OBJECT_STATES = False
        gm.ENABLE_TRANSITION_RULES = False
        gm.USE_GPU_DYNAMICS = True
        gm.ENABLE_FLATCACHE = False
        asset_root = Path(gm.ASSET_PATH)
        required = ["models/fetch/fetch/fetch.usd", "models/fetch/fetch_descriptor.yaml", "models/fetch/fetch.urdf"]
        missing = [str(asset_root / p) for p in required if not (asset_root / p).is_file()]
        if missing:
            raise RuntimeError(f"Fetch asset files missing: {missing}")
        report["versions"] = {k: version(k) for k in ["omnigibson", "isaacsim", "torch", "numpy"]}
        report["status"] = "launching_omnigibson"
        save_report()
        random.seed(42); np.random.seed(42); th.manual_seed(42); th.cuda.manual_seed_all(42)
        og.launch(physics_dt=1/120, rendering_dt=1/20, sim_step_dt=1/20,
                  viewer_width=320, viewer_height=240, device="cpu")
        scene = Scene(use_floor_plane=True, use_skybox=True)
        og.sim.import_scene(scene)
        robot = Fetch(name="pilot_fetch", fixed_base=True, control_freq=20,
                      action_type="continuous", action_normalize=True, obs_modalities=[],
                      grasping_mode="physical", abilities={},
                      controller_config={"arm_0": {"name": "InverseKinematicsController",
                                                   "mode": "pose_delta_ori", "smoothing_filter_size": 4}})
        scene.add_object(robot)
        robot.set_position_orientation(position=th.tensor([0., 0., 0.15]),
                                       orientation=th.tensor([0., 0., 0., 1.]))
        og.sim.play()
        og.sim.step()
        arm = robot.default_arm
        arm_name = f"arm_{arm}"
        controller = robot.controllers[arm_name]
        indices = robot.controller_action_idx[arm_name]
        if len(indices) != 6:
            raise RuntimeError(f"Expected a six-dimensional IK command, got {len(indices)}")
        arm_joint_idx = robot.arm_control_idx[arm]
        if len(arm_joint_idx) != 7:
            raise RuntimeError("Arm angle diagnostic expects Fetch's seven rotational arm joints")
        report["controller_classes"] = {k: type(v).__name__ for k, v in robot.controllers.items()}
        report["action_dim"] = int(robot.action_dim)
        report["arm_action_indices"] = indices.tolist()
        report["arm_joint_indices"] = arm_joint_idx.tolist()
        report["controller_output_dof_indices"] = controller.dof_idx.tolist()
        # IK position goals may be converted to effort by impedance control.
        # Preserve the original numeric screening gate; do not reinterpret it as
        # a position/angle error or relax it after observing a failure.
        report["controller_output_metadata"] = dict(
            motor_type=controller.motor_type,
            control_type=int(controller.control_type),
            use_impedances=bool(controller._use_impedances),
            units="N for prismatic DOFs; N*m for revolute DOFs" if controller._use_impedances
                  else "m for prismatic DOFs; rad for revolute DOFs",
            numeric_gate_note="Provisional extra engineering gate, not a proposal physical-state threshold")
        report["timesteps_s"] = dict(physics=og.sim.get_physics_dt(),
                                    rendering=og.sim.get_rendering_dt(), sim_step=og.sim.get_sim_step_dt())
        report["formal_rollout_sim_steps"] = args.steps + 1
        report["formal_rollout_sim_time_s"] = (args.steps + 1) * og.sim.get_sim_step_dt()

        def native(x):
            if isinstance(x, dict):
                return {str(k): native(v) for k, v in x.items()}
            if isinstance(x, (tuple, list)):
                return [native(v) for v in x]
            if hasattr(x, "detach"):
                return x.detach().cpu().tolist()
            if hasattr(x, "tolist"):
                return x.tolist()
            return x

        def controllers_state():
            return native({k: copy.deepcopy(v.dump_state(serialized=False)) for k, v in robot.controllers.items()})

        def sync():
            th.cuda.synchronize(args.gpu)

        def state():
            link = robot.eef_links[arm]
            p, q = link.get_position_orientation()
            pieces = [p, q, link.get_linear_velocity(), link.get_angular_velocity()]
            eef = [float(v) for part in pieces for v in part.detach().cpu().reshape(-1).tolist()]
            joints = native(robot.get_joint_positions())
            velocities = native(robot.get_joint_velocities())
            if not all(math.isfinite(v) for v in eef + joints + velocities):
                raise RuntimeError("Non-finite robot state")
            return dict(eef=eef, joint_pos=joints, joint_vel=velocities,
                        arm_joint_pos=native(robot.get_joint_positions()[arm_joint_idx]))

        zero = th.zeros(robot.action_dim)
        positive = zero.clone(); positive[int(indices[1])] = args.amplitude
        negative = zero.clone(); negative[int(indices[1])] = -args.amplitude
        nominal_actions = [positive.clone() for _ in range(args.steps)]
        alternate_actions = [negative.clone() for _ in range(args.steps)]
        # Setup runs before the checkpoint. Low-level drive outputs are logged later.
        for _ in range(30):
            robot.apply_action(zero.clone()); og.sim.step()
        for _ in range(12):
            robot.apply_action(positive.clone()); og.sim.step()

        filter_snapshot = native(controller.control_filter.dump_state(serialized=False))
        samples = filter_snapshot["past_samples"]
        if not filter_snapshot["fully_filled"] or max(abs(v) for row in samples for v in row) < 1e-6:
            raise RuntimeError("Controller smoothing history has not been populated")
        report["ik_filter_checkpoint"] = filter_snapshot
        report["controller_checkpoint"] = controllers_state()
        checkpoint_body = state()
        report["checkpoint_robot"] = checkpoint_body
        actuator_view = robot._articulation_view
        actuator_snapshot = read_actuator_state(actuator_view)
        for key, value in actuator_snapshot.items():
            if tuple(value.shape) != (1, robot.n_dof):
                raise RuntimeError(f"Expected one robot with {robot.n_dof} DOFs; {key}: {tuple(value.shape)}")
        report["actuator_checkpoint"] = native(actuator_snapshot)
        report["checkpoint_measured_joint_efforts"] = native(robot.get_joint_efforts())
        report["extended_snapshot_scope"] = (
            "Scene/controller/RNG plus actual engine DOF position targets, velocity targets and actuation forces; "
            "no extra sim/controller steps. Native restore is tested separately as a probe.")
        report["checkpoint_measured_minus_applied_effort_max_abs"] = max(
            abs(x-y) for x,y in zip(report["checkpoint_measured_joint_efforts"],
                                  report["actuator_checkpoint"]["actuation_forces"][0]))
        sync(); begin = time.perf_counter()
        sim_snapshot = copy.deepcopy(og.sim.dump_state(serialized=False))
        sync(); report["dump_and_copy_wall_s"] = time.perf_counter()-begin
        rng = dict(python=random.getstate(), numpy=np.random.get_state(), torch=th.get_rng_state().clone(),
                   cuda=[s.clone() for s in th.cuda.get_rng_state_all()])
        th.save(dict(sim_state=sim_snapshot, rng=rng, actuator_state=actuator_snapshot), out / "checkpoint.pt")
        (out / "nominal_actions.json").write_text(json.dumps(native(nominal_actions)))
        (out / "alternate_actions.json").write_text(json.dumps(native(alternate_actions)))
        report["status"] = "checkpoint_saved"; save_report()

        # Observe actual controller.step outputs at every physics callback, including
        # the very first physics step after a restore. No manual controller.step call.
        control_samples = []
        diagnostic_samples = []
        diagnostics = {}
        filter_observation = {}
        original_estimate = controller.control_filter.estimate
        def observed_estimate(value):
            # Call once; preserve the original value and returned tensor.
            if len(control_samples) < 12:
                filter_observation["raw_joint_target"] = native(value.clone())
            result = original_estimate(value)
            if len(control_samples) < 12:
                filter_observation["filtered_joint_target"] = native(result.clone())
            return result
        controller.control_filter.estimate = observed_estimate
        original_step = controller.step
        def observed_step(control_dict):
            capture = len(control_samples) < 12
            before = native(copy.deepcopy(controller.dump_state(serialized=False))) if capture else None
            filter_observation.clear()
            value = original_step(control_dict=control_dict)
            if capture:
                # Read the same CachedFunctions AFTER the normal controller call.
                # No extra controller invocation, cache clear, restore or sim step.
                keys = ["joint_position", "joint_velocity", "mass_matrix",
                        f"{controller.task_name}_pos_relative",
                        f"{controller.task_name}_quat_relative",
                        f"{controller.task_name}_jacobian_relative"]
                if controller._use_gravity_compensation:
                    keys.append("gravity_force")
                if controller._use_cc_compensation:
                    keys.append("cc_force")
                diagnostic_samples.append(dict(
                    inputs={k: native(control_dict[k].clone()) for k in keys},
                    memory_before=before,
                    memory_after=native(copy.deepcopy(controller.dump_state(serialized=False))),
                    filter=copy.deepcopy(filter_observation), output=native(value.clone())))
            control_samples.append(native(value.clone()))
            return value
        controller.step = observed_step
        report["diagnostic_scope"] = dict(
            physics_ticks_recorded_per_branch=12,
            changes="Additional reads/copies only; original control calls, actions and screening gates retained",
            timing_note="Instrumentation changes wall time and may affect cache read order; not a latency benchmark",
            kp=native(controller.kp), kd=native(controller.kd),
            use_cc_compensation=bool(controller._use_cc_compensation),
            use_gravity_compensation=bool(controller._use_gravity_compensation))

        def restore(restore_motor=True):
            payload = copy.deepcopy(sim_snapshot)
            sync(); t = time.perf_counter()
            og.sim.load_state(payload, serialized=False)
            # Compare what native scene restore does to the held motor commands.
            native_motor = native(read_actuator_state(actuator_view))
            if restore_motor:
                restore_actuator_state(actuator_view, actuator_snapshot)
            # Clear only read/write API caches, identically in probe and patched
            # branches. This does not step physics or recompute a controller goal.
            ControllableObjectViewAPI.clear()
            restored_motor = native(read_actuator_state(actuator_view))
            sync(); load_wall = time.perf_counter()-t
            random.setstate(rng["python"]); np.random.set_state(rng["numpy"])
            th.set_rng_state(rng["torch"]); th.cuda.set_rng_state_all(rng["cuda"])
            immediate = eef_errors([checkpoint_body], [state()])
            memory_error = tree_difference(report["controller_checkpoint"], controllers_state())
            return dict(load_api_wall_s=load_wall, immediate_errors=immediate,
                        controller_state_max_abs_error=memory_error,
                        extended_motor_restore=restore_motor,
                        native_motor_state_errors={k: tree_difference(report["actuator_checkpoint"][k], native_motor[k])
                                                   for k in native_motor},
                        final_motor_state_errors={k: tree_difference(report["actuator_checkpoint"][k], restored_motor[k])
                                                  for k in restored_motor})

        def rollout(name, actions):
            control_samples.clear()
            diagnostic_samples.clear()
            sync(); t = time.perf_counter()
            trajectory = [state()]
            # Intentional first replay step using the saved goal. This same step is
            # included in the reference and every replay; it is not hidden warm-up.
            og.sim.step(); trajectory.append(state())
            for action in actions:
                robot.apply_action(action.clone()); og.sim.step(); trajectory.append(state())
            sync(); wall = time.perf_counter()-t
            outputs = copy.deepcopy(control_samples)
            if not outputs:
                raise RuntimeError("No physics-step controller output was observed")
            (out / f"{name}.json").write_text(json.dumps(dict(states=trajectory, arm_control_outputs=outputs)))
            diagnostics[name] = copy.deepcopy(diagnostic_samples)
            (out / f"{name}_diagnostic.json").write_text(json.dumps(diagnostics[name]))
            return trajectory, outputs, wall

        reference, reference_control, reference_wall = rollout("reference", nominal_actions)
        displacement = max(norm_difference(reference[0]["eef"][:3], s["eef"][:3]) for s in reference)
        report["reference_eef_displacement_m"] = displacement
        if displacement < 0.002:
            raise RuntimeError("Reference arm motion is under 2mm; test motion may be ineffective or unreachable")
        report["reference_rollout_wall_s"] = reference_wall
        report["physics_control_samples_per_rollout"] = len(reference_control)
        # Within-process control: same snapshot, actions and cache handling, but
        # native scene restore only. Its failure is not hidden or counted as a
        # patched-restore pass. The original uninterrupted reference is retained.
        probe = restore(restore_motor=False)
        probe_trace, probe_output, probe_wall = rollout("native_restore_probe", nominal_actions)
        probe.update(errors=eef_errors(reference, probe_trace),
                     first_physics_output_max_abs_error=control_error(reference_control[:1], probe_output[:1]),
                     all_physics_outputs_max_abs_error=control_error(reference_control, probe_output),
                     rollout_wall_s=probe_wall)
        report["native_restore_probe"] = probe
        save_report()
        report["replays"] = []
        replay_traces = []
        for i in range(args.repeats):
            item = restore()
            trajectory, output, wall = rollout(f"replay_{i+1:02d}", nominal_actions)
            item.update(replay=i+1, errors=eef_errors(reference, trajectory),
                        first_physics_output_max_abs_error=control_error(reference_control[:1], output[:1]),
                        all_physics_outputs_max_abs_error=control_error(reference_control, output),
                        rollout_wall_s=wall)
            report["replays"].append(item); replay_traces.append(trajectory)
            print(f"[FETCH] replay {i+1}/{args.repeats}: {item['errors']}", flush=True)
            save_report()

        branch_restore = restore()
        alternate, alternate_control, alternate_wall = rollout("alternate_branch", alternate_actions)
        branch_separation = norm_difference(reference[-1]["eef"][:3], alternate[-1]["eef"][:3])
        report["alternate_branch"] = dict(
            restore_check=branch_restore, endpoint_separation_m=branch_separation,
            first_saved_goal_output_error=control_error(reference_control[:1], alternate_control[:1]),
            input_command_max_abs_difference=2*args.amplitude, rollout_wall_s=alternate_wall)
        errors_keys = report["replays"][0]["errors"].keys()
        worst = {k: max(r["errors"][k] for r in report["replays"]) for k in errors_keys}
        pairwise = dict.fromkeys(errors_keys, 0.)
        for i in range(len(replay_traces)):
            for j in range(i):
                err = eef_errors(replay_traces[i], replay_traces[j])
                pairwise = {k: max(pairwise[k], err[k]) for k in errors_keys}
        limits = dict(position_m=0.001, linear_velocity_m_s=0.01, orientation_rad=0.01)
        extra_limits = dict(controller_state_max_abs=1e-8,
                            first_output_max_abs_native_coordinate_units=1e-4,
                            arm_joint_position_rad=0.01,
                            branch_endpoint_separation_min_m=0.002)
        physical_ok = all(d[k] < lim for d in [worst, pairwise] +
                          [r["immediate_errors"] for r in report["replays"]] +
                          [branch_restore["immediate_errors"]] for k, lim in limits.items())
        arm_ok = all(d["arm_joint_position_rad"] < extra_limits["arm_joint_position_rad"]
                     for d in [worst, pairwise] + [r["immediate_errors"] for r in report["replays"]]
                     + [branch_restore["immediate_errors"]])
        memory_ok = max([r["controller_state_max_abs_error"] for r in report["replays"]] +
                        [branch_restore["controller_state_max_abs_error"]]) <= extra_limits["controller_state_max_abs"]
        first_output_ok = max([r["first_physics_output_max_abs_error"] for r in report["replays"]] +
                              [report["alternate_branch"]["first_saved_goal_output_error"]]) <= extra_limits["first_output_max_abs_native_coordinate_units"]
        branch_ok = branch_separation >= extra_limits["branch_endpoint_separation_min_m"]
        motor_roundtrip_max = max(v for r in report["replays"] + [branch_restore]
                                  for v in r["final_motor_state_errors"].values())
        motor_ok = motor_roundtrip_max <= 1e-8
        report["actuator_state_restore_pass"] = motor_ok
        report["actuator_roundtrip_numeric_limit"] = 1e-8
        report.update(status="screening_pass" if physical_ok and arm_ok and memory_ok and first_output_ok and branch_ok and motor_ok else "screening_fail",
                      physical_replay_pass=physical_ok, arm_joint_replay_pass=arm_ok, controller_memory_pass=memory_ok,
                      first_physics_output_pass=first_output_ok, action_branch_pass=branch_ok,
                      max_versus_reference=worst, max_pairwise=pairwise,
                      physical_limits=limits, additional_engineering_screening_limits=extra_limits)
        # Summarize the original-vs-restored first inputs without changing verdicts.
        def difference(a, b):
            try:
                return tree_difference(a, b)
            except ValueError as exc:
                return str(exc)
        first_reference = diagnostics["reference"][0]
        diagnostic_summary = dict(
            status=report["status"],
            interpretation="Diagnostic only; retain original screening verdict and thresholds",
            controller_output_metadata=report["controller_output_metadata"],
            settings=report["diagnostic_scope"],
            original_reference_report="See report.json for physical replay and branch checks",
            comparisons=[])
        for name, records in diagnostics.items():
            if name == "reference":
                continue
            first = records[0]
            diagnostic_summary["comparisons"].append(dict(
                branch=name,
                first_step_input_max_abs_differences={
                    k: difference(first_reference["inputs"][k], first["inputs"][k])
                    for k in first_reference["inputs"]},
                first_step_memory_before_difference=difference(first_reference["memory_before"], first["memory_before"]),
                first_step_filter_differences={
                    k: difference(first_reference["filter"][k], first["filter"][k])
                    for k in first_reference["filter"]},
                first_step_memory_after_difference=difference(first_reference["memory_after"], first["memory_after"]),
                first_step_output_difference=difference(first_reference["output"], first["output"]),
                first_12_output_differences=[difference(a["output"], b["output"])
                    for a, b in zip(diagnostics["reference"], records)]))
        (out / "diagnostic_summary.json").write_text(json.dumps(diagnostic_summary, indent=2))
        report["diagnostic_summary_path"] = str(out / "diagnostic_summary.json")
        motor_summary = dict(
            status=report["status"],
            scope="One free-space Fetch checkpoint; extended actuator snapshot experiment; not full Pilot-0",
            checkpoint_measured_minus_applied_effort_max_abs=report["checkpoint_measured_minus_applied_effort_max_abs"],
            native_restore_probe=dict(
                first_output_error=probe["first_physics_output_max_abs_error"],
                motor_state_errors=probe["native_motor_state_errors"],
                physical_errors=probe["errors"]),
            extended_restore=dict(
                repeats=args.repeats,
                max_first_output_error=max(r["first_physics_output_max_abs_error"] for r in report["replays"]),
                motor_state_roundtrip_max_error=motor_roundtrip_max,
                physical_errors=worst,
                physical_replay_pass=physical_ok, controller_memory_pass=memory_ok,
                first_physics_output_pass=first_output_ok,
                actuator_state_restore_pass=motor_ok, action_branch_pass=branch_ok),
            first_step_velocity_differences={
                name: tree_difference(records[0]["inputs"]["joint_velocity"],
                                      diagnostics["reference"][0]["inputs"]["joint_velocity"])
                for name, records in diagnostics.items() if name!="reference"},
            thresholds_unchanged_from_previous_run=extra_limits,
            caution="A successful extended restore supports this adapter in this scene; no claim of complete engine state coverage")
        (out / "motor_restore_summary.json").write_text(json.dumps(motor_summary, indent=2))
        save_report()
        print(f"FETCH_CONTROLLER_{report['status'].upper()}", flush=True)
        print(f"[FETCH] Report: {report_path}", flush=True)
        return 0 if report["status"] == "screening_pass" else 2
    except Exception as exc:
        report.update(status="execution_error", error=str(exc), traceback=traceback.format_exc())
        save_report(); traceback.print_exc()
        return 1
    finally:
        if og is not None and og.app is not None:
            print("[FETCH] Closing; verdict is saved in report.json", flush=True)
            og.shutdown()


if __name__ == "__main__":
    sys.exit(main())
