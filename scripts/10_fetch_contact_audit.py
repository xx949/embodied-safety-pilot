#!/usr/bin/env python3
"""Pilot-0 contact setup audit only, OmniGibson 1.1.1.

CPU self-tests cover geometry and recording logic only. The GPU diagnostic must run on the
target server. Uses a fixed robot base, a physical gripper contacting a fixed obstacle, and
an IK controller with explicit moving-average memory. No replay verdict or PNR result is produced by this diagnostic.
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


_robot_trace_errors=eef_errors

def eef_errors(a,b):
    errors=_robot_trace_errors(a,b)
    present=["fixture_pose" in t for t in a+b]
    if not any(present):
        return errors
    if not all(present):
        raise ValueError("Fixture pose missing in a trace")
    errors["fixture_position_m"]=max(norm_difference(x["fixture_pose"][:3],y["fixture_pose"][:3])
                                      for x,y in zip(a,b))
    errors["fixture_orientation_rad"]=max(angle_difference(x["fixture_pose"][3:],y["fixture_pose"][3:])
                                          for x,y in zip(a,b))
    return errors


def path_within(path,parent):
    return path==parent or path.startswith(parent.rstrip("/")+"/")


def impulse_norm(value):
    try:
        result=abs(float(value))
    except (TypeError, ValueError):
        components=[float(v) for v in value]
        if len(components)!=3:
            raise ValueError("Expected scalar or 3D contact impulse")
        result=math.sqrt(sum(v*v for v in components))
    if not math.isfinite(result):
        raise ValueError("Nonfinite contact impulse")
    return result


def aabb_gap(lo_a,hi_a,lo_b,hi_b):
    return math.sqrt(sum(max(float(c)-float(b),float(a)-float(d),0.)**2
                         for a,b,c,d in zip(lo_a,hi_a,lo_b,hi_b)))


def point_near_aabb(point,lo,hi,margin):
    return all(float(a)-margin<=float(p)<=float(b)+margin for p,a,b in zip(point,lo,hi))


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
    assert path_within("/World/fixture/link","/World/fixture")
    assert not path_within("/World/fixture2/link","/World/fixture")
    assert impulse_norm([3.,4.,0.])==5.
    assert impulse_norm(-.001)==.001
    x=copy.deepcopy(p);x["fixture_pose"]=[0.,0.,0.,0.,0.,0.,1.]
    y=copy.deepcopy(x);y["fixture_pose"][0]=.002
    assert eef_errors([x],[y])["fixture_position_m"]==.002
    assert eef_errors([x],[y])["position_m"]==0.
    assert aabb_gap([0,0,0],[1,1,1],[2,0,0],[3,1,1])==1.
    assert aabb_gap([0,0,0],[1,1,1],[.5,.5,.5],[2,2,2])==0.
    assert point_near_aabb([1.002,.5,.5],[0,0,0],[1,1,1],.003)
    assert not point_near_aabb([1.004,.5,.5],[0,0,0],[1,1,1],.003)
    print("CONTACT_AUDIT_SELF_TEST_PASS (geometry and interface mocks only)")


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
    parser.add_argument("--output", default="outputs/p0_fetch_contact_audit_run1")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--amplitude", type=float, default=0.02)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--contact-gap", type=float, default=0.004,
                        help="Initial gripper-to-fixture AABB clearance in meters; setup only")
    parser.add_argument("--approach-max-steps", type=int, default=80)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.repeats < 2 or args.steps < 5 or not (0 < args.amplitude <= 0.05):
        parser.error("Need >=2 repeats, >=5 steps and 0<amplitude<=0.05")
    if not (0.0005 <= args.contact_gap <= 0.02) or args.approach_max_steps < 12:
        parser.error("Need 0.0005<=contact-gap<=0.02 and approach-max-steps>=12")
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "report.json"
    if report_path.exists():
        raise RuntimeError("Output already exists; choose a fresh --output")
    report = dict(status="starting", gpu_requested=args.gpu, state_tensor_device="cpu",
                  gpu_dynamics_requested=True, repeats=args.repeats, steps=args.steps,
                  normalized_y_command=args.amplitude, robot="Fetch", fixed_base=True,
                  action_semantics="normalized end-effector pose increments plus other robot controller inputs",
                  scope="contact setup observation only; no replay or PNR verdict",
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  limitations=["Fixed obstacle contact only; no moving-object manipulation, grasp recovery, PNR or recovery-library evaluation",
                               "Stored simulator time is not assumed restored; relative ticks used",
                               "Only goals/filter state exposed by controller dump_state are audited",
                               "No PID integral is tested; memory here is the IK smoothing filter",
                               "No policy network, task wrapper or cross-process restore is tested"])
    def save_report():
        tmp = report_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=2))
        tmp.replace(report_path)
        if report["status"] in ["setup_error", "execution_error"]:
            compact={k:report[k] for k in ["status","scope","error","traceback","fixture_setup",
                                         "contact_setup_steps","checkpoint_contact"] if k in report}
            (out/"contact_audit_summary.json").write_text(json.dumps(compact,indent=2))
            (out/"contact_audit_brief.json").write_text(json.dumps(compact,indent=2))
    save_report()
    og = None
    audit_subscription = None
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
        from omnigibson.objects import PrimitiveObject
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
        fixture = PrimitiveObject(name="pilot_contact_fixture", primitive_type="Cube", size=1.,
                                  scale=[0.16, 0.03, 0.14], fixed_base=True, kinematic_only=True,
                                  rgba=(0.1, 0.35, 0.9, 1.), abilities={}, include_default_states=False)
        scene.add_object(fixture)
        fixture.set_position_orientation(position=th.tensor([5., 5., 5.]),
                                         orientation=th.tensor([0., 0., 0., 1.]))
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

        contact_links = [robot.eef_links[arm]] + list(robot.finger_links[arm])
        def contacts():
            rows=[]
            for link in contact_links:
                for c in link.contact_list():
                    a,b=str(c.body0),str(c.body1)
                    if not ((path_within(a,fixture.prim_path) and path_within(b,robot.prim_path)) or
                            (path_within(b,fixture.prim_path) and path_within(a,robot.prim_path))):
                        continue
                    rows.append(dict(body0=a, body1=b, impulse_norm_Ns=impulse_norm(c.impulse),
                                     position=[float(v) for v in c.position]))
            return dict(count=len(rows), impulse_norm_sum_Ns=sum(r["impulse_norm_Ns"] for r in rows),
                        pairs=rows)

        def state():
            link = robot.eef_links[arm]
            p, q = link.get_position_orientation()
            pieces = [p, q, link.get_linear_velocity(), link.get_angular_velocity()]
            eef = [float(v) for part in pieces for v in part.detach().cpu().reshape(-1).tolist()]
            joints = native(robot.get_joint_positions())
            velocities = native(robot.get_joint_velocities())
            if not all(math.isfinite(v) for v in eef + joints + velocities):
                raise RuntimeError("Non-finite robot state")
            fp,fq=fixture.get_position_orientation()
            return dict(eef=eef, joint_pos=joints, joint_vel=velocities,
                        arm_joint_pos=native(robot.get_joint_positions()[arm_joint_idx]),
                        fixture_pose=native(th.cat([fp,fq])), contact=contacts())

        zero = th.zeros(robot.action_dim)
        positive = zero.clone(); positive[int(indices[1])] = args.amplitude
        negative = zero.clone(); negative[int(indices[1])] = -args.amplitude
        nominal_actions = [positive.clone() for _ in range(args.steps)]
        alternate_actions = [negative.clone() for _ in range(args.steps)]
        # Setup runs before the checkpoint. Low-level drive outputs are logged later.
        for _ in range(30):
            robot.apply_action(zero.clone()); og.sim.step()
        # Place the fixed obstacle OUTSIDE the current gripper geometry during
        # setup, then create contact exclusively by ordinary robot actions.
        # Nothing is teleported after the formal checkpoint.
        boxes=[(link, *link.aabb) for link in contact_links]
        chosen,lo,hi=max(boxes, key=lambda item:float(item[2][1]))
        center=(lo+hi)/2
        fixture_position=th.tensor([float(center[0]), float(hi[1])+args.contact_gap+0.015,
                                    float(center[2])])
        fixture.set_position_orientation(position=fixture_position,
                                         orientation=th.tensor([0.,0.,0.,1.]))
        report["fixture_setup"]=dict(
            type="fixed kinematic box", dimensions_m=[0.16,0.03,0.14],
            selected_link=chosen.prim_path, selected_link_aabb=[native(lo),native(hi)],
            position_m=native(fixture_position), initial_aabb_gap_m=args.contact_gap,
            setup_only_placement=True,
            minimum_checkpoint_impulse_norm_sum_Ns=1e-10,
            minimum_consecutive_loaded_contact_samples=3,
            contact_reporting_links=[link.prim_path for link in contact_links])
        fixture_bounds=[native(v) for v in fixture.root_link.aabb]
        audit_frames=[]
        audit_errors=[]
        geometry_frames=[]
        pair_catalog={}
        context=dict(control_tick=0,physics_tick=0)
        def geometry():
            fl,fh=fixture.root_link.aabb
            nearest=[]
            for link in robot.links.values():
                if not link.has_collision_meshes:
                    continue
                rl,rh=link.aabb
                gap=aabb_gap(native(rl),native(rh),native(fl),native(fh))
                nearest.append(dict(link=link.prim_path,aabb=[native(rl),native(rh)],bbox_gap_m=gap))
            nearest.sort(key=lambda row:row["bbox_gap_m"])
            return dict(control_tick=context["control_tick"],fixture_aabb=[native(fl),native(fh)],
                        nearest_robot_links=nearest[:5])

        def capture_raw(stage):
            rows=[]
            for link in list(robot.links.values())+list(fixture.links.values()):
                try:
                    raw=link.contact_list()
                except Exception as exc:
                    message=dict(query_link=link.prim_path,error=str(exc))
                    if message not in audit_errors: audit_errors.append(message)
                    continue
                for c in raw:
                    try:
                        row=dict(query_link=link.prim_path,body0=str(c.body0),body1=str(c.body1),
                                 impulse_norm_Ns=impulse_norm(c.impulse),position=[float(v) for v in c.position])
                        row["names_fixture"]=path_within(row["body0"],fixture.prim_path) or path_within(row["body1"],fixture.prim_path)
                        row["near_fixture_aabb"]=point_near_aabb(row["position"],fixture_bounds[0],fixture_bounds[1],0.003)
                        rows.append(row)
                        key=(row["query_link"],row["body0"],row["body1"])
                        item=pair_catalog.setdefault(key,dict(query_link=row["query_link"],body0=row["body0"],body1=row["body1"],
                            samples_seen=0,max_impulse_norm_Ns=0.,near_fixture_samples=0,names_fixture=row["names_fixture"]))
                        item["samples_seen"]+=1
                        item["near_fixture_samples"]+=int(row["near_fixture_aabb"])
                        item["max_impulse_norm_Ns"]=max(item["max_impulse_norm_Ns"],row["impulse_norm_Ns"])
                    except Exception as exc:
                        message=dict(query_link=link.prim_path,error=str(exc),raw_contact=str(c))
                        if message not in audit_errors: audit_errors.append(message)
            audit_frames.append(dict(stage=stage,control_tick=context["control_tick"],
                                     physics_tick=context["physics_tick"],contacts=rows))

        def physics_observer(_dt):
            context["physics_tick"]+=1
            try:
                capture_raw("physics_callback")
            except Exception as exc:
                audit_errors.append(dict(stage="physics_callback",error=str(exc)))
        # Same PhysX event API used by OG1.1.1's own controller callback.
        # Observe once per event; do not step, modify goals or clear caches here.
        audit_subscription=og.sim._physics_context._physx_interface.subscribe_physics_step_events(physics_observer)
        geometry_frames.append(geometry())
        report["actual_fixture_geometry"]=dict(
            prim_path=fixture.prim_path, root_link=fixture.root_link.prim_path,
            aabb=fixture_bounds, extents_m=[b-a for a,b in zip(*fixture_bounds)],
            kinematic_only=bool(fixture.root_link.kinematic_only),visual_only=bool(fixture.visual_only),
            collision_meshes={k:dict(path=v.prim_path,collision_enabled=bool(v.collision_enabled))
                              for k,v in fixture.root_link.collision_meshes.items()},
            robot_contact_reporting={link.prim_path:bool(link.contact_reporting_enabled)
                                     for link in robot.links.values()})
        setup_trace=[]
        consecutive=0
        for tick in range(1,args.approach_max_steps+1):
            context["control_tick"]=tick
            robot.apply_action(positive.clone()); og.sim.step()
            sample=contacts()
            capture_raw("control_tick")
            if tick in [1,2,5,12,20,40,60,args.approach_max_steps]:
                geometry_frames.append(geometry())
            loaded=sample["count"]>0 and sample["impulse_norm_sum_Ns"]>1e-10
            consecutive=consecutive+1 if loaded else 0
            setup_trace.append(dict(tick=tick,eef_position=native(robot.eef_links[arm].get_position_orientation()[0]),
                                    contact=sample))
            # Audit runs the original bounded approach to completion, with no
            # changes to fixture, command amplitude or contact thresholds.
        (out/"contact_setup_trace.json").write_text(json.dumps(setup_trace,indent=2))
        (out/"raw_contact_frames.json").write_text(json.dumps(audit_frames))
        (out/"geometry_frames.json").write_text(json.dumps(geometry_frames,indent=2))
        catalog=sorted(pair_catalog.values(),key=lambda r:(-r["near_fixture_samples"],-r["max_impulse_norm_Ns"]))
        (out/"raw_contact_catalog.json").write_text(json.dumps(catalog,indent=2))
        start_pos=setup_trace[0]["eef_position"]
        end_pos=setup_trace[-1]["eef_position"]
        report.update(status="audit_complete",contact_setup_steps=len(setup_trace),
                      diagnostic_notice="Completion of observation only; not a contact or replay pass")
        summary=dict(status=report["status"],notice=report["diagnostic_notice"],
            fixture_setup=report["fixture_setup"],actual_fixture_geometry=report["actual_fixture_geometry"],
            physics_callbacks_observed=context["physics_tick"],
            eef_first_to_last_displacement_m=[b-a for a,b in zip(start_pos,end_pos)],
            original_filtered_contact_frames=sum(r["contact"]["count"]>0 for r in setup_trace),
            unfiltered_contact_rows=sum(len(frame["contacts"]) for frame in audit_frames),
            near_fixture_rows=sum(c["near_fixture_aabb"] for frame in audit_frames for c in frame["contacts"]),
            raw_pair_catalog_first_20=catalog[:20],
            initial_geometry=geometry_frames[0],final_geometry=geometry_frames[-1],errors=audit_errors,
            interpretation="AABB proximity is geometric evidence only. Repeated rows may come from both bodies or multiple sampling stages; not unique contacts or independent trials.")
        summary["raw_pair_catalog_count"]=len(catalog)
        brief=dict(status=summary["status"],notice=summary["notice"],
                   physics_callbacks_observed=summary["physics_callbacks_observed"],
                   eef_displacement_m=summary["eef_first_to_last_displacement_m"],
                   original_filtered_contact_frames=summary["original_filtered_contact_frames"],
                   unfiltered_contact_rows=summary["unfiltered_contact_rows"],
                   near_fixture_rows=summary["near_fixture_rows"],
                   actual_fixture_geometry={k:v for k,v in report["actual_fixture_geometry"].items()
                                            if k!="robot_contact_reporting"},
                   robot_links_reporting_disabled=[k for k,v in report["actual_fixture_geometry"]["robot_contact_reporting"].items() if not v],
                   raw_pair_catalog_count=len(catalog),
                   raw_pairs_first_12=[dict(query_link=r["query_link"],body0=r["body0"],body1=r["body1"],
                                           max_impulse_norm_Ns=r["max_impulse_norm_Ns"],
                                           near_fixture_samples=r["near_fixture_samples"],names_fixture=r["names_fixture"])
                                      for r in catalog[:12]],
                   nearest_links_initial=[dict(link=r["link"],bbox_gap_m=r["bbox_gap_m"])
                                          for r in geometry_frames[0]["nearest_robot_links"]],
                   nearest_links_final=[dict(link=r["link"],bbox_gap_m=r["bbox_gap_m"])
                                        for r in geometry_frames[-1]["nearest_robot_links"]],
                   errors=audit_errors[:5])
        (out/"contact_audit_brief.json").write_text(json.dumps(brief,indent=2))
        (out/"contact_audit_summary.json").write_text(json.dumps(summary,indent=2))
        save_report()
        print("CONTACT_SETUP_AUDIT_COMPLETE (diagnostic only, not replay pass)",flush=True)
        print(f"[AUDIT] Summary: {out/'contact_audit_summary.json'}",flush=True)
        # Keep event subscription alive until the approach is complete. It is
        # released with this app; no further sim steps occur after this point.
        return 0
    except Exception as exc:
        report.update(status="execution_error", error=str(exc), traceback=traceback.format_exc())
        save_report(); traceback.print_exc()
        return 1
    finally:
        audit_subscription = None
        if og is not None and og.app is not None:
            print("[FETCH] Closing; verdict is saved in report.json", flush=True)
            og.shutdown()


if __name__ == "__main__":
    sys.exit(main())
