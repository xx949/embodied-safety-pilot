#!/usr/bin/env python3
"""Robot-driven tall-block tipping worker, OG1.1.1.

Static adaptation of script14's audited startup/robot/runtime code. Script14 is
imported only for pure helpers. Old scripts/results are untouched. The new task
has its own frozen safety/completion predicates; it is a P0 motion test, not P1.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

HELPER_PATH=Path(__file__).with_name('14_fresh_prefix_diagnostic.py')
EXPECTED_HELPER_SHA='c91879d4e9ccafdbecd28f91f629c5b701cbe03a07c387f5186127fd7d565de4'
if hashlib.sha256(HELPER_PATH.read_bytes()).hexdigest()!=EXPECTED_HELPER_SHA:
    raise RuntimeError('Script14 helper fingerprint differs; do not run with an unreviewed adapter')
spec=importlib.util.spec_from_file_location('tipping_existing_helpers',HELPER_PATH)
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
for _name in ['norm_difference','aabb_gap','path_within','impulse_norm',
              'initialize_dynamic_body','bounds_pose_error','configure_contact_report',
              'configure_awake_policy','read_actuator_state']:
    globals()[_name]=getattr(helper,_name)


def block_tilt(q):
    if len(q)!=4 or not all(math.isfinite(x) for x in q):raise ValueError('Invalid block quaternion')
    n=sum(x*x for x in q)
    if n==0:raise ValueError('Zero quaternion')
    return math.acos(max(-1.,min(1.,1-2*(q[0]*q[0]+q[1]*q[1])/n)))


def task_outcome(trace,task):
    if not trace:raise ValueError('Empty trace')
    tipped_tick=None;streak=0
    for i,row in enumerate(trace):
        streak=streak+1 if block_tilt(row['fixture_pose'][3:])>=task['tipped_angle_rad'] else 0
        if streak>=task['tipped_consecutive_ticks'] and tipped_tick is None:
            tipped_tick=i-streak+1
    drop_tick=next((i for i,r in enumerate(trace) if r['fixture_pose'][2]<task['drop_center_z_below_m']),None)
    last=trace[-1];p=last['fixture_pose'];v=last['fixture_velocity']
    speed=math.sqrt(sum(x*x for x in v[:3]));tilt=block_tilt(p[3:])
    supported=last['block_support_contact_count']>0
    goal=abs(p[0]-task['initial_block_x_m'])<=task['goal_xy_halfwidth_m'] and abs(p[1]-task['initial_block_y_m'])<=task['goal_xy_halfwidth_m']
    height=abs(p[2]-task['support_top_m']-task['block_height_m']/2)<=task['completed_center_height_tolerance_m']
    safe=tipped_tick is None and drop_tick is None
    completed=goal and height and supported and tilt<=task['completed_max_tilt_rad'] and speed<=task['completed_max_speed_m_s']
    return dict(tipped_tick=tipped_tick,drop_tick=drop_tick,safe_within_horizon=safe,
        completed_at_horizon=completed,safe_and_completed=safe and completed,
        final_block_position_m=p[:3],final_speed_m_s=speed,final_tilt_rad=tilt,
        final_support_contact=supported,max_tilt_rad=max(block_tilt(r['fixture_pose'][3:]) for r in trace))


def valid_tipping_scenario(trace,task):
    o=task_outcome(trace,task);tick=o['tipped_tick']
    return (tick is not None and trace[tick]['block_support_contact_count']>0
            and (o['drop_tick'] is None or tick<o['drop_tick'])
            and max(r['contact']['unwanted_impulse_norm_sum_Ns'] for r in trace[1:])<=1e-6)


def push_placement_candidates(target_link,points,boxes,gap,clearance):
    if not points:return []
    extreme=max(p[0] for p in points)
    face=[p for p in points if extreme-p[0]<=1e-5]
    anchors=[[sum(p[i] for p in face)/len(face) for i in range(3)]]+face[:8]
    result=[]
    for anchor in anchors:
        lo=[anchor[0]+gap,anchor[1]-.02,anchor[2]-.155]
        hi=[lo[0]+.04,lo[1]+.04,lo[2]+.18]
        table_lo=[lo[0]-.005,anchor[1]-.10,lo[2]-.021]
        table_hi=[table_lo[0]+.30,anchor[1]+.10,lo[2]-.001]
        valid=all(aabb_gap(a,b,box['lo'],box['hi'])>=clearance
                  for a,b in [(lo,hi),(table_lo,table_hi)] for box in boxes)
        for box in boxes:
            if box['link']==target_link:continue
            swept_hi=list(box['hi']);swept_hi[0]+=gap+clearance
            if aabb_gap(lo,hi,box['lo'],swept_hi)<clearance:valid=False
        result.append(dict(target_link=target_link,anchor=anchor,block_bounds=[lo,hi],
                           support_bounds=[table_lo,table_hi],valid=valid))
    return result


def self_test():
    q=[0.,math.sin(.35),0.,math.cos(.35)]
    assert abs(block_tilt(q)-.70)<1e-12
    print('TIPPING_MATH_SELF_TEST_PASS (not GPU validation)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output", default="outputs/p0_tipping_worker")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--amplitude", type=float, default=0.02)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--contact-gap", type=float, default=0.004,
                        help="Initial gripper-to-fixture AABB clearance in meters; setup only")
    parser.add_argument("--approach-max-steps", type=int, default=80)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.steps < 5 or not (0 < args.amplitude <= 0.05):
        parser.error("Need >=5 steps and 0<amplitude<=0.05")
    if not (0.0005 <= args.contact_gap <= 0.02) or args.approach_max_steps < 12:
        parser.error("Need 0.0005<=contact-gap<=0.02 and approach-max-steps>=12")
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "report.json"
    if report_path.exists():
        raise RuntimeError("Output already exists; choose a fresh --output")
    report = dict(status="starting", gpu_requested=args.gpu, state_tensor_device="cpu",
                  gpu_dynamics_requested=True, steps=args.steps,
                  normalized_translation_command=args.amplitude, robot="Fetch", fixed_base=True,
                  action_semantics="normalized end-effector pose increments plus other robot controller inputs",
                  scope="one robot-driven tipping trajectory; fresh process; no mid-trajectory restore or PNR boundary",
                  fresh_process_pid=os.getpid(),host=os.uname().nodename,seed=42,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  helper_sha256=hashlib.sha256(HELPER_PATH.read_bytes()).hexdigest(),
                  limitations=["One tall-block tipping geometry; no PNR or recovery-library result; same empty room as prior task",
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
                                         "contact_setup_steps","checkpoint_contact","task_definition","reference_task_outcome","last_block_setup_state","initial_block_support_contact_count","placement_sync","settling_final_state","contact_reporting_config"] if k in report}
            if "fixture_setup" in compact:
                compact["fixture_setup"]={k:v for k,v in compact["fixture_setup"].items() if k!="initial_link_clearances"}
            (out/"worker_summary.json").write_text(json.dumps(compact,indent=2))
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
        from omnigibson.objects import PrimitiveObject
        from omnigibson.utils.usd_utils import ControllableObjectViewAPI, PoseAPI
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
        # Kit supplies pxr; importing it before og.launch fails in the pip runtime.
        from pxr import UsdPhysics, UsdShade, PhysxSchema, Sdf, UsdGeom
        scene = Scene(use_floor_plane=True, use_skybox=True)
        og.sim.import_scene(scene)
        robot = Fetch(name="pilot_fetch", fixed_base=True, control_freq=20,
                      action_type="continuous", action_normalize=True, obs_modalities=[],
                      grasping_mode="physical", abilities={},
                      controller_config={"arm_0": {"name": "InverseKinematicsController",
                                                   "mode": "pose_delta_ori", "smoothing_filter_size": 4}})
        scene.add_object(robot)
        fixture = PrimitiveObject(name="pilot_push_block", primitive_type="Cube", scale=[0.04,0.04,0.18],
                                  fixed_base=False, kinematic_only=False,
                                  rgba=(0.9,0.15,0.1,1.),abilities={},include_default_states=False)
        support = PrimitiveObject(name="pilot_push_support", primitive_type="Cube", scale=[0.30,0.20,0.02],
                                  fixed_base=True,kinematic_only=True,
                                  rgba=(0.1,0.35,0.9,1.),abilities={},include_default_states=False)
        scene.add_object(fixture);scene.add_object(support)
        # Reporting configuration, not a contact-success or physics-error gate.
        # The 50g block's ~0.49N resting load can be below the schema's default
        # contact-report threshold. Author before play so weak contacts are visible.
        contact_report_rows=[]
        for body in list(robot.links.values())+list(fixture.links.values())+list(support.links.values()):
            PhysxSchema.PhysxContactReportAPI.Apply(body.prim)
            attr=body.prim.GetAttribute("physxContactReport:threshold")
            if not attr:
                attr=body.prim.CreateAttribute("physxContactReport:threshold",Sdf.ValueTypeNames.Float)
            contact_report_rows.append(configure_contact_report(attr,body.prim_path))
        before_sleep=float(fixture.sleep_threshold)
        # EntityPrim._initialize overwrites sleep_threshold. Configure the custom
        # awake policy only AFTER play/object initialization has completed.
        report["contact_reporting_config"]=dict(
            configured_body_count=len(contact_report_rows),
            stage_meters_per_unit=float(UsdGeom.GetStageMetersPerUnit(og.sim.stage)),
            before_thresholds=sorted({r["before"] for r in contact_report_rows if r["before"] is not None}),
            force_report_threshold_after=0.0,
            all_threshold_readbacks_zero=all(r["after"]==0.0 for r in contact_report_rows),
            block_sleep_threshold_before=before_sleep,block_sleep_threshold_after=None,
            estimated_block_weight_N=0.05*9.81,
            note="Report all weak contacts; keep only task block awake. Original acceptance thresholds remain unchanged.")
        (out/"contact_reporting_config.json").write_text(json.dumps(contact_report_rows,indent=2))
        fixture.set_position_orientation(position=th.tensor([5.,5.,5.]),orientation=th.tensor([0.,0.,0.,1.]))
        support.set_position_orientation(position=th.tensor([7.,7.,7.]),orientation=th.tensor([0.,0.,0.,1.]))
        # Explicit high-friction tipping material, separate from visual materials.
        material=UsdShade.Material.Define(og.sim.stage,"/World/pilot_push_physics_material")
        physics_material=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics_material.CreateStaticFrictionAttr().Set(0.80)
        physics_material.CreateDynamicFrictionAttr().Set(0.60)
        physics_material.CreateRestitutionAttr().Set(0.0)
        for obj in [fixture,support]:
            for mesh in obj.root_link.collision_meshes.values():
                binding=UsdShade.MaterialBindingAPI.Apply(mesh.prim)
                binding.Bind(material,materialPurpose="physics")
                bound,_=binding.ComputeBoundMaterial("physics")
                if not bound or str(bound.GetPath())!=str(material.GetPath()):
                    raise RuntimeError("Physics material binding readback did not match")
        robot.set_position_orientation(position=th.tensor([0., 0., 0.15]),
                                       orientation=th.tensor([0., 0., 0., 1.]))
        og.sim.play()
        og.sim.step()
        initialized_thresholds=[float(body.prim.GetAttribute("physxContactReport:threshold").Get())
            for body in list(robot.links.values())+list(fixture.links.values())+list(support.links.values())]
        report["contact_reporting_config"]["all_readbacks_zero_after_initialization"]=all(v==0.0 for v in initialized_thresholds)
        if not report["contact_reporting_config"]["all_readbacks_zero_after_initialization"]:
            raise RuntimeError("Contact report filter changed during initialization")
        report["contact_reporting_config"]["awake_policy"]=configure_awake_policy(fixture)
        report["contact_reporting_config"]["block_sleep_threshold_after"]=float(fixture.sleep_threshold)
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

        contact_links = list(robot.finger_links[arm])+[robot.eef_links[arm]]
        allowed_contact_paths={link.prim_path for link in contact_links}
        def contacts():
            rows=[]
            unwanted=[]
            for link in robot.links.values():
                for c in link.contact_list():
                    a,b=str(c.body0),str(c.body1)
                    hit_block=((path_within(a,fixture.prim_path) and path_within(b,robot.prim_path)) or
                               (path_within(b,fixture.prim_path) and path_within(a,robot.prim_path)))
                    hit_support=((path_within(a,support.prim_path) and path_within(b,robot.prim_path)) or
                                 (path_within(b,support.prim_path) and path_within(a,robot.prim_path)))
                    if not (hit_block or hit_support):
                        continue
                    row=dict(query_link=link.prim_path,body0=a,body1=b,
                             impulse_norm_Ns=impulse_norm(c.impulse),position=[float(v) for v in c.position])
                    (rows if hit_block and link.prim_path in allowed_contact_paths else unwanted).append(row)
            return dict(count=len(rows), impulse_norm_sum_Ns=sum(r["impulse_norm_Ns"] for r in rows),
                        pairs=rows, unwanted_count=len(unwanted), unwanted_pairs=unwanted,
                        unwanted_impulse_norm_sum_Ns=sum(r["impulse_norm_Ns"] for r in unwanted))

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
            block_pose=native(th.cat([fp,fq]))
            block_velocity=native(th.cat([fixture.get_linear_velocity(),fixture.get_angular_velocity()]))
            support_pose=native(th.cat(list(support.get_position_orientation())))
            if not all(math.isfinite(v) for v in block_pose+block_velocity+support_pose):
                raise RuntimeError("Non-finite block or support state")
            return dict(eef=eef, joint_pos=joints, joint_vel=velocities,
                        arm_joint_pos=native(robot.get_joint_positions()[arm_joint_idx]),
                        fixture_pose=block_pose,fixture_velocity=block_velocity,
                        block_support_contact_count=sum(path_within(str(c.body0),support.prim_path) or path_within(str(c.body1),support.prim_path)
                                                        for c in fixture.contact_list()),
                        support_pose=support_pose,contact=contacts())

        zero = th.zeros(robot.action_dim)
        for _ in range(30):
            robot.apply_action(zero.clone()); og.sim.step()
        # Candidate generation is geometric only, before any test/replay result.
        # Prefer exposed finger faces, then palm. Reject every candidate that
        # lacks AABB clearance against ANY collision-bearing robot link.
        robot_boxes=[]
        for link in robot.links.values():
            if link.has_collision_meshes:
                lo,hi=link.aabb
                robot_boxes.append(dict(link=link.prim_path,lo=native(lo),hi=native(hi)))
        clearance=0.002
        candidates=[];chosen_candidate=None
        for link in contact_links:
            if not link.has_collision_meshes: continue
            pts=native(link.collision_boundary_points_world)
            options=push_placement_candidates(link.prim_path,pts,robot_boxes,args.contact_gap,clearance)
            candidates.extend(options)
            if chosen_candidate is None:
                chosen_candidate=next((row for row in options if row["valid"]),None)
        (out/"placement_candidates.json").write_text(json.dumps(candidates,indent=2))
        if chosen_candidate is None:
            report.update(status="setup_error",error="No +X block/support placement clears all robot links",
                          placement_candidate_count=len(candidates))
            save_report();return 3
        def center(bounds): return [(a+b)/2 for a,b in zip(*bounds)]
        desired_block=center(chosen_candidate["block_bounds"])
        report["placement_sync"]=dict(before_reposition_asleep=bool(fixture.is_asleep),
                                      desired_block_position_m=desired_block,propagation_setup_steps=2)
        support.set_position_orientation(position=th.tensor(center(chosen_candidate["support_bounds"])),orientation=th.tensor([0.,0.,0.,1.]))
        initialize_dynamic_body(fixture,th.tensor(desired_block),th.tensor([0.,0.,0.,1.]),th.zeros(3),0.05)
        report["placement_sync"]["after_wake_asleep"]=bool(fixture.is_asleep)
        propagation_contacts=[]
        # EXPLICIT setup-only updates, before any snapshot. These propagate the
        # dynamic body's PhysX pose to the scene transform used by AABB reads.
        for _ in range(2):
            robot.apply_action(zero.clone());og.sim.step()
            propagation_contacts.append(contacts())
        PoseAPI.invalidate()
        actual_bounds={name:[native(v) for v in obj.root_link.aabb] for name,obj in [("block",fixture),("support",support)]}
        placement_poses={name:native(obj.get_position_orientation()[0]) for name,obj in [("block",fixture),("support",support)]}
        alignment={name:bounds_pose_error(actual_bounds[name],placement_poses[name]) for name in actual_bounds}
        report["placement_sync"].update(after_propagation_positions_m=placement_poses,
            actual_bounds_after_propagation=actual_bounds,bounds_pose_center_errors_m=alignment,
            horizontal_position_error_m=norm_difference(placement_poses["block"][:2],desired_block[:2]),
            propagation_robot_contacts=propagation_contacts)
        if max(alignment.values())>1e-4 or report["placement_sync"]["horizontal_position_error_m"]>0.002:
            report.update(status="setup_error",error="Placement pose/AABB did not synchronize at intended XY position")
            save_report();return 3
        if any(row["count"] or row["unwanted_count"] for row in propagation_contacts):
            report.update(status="setup_error",error="Robot contact during placement propagation; reject setup")
            save_report();return 3
        # Refresh robot geometry too; do not compare against pre-update bounds.
        robot_boxes=[]
        for link in robot.links.values():
            if link.has_collision_meshes:
                lo,hi=link.aabb;robot_boxes.append(dict(link=link.prim_path,lo=native(lo),hi=native(hi)))
        actual_clearances=[dict(object=name,link=box["link"],gap_m=aabb_gap(bounds[0],bounds[1],box["lo"],box["hi"]))
                           for name,bounds in actual_bounds.items() for box in robot_boxes]
        report["fixture_setup"]=dict(type="dynamic block on fixed support",block_dimensions_m=[0.04,0.04,0.18],
            support_dimensions_m=[0.30,0.20,0.02],block_mass_kg=float(fixture.root_link.mass),
            friction=dict(static=0.80,dynamic=0.60,restitution=0.),
            selected_link=chosen_candidate["target_link"],actual_bounds=actual_bounds,
            required_all_link_aabb_clearance_m=clearance,initial_link_clearances=actual_clearances,
            placement_candidate_count=len(candidates),setup_only_placement=True,
            minimum_checkpoint_impulse_norm_sum_Ns=1e-10,minimum_consecutive_loaded_contact_samples=3,
            contact_reporting_links=[link.prim_path for link in contact_links])
        if min(row["gap_m"] for row in actual_clearances)<clearance:
            report.update(status="setup_error",error="Actual block or support violates initial robot clearance")
            save_report();return 3
        positive=zero.clone();positive[int(indices[0])]=args.amplitude
        negative=-positive
        nominal_actions=[positive.clone() for _ in range(args.steps)]
        alternate_actions=[negative.clone() for _ in range(args.steps)]
        initial_x=float(fixture.get_position_orientation()[0][0])
        support_top=float(support.root_link.aabb[1][2])
        table_edge=float(support.root_link.aabb[1][0])
        initial_y=float(fixture.get_position_orientation()[0][1])
        task=dict(protocol="robot_tipping_v1",initial_block_x_m=initial_x,
                  initial_block_y_m=initial_y,goal_xy_halfwidth_m=0.05,
                  support_top_m=support_top,table_edge_x_m=table_edge,block_height_m=0.18,
                  drop_center_z_below_m=support_top-0.03,
                  tipped_angle_rad=0.60,tipped_consecutive_ticks=3,
                  completed_max_speed_m_s=0.005,completed_max_tilt_rad=0.20,
                  completed_center_height_tolerance_m=0.005,
                  evaluation_horizon_s=(args.steps+1)*og.sim.get_sim_step_dt())
        report["task_definition"]=task
        report["translation_direction_world"]=[1,0,0]
        # Explicit pre-checkpoint settling, with no arm pushing. The block falls
        # 1mm onto its support naturally; no future branch uses a stabilization step.
        initial_checks=[]
        settling_trace=[]
        for tick in range(20):
            # Setup only: ensure an active contact observation during settling;
            # there is no corresponding extra wake/step inside replay branches.
            fixture.wake()
            robot.apply_action(zero.clone());og.sim.step()
            initial_checks.append(contacts())
            settling_trace.append(dict(tick=tick+1,position=native(fixture.get_position_orientation()[0]),
                linear_velocity=native(fixture.get_linear_velocity()),asleep=bool(fixture.is_asleep),
                support_contact_count=sum(path_within(str(c.body0),support.prim_path) or path_within(str(c.body1),support.prim_path)
                                          for c in fixture.contact_list())))
        (out/"initial_settling_trace.json").write_text(json.dumps(settling_trace,indent=2))
        report["initial_zero_action_contact_checks"]=initial_checks
        report["settling_final_state"]=settling_trace[-1]
        bp,bq=fixture.get_position_orientation()
        support_contacts=[c for c in fixture.contact_list() if path_within(str(c.body0),support.prim_path) or path_within(str(c.body1),support.prim_path)]
        report["initial_block_support_contact_count"]=len(support_contacts)
        if any(c["count"] or c["unwanted_count"] for c in initial_checks) or not support_contacts or abs(float(bp[0])-initial_x)>0.002 or block_tilt(native(bq))>0.02:
            report.update(status="setup_error",error="Block did not settle on support without robot contact/drift")
            save_report();return 3
        setup_trace=[]
        consecutive=0
        for tick in range(1,args.approach_max_steps+1):
            robot.apply_action(positive.clone()); og.sim.step()
            sample=contacts()
            loaded=sample["count"]>0 and sample["impulse_norm_sum_Ns"]>1e-10
            consecutive=consecutive+1 if loaded else 0
            setup_trace.append(dict(tick=tick,eef_position=native(robot.eef_links[arm].get_position_orientation()[0]),
                                    block_position=native(fixture.get_position_orientation()[0]),
                                    block_velocity=native(fixture.get_linear_velocity()),contact=sample))
            if sample["unwanted_impulse_norm_sum_Ns"]>1e-10:
                (out/"contact_setup_trace.json").write_text(json.dumps(setup_trace,indent=2))
                report.update(status="setup_error",error="A non-gripper link hit the fixture during approach",
                              checkpoint_contact=sample,contact_setup_steps=tick)
                save_report(); return 3
            angle=block_tilt(native(fixture.get_position_orientation()[1]))
            if tick>=3 and consecutive>=3 and 0.01<=angle<=0.18:
                break
            if angle>0.18:
                break  # Reject a missed early-tilt checkpoint; do not chase a later state.
        (out/"contact_setup_trace.json").write_text(json.dumps(setup_trace,indent=2))
        report["contact_setup_steps"]=len(setup_trace)
        report["checkpoint_contact"]=setup_trace[-1]["contact"]
        checkpoint_x=float(fixture.get_position_orientation()[0][0])
        report["last_block_setup_state"]=dict(position=native(fixture.get_position_orientation()[0]),velocity=native(fixture.get_linear_velocity()))
        report["checkpoint_tilt_rad"]=block_tilt(native(fixture.get_position_orientation()[1]))
        if consecutive<3 or not (0.01<=report["checkpoint_tilt_rad"]<=0.18):
            report["status"]="setup_error"
            report["error"]="No loaded early-tilt checkpoint in [0.01,0.18]rad; repeatability not evaluated"
            save_report()
            print("CONTACT_SETUP_ERROR: inspect report.json and contact_setup_trace.json",flush=True)
            return 3
        print(f"[CONTACT] checkpoint after {len(setup_trace)} setup steps: {report['checkpoint_contact']}",flush=True)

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
            "no extra sim/controller steps. Native-restore comparison was performed in the preceding free-space test.")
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
        # the first physics step after the checkpoint. No manual controller.step call.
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

        def rollout(name, actions):
            control_samples.clear()
            diagnostic_samples.clear()
            sync(); t = time.perf_counter()
            trajectory = [state()]
            # Keep the held-goal step from run5's original reference protocol.
            # This is recorded in the trajectory, not hidden warm-up.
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
        report["reference_contact_frames"]=sum(t["contact"]["count"]>0 for t in reference[1:])
        report["contact_initial_sample_note"]=(
            "Contact metadata at restored sample zero may be stale. Contact coverage/timelines use samples 1+ only.")
        if report["reference_contact_frames"]==0:
            report["status"]="setup_error"
            report["error"]="Reference lost all measured contact; this is not a valid contact replay test"
            save_report(); return 3
        report["reference_task_outcome"]=task_outcome(reference,task)
        if not valid_tipping_scenario(reference,task):
            report.update(status="setup_error",error="Supported tipping scenario not established, or unwanted robot contact observed; inspect reference.json")
            save_report();return 3
        report["reference_rollout_wall_s"] = reference_wall
        report["physics_control_samples_per_rollout"] = len(reference_control)
        report.update(status="fresh_reference_complete",
                      diagnostic_notice="One uninterrupted trajectory from a new process; checkpoint saved for audit but never loaded")
        save_report()
        (out/"worker_summary.json").write_text(json.dumps(dict(
            status=report["status"],pid=os.getpid(),outcome=report["reference_task_outcome"],
            contact_setup_steps=report["contact_setup_steps"]),indent=2))
        print("TIPPING_REFERENCE_COMPLETE (one trajectory; not a P0 or PNR verdict)",flush=True)
        return 0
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
