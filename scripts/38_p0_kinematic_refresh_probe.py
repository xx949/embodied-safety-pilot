#!/usr/bin/env python3
"""P0 candidate repair: explicit kinematic refresh, same critical clips and gates.

This is a diagnostic candidate, not a confirmed fix. The installed 4.1 runtime API
is checked; unsupported API stops with an error, never a hidden warm-up step.
Ancestor 37_p0_critical_push_replay.py SHA256 b5fdb4b5140afe5a539b65ef298f965e99b6c43b10da2c480a98a49ac074e29a.

New selection: ten distinct supported moving near-edge states from an existing
uninterrupted nominal trajectory, within a declared pre-drop sampling window.
Every selected state is reconstructed by a nominal prefix, actually SAVED, then
LOADED five times. Prefix reconstruction is NOT used in place of state loading.
Original extra engineering statuses remain; original terminal metrics are audited
separately in critical_clip_summary.json. CPU --plan-only does not launch GPU.

Ancestor: 12_dynamic_push_replay.py SHA256 7ca44baa7eaaecb99be9311f33792aeba8c0ceef965a6bd5e9240a4ec7b38726.

CPU self-tests cover comparison logic only. The GPU experiment must run on the
target server. Uses a fixed robot base, a physical gripper pushing a dynamic block on a short support, and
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
from p0_critical_helpers import (
    make_plan, checkpoint_observation, summarize as summarize_critical,
    write_json as write_critical_json, read_json as read_critical_json,
    self_test as critical_helpers_self_test)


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
    if all("fixture_velocity" in t for t in a+b):
        errors["fixture_linear_velocity_m_s"]=max(norm_difference(x["fixture_velocity"][:3],y["fixture_velocity"][:3]) for x,y in zip(a,b))
        errors["fixture_angular_velocity_rad_s"]=max(norm_difference(x["fixture_velocity"][3:],y["fixture_velocity"][3:]) for x,y in zip(a,b))
        errors["support_position_m"]=max(norm_difference(x["support_pose"][:3],y["support_pose"][:3]) for x,y in zip(a,b))
        errors["support_orientation_rad"]=max(angle_difference(x["support_pose"][3:],y["support_pose"][3:]) for x,y in zip(a,b))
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


def placement_candidates(target_link,points,boxes,radius,gap,clearance):
    if not points:
        return []
    # Deterministic preference: outward +X first, then lateral/upward faces.
    # Scores are not fitted to contact/replay outcomes.
    directions=[(0,1),(1,1),(1,-1),(2,1),(0,-1),(2,-1)]
    result=[]
    for axis,sign in directions:
        extreme=max(sign*p[axis] for p in points)
        face=[p for p in points if extreme-sign*p[axis]<=1e-5]
        face_center=[sum(p[i] for p in face)/len(face) for i in range(3)]
        anchors=[face_center]+face[:8]
        for anchor in anchors:
            center=list(anchor);center[axis]+=sign*(radius+gap)
            lo=[p-radius for p in center];hi=[p+radius for p in center]
            distances={b["link"]:aabb_gap(lo,hi,b["lo"],b["hi"]) for b in boxes}
            valid=all(d>=clearance for d in distances.values())
            # Extra room for other links along the nominal approach reduces the
            # chance that a wrist catches the fixture before the selected finger.
            for b in boxes:
                if b["link"]==target_link:
                    continue
                swept_lo=list(b["lo"]);swept_hi=list(b["hi"])
                if sign>0: swept_hi[axis]+=gap+clearance
                else: swept_lo[axis]-=gap+clearance
                if aabb_gap(lo,hi,swept_lo,swept_hi)<clearance:
                    valid=False
            result.append(dict(target_link=target_link,axis=axis,sign=sign,center=center,
                               anchor=list(anchor),min_initial_clearance_m=min(distances.values()),
                               valid=valid))
    return result


def push_placement_candidates(target_link,points,boxes,gap,clearance):
    if not points: return []
    extreme=max(p[0] for p in points)
    face=[p for p in points if extreme-p[0]<=1e-5]
    anchors=[[sum(p[i] for p in face)/len(face) for i in range(3)]]+face[:8]
    result=[]
    for anchor in anchors:
        block_lo=[anchor[0]+gap,anchor[1]-.015,anchor[2]-.065]
        block_hi=[block_lo[0]+.06,block_lo[1]+.03,block_lo[2]+.08]
        table_lo=[block_lo[0]-.005,anchor[1]-.07,block_lo[2]-.021]
        table_hi=[block_hi[0]+.025,anchor[1]+.07,block_lo[2]-.001]
        valid=all(aabb_gap(lo,hi,b["lo"],b["hi"])>=clearance
                  for lo,hi in [(block_lo,block_hi),(table_lo,table_hi)] for b in boxes)
        for b in boxes:
            if b["link"]==target_link: continue
            swept_hi=list(b["hi"]);swept_hi[0]+=gap+clearance
            if aabb_gap(block_lo,block_hi,b["lo"],swept_hi)<clearance: valid=False
        result.append(dict(target_link=target_link,anchor=anchor,block_bounds=[block_lo,block_hi],
                           support_bounds=[table_lo,table_hi],valid=valid))
    return result


def task_outcome(trace,task):
    drop_tick=next((i for i,row in enumerate(trace) if row["fixture_pose"][2]<task["drop_center_z_below_m"]),None)
    last=trace[-1];p=last["fixture_pose"];v=last["fixture_velocity"]
    goal=task["goal_x_min_m"]<=p[0]<=task["goal_x_max_m"] and task["goal_y_min_m"]<=p[1]<=task["goal_y_max_m"]
    height_ok=abs(p[2]-(task["support_top_m"]+task["block_height_m"]/2))<=task["completed_center_height_tolerance_m"]
    # Angle of the block's local vertical relative to world vertical; yaw is allowed.
    q=p[3:];n=sum(x*x for x in q)
    if n==0: raise ValueError("Zero block quaternion")
    upright_cos=1-2*(q[0]**2+q[1]**2)/n
    tilt=math.acos(max(-1.,min(1.,upright_cos)))
    speed=math.sqrt(sum(x*x for x in v[:3]))
    supported=last.get("block_support_contact_count",0)>0
    completed=goal and height_ok and supported and tilt<=task["completed_max_tilt_rad"] and speed<=task["completed_max_speed_m_s"]
    safe=drop_tick is None
    return dict(drop_tick=drop_tick,safe_within_horizon=safe,completed_at_horizon=completed,
                safe_and_completed=safe and completed,final_block_position_m=p[:3],
                final_speed_m_s=speed,final_tilt_rad=tilt,final_support_contact=supported)


def initialize_dynamic_body(obj,position,orientation,zero_velocity,mass):
    """Setup only: pose/velocity changes do not imply a sleeping actor is awake."""
    obj.set_position_orientation(position=position,orientation=orientation)
    obj.set_linear_velocity(zero_velocity.clone())
    obj.set_angular_velocity(zero_velocity.clone())
    obj.root_link.mass=mass
    obj.wake()


def bounds_pose_error(bounds,position):
    values=list(bounds[0])+list(bounds[1])+list(position)
    if len(bounds[0])!=3 or len(bounds[1])!=3 or len(position)!=3 or not all(math.isfinite(x) for x in values):
        raise ValueError("Invalid bounds/pose consistency input")
    return norm_difference([(a+b)/2 for a,b in zip(*bounds)],position)


def configure_contact_report(attribute,body_path):
    """Author force-report filter, with readback; no force/state manipulation."""
    before=attribute.Get()
    if not attribute.Set(0.0):
        raise RuntimeError(f"Cannot configure contact reporting for {body_path}")
    after=attribute.Get()
    if after is None or float(after)!=0.0:
        raise RuntimeError(f"Contact report threshold readback failed for {body_path}: {after}")
    return dict(body=body_path,before=None if before is None else float(before),after=float(after))


def configure_awake_policy(obj):
    """Call after EntityPrim initialization, which authors its own default."""
    before=float(obj.sleep_threshold)
    obj.sleep_threshold=0.0
    after=float(obj.sleep_threshold)
    if after!=0.0:
        raise RuntimeError(f"Block sleep-threshold readback failed after initialization: {after}")
    obj.wake()
    return dict(configured_after_object_initialization=True,
                after_initialization_before_custom_policy=before,after_custom_policy=after)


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
    points=[[x,y,z] for x in [.4,.5] for y in [-.02,.02] for z in [1.,1.02]]
    boxes=[dict(link="finger",lo=[.4,-.02,1.],hi=[.5,.02,1.02]),
           dict(link="wrist",lo=[.2,-.06,.98],hi=[.39,.06,1.05])]
    options=placement_candidates("finger",points,boxes,.015,.004,.002)
    selected=next(r for r in options if r["valid"])
    assert selected["axis"]==0 and selected["sign"]==1
    lo=[v-.015 for v in selected["center"]];hi=[v+.015 for v in selected["center"]]
    assert all(aabb_gap(lo,hi,b["lo"],b["hi"])>=.002 for b in boxes)
    blocked=boxes+[dict(link="obstruction",lo=[-10,-10,-10],hi=[10,10,10])]
    assert not any(r["valid"] for r in placement_candidates("finger",points,blocked,.015,.004,.002))
    options=push_placement_candidates("finger",points,boxes,.004,.002)
    assert any(r["valid"] for r in options)
    assert not any(r["valid"] for r in push_placement_candidates("finger",points,blocked,.004,.002))
    task=dict(goal_x_min_m=.1,goal_x_max_m=.2,goal_y_min_m=-.1,goal_y_max_m=.1,support_top_m=1.,block_height_m=.08,
              drop_center_z_below_m=.97,completed_center_height_tolerance_m=.005,
              completed_max_tilt_rad=.2,completed_max_speed_m_s=.02)
    good=dict(fixture_pose=[.15,0.,1.04,0.,0.,0.,1.],fixture_velocity=[0.]*6,block_support_contact_count=1)
    assert task_outcome([good],task)["safe_and_completed"]
    off=copy.deepcopy(good);off["fixture_pose"][0]=.3
    assert task_outcome([off],task)["safe_within_horizon"] and not task_outcome([off],task)["completed_at_horizon"]
    dropped=copy.deepcopy(good);dropped["fixture_pose"][2]=.9
    assert task_outcome([good,dropped,good],task)["drop_tick"]==1
    assert not task_outcome([good,dropped,good],task)["safe_and_completed"]
    yaw=copy.deepcopy(good);yaw["fixture_pose"][3:]=[0.,0.,math.sin(.6),math.cos(.6)]
    assert task_outcome([yaw],task)["safe_and_completed"]
    unsupported=copy.deepcopy(good);unsupported["block_support_contact_count"]=0
    assert not task_outcome([unsupported],task)["completed_at_horizon"]
    off_y=copy.deepcopy(good);off_y["fixture_pose"][1]=.2
    assert not task_outcome([off_y],task)["completed_at_horizon"]
    fast=copy.deepcopy(good);fast["fixture_velocity"][0]=.03
    assert not task_outcome([fast],task)["completed_at_horizon"]
    body=copy.deepcopy(p)
    body.update(fixture_pose=[0.,0.,1.,0.,0.,0.,1.],fixture_velocity=[0.]*6,support_pose=[0.,0.,.95,0.,0.,0.,1.])
    moved=copy.deepcopy(body);moved["fixture_velocity"][0]=.02
    assert eef_errors([body],[moved])["fixture_linear_velocity_m_s"]==.02
    assert eef_errors([body],[moved])["linear_velocity_m_s"]==0.
    class Root:
        mass=0.
    class DynamicBody:
        def __init__(self): self.root_link=Root();self.calls=[]
        def set_position_orientation(self,**kw): self.calls.append("pose")
        def set_linear_velocity(self,v): self.calls.append("linear_velocity")
        def set_angular_velocity(self,v): self.calls.append("angular_velocity")
        def wake(self): self.calls.append("wake")
    actor=DynamicBody()
    initialize_dynamic_body(actor,[1.,2.,3.],[0.,0.,0.,1.],Buffer([0.,0.,0.]),.05)
    assert actor.calls==["pose","linear_velocity","angular_velocity","wake"]
    assert actor.root_link.mass==.05
    assert bounds_pose_error([[.5,1.5,2.5],[1.5,2.5,3.5]],[1.,2.,3.])==0.
    assert bounds_pose_error([[4.97,4.985,0.],[5.03,5.015,.08]],[.618,-.138,1.044])>6.
    class Attribute:
        def __init__(self,value): self.value=value
        def Get(self): return self.value
        def Set(self,value): self.value=value;return True
    row=configure_contact_report(Attribute(1.0),"block")
    assert row==dict(body="block",before=1.,after=0.)
    class BrokenAttribute(Attribute):
        def Set(self,value): return True
    try:
        configure_contact_report(BrokenAttribute(1.),"block")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Unchanged report-threshold readback was accepted")
    actor.sleep_threshold=.005  # Simulate EntityPrim._initialize's overwrite.
    awake=configure_awake_policy(actor)
    assert awake["after_initialization_before_custom_policy"]==.005
    assert awake["after_custom_policy"]==0.0 and actor.sleep_threshold==0.0
    assert actor.calls[-1]=="wake"
    print("DYNAMIC_PUSH_SELF_TEST_PASS (CPU predicates, post-init awake policy, report-filter readback and interface mocks only)")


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



def require_kinematic_update(sim):
    view = getattr(sim, "_physics_sim_view", None)
    update = getattr(view, "update_articulations_kinematic", None)
    if not callable(update):
        raise RuntimeError(
            "KINEMATIC_REFRESH_UNSUPPORTED: installed Isaac/OmniPhysics lacks "
            "SimulationView.update_articulations_kinematic(); candidate not tested. "
            "No fallback physics step is inserted. This is not a new P0 No-Go.")
    return update


def guarded_kinematic_refresh(sim, controller_state, generalized_state, synchronize, invalidate):
    update = require_kinematic_update(sim)
    synchronize()
    before_time = float(sim.current_time)
    before_index = getattr(sim, "current_time_step_index", None)
    before_memory = copy.deepcopy(controller_state())
    before_generalized = copy.deepcopy(generalized_state())
    result = update()
    if result is False:
        raise RuntimeError("Kinematic update API reported failure")
    synchronize()
    invalidate()
    after_time = float(sim.current_time)
    after_index = getattr(sim, "current_time_step_index", None)
    memory_delta = tree_difference(before_memory, controller_state())
    generalized_delta = tree_difference(before_generalized, generalized_state())
    if after_time != before_time or after_index != before_index:
        raise RuntimeError("Kinematic-only refresh advanced simulation time/frame; candidate rejected")
    if memory_delta != 0.0 or generalized_delta != 0.0:
        raise RuntimeError("Kinematic-only refresh changed controller memory, joint state or held motor command; candidate rejected")
    return dict(api="SimulationView.update_articulations_kinematic",
                simulation_time_before_s=before_time, simulation_time_after_s=after_time,
                frame_index_before=before_index, frame_index_after=after_index,
                controller_memory_delta=memory_delta, joint_and_motor_state_delta=generalized_delta,
                physics_step_inserted=False)


def kinematic_guard_self_test():
    class Sim:
        current_time = 1.25
        current_time_step_index = 25
    sim = Sim()
    class View:
        def update_articulations_kinematic(self):
            sim.called += 1
    sim._physics_sim_view = View()
    sim.called = 0
    memory = {"filter": [1.,2.], "goal": [3.]}
    state = {"joint_pos": [1.], "joint_vel": [.1], "held_motor": [2.]}
    invalidations = []
    def run():
        return guarded_kinematic_refresh(sim, lambda:memory, lambda:state,
                                         lambda:None, lambda:invalidations.append(True))
    record = run()
    assert sim.called == 1 and len(invalidations) == 1
    assert not record["physics_step_inserted"] and record["controller_memory_delta"] == 0
    class Advancing:
        def update_articulations_kinematic(self): sim.current_time += .05
    class AdvancesIndex:
        def update_articulations_kinematic(self): sim.current_time_step_index += 1
    class ChangesMemory:
        def update_articulations_kinematic(self): memory["goal"][0] += 1
    class ChangesMotor:
        def update_articulations_kinematic(self): state["held_motor"][0] += 1
    class Failure:
        def update_articulations_kinematic(self): return False
    for view in (Advancing(), AdvancesIndex(), ChangesMemory(), ChangesMotor(), Failure(), object()):
        sim._physics_sim_view = view
        try: run()
        except RuntimeError: pass
        else: raise AssertionError("Invalid refresh implementation accepted")
    print("KINEMATIC_GUARD_SELF_TEST_PASS (mocks only; no GPU/installed API proof)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output")
    parser.add_argument("--reference-run", type=Path, default=Path("outputs/p0_dynamic_push_run5"))
    parser.add_argument("--critical-index", type=int, choices=range(1,11), default=7)
    parser.add_argument("--selection-window-s", type=float, default=1.)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--amplitude", type=float, default=0.02)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--contact-gap", type=float, default=0.004,
                        help="Initial gripper-to-fixture AABB clearance in meters; setup only")
    parser.add_argument("--approach-max-steps", type=int, default=80)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        critical_helpers_self_test()
        kinematic_guard_self_test()
        return 0
    if args.repeats < 2 or args.steps < 5 or not (0 < args.amplitude <= 0.05):
        parser.error("Need >=2 repeats, >=5 steps and 0<amplitude<=0.05")
    if not (0.0005 <= args.contact_gap <= 0.02) or args.approach_max_steps < 12:
        parser.error("Need 0.0005<=contact-gap<=0.02 and approach-max-steps>=12")
    plan = make_plan(args.reference_run, args.selection_window_s)
    plan["restore_variant"] = "kinematic_refresh_candidate_v1"
    selected = plan["selected"][args.critical_index-1]
    if args.plan_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    if not args.output:
        parser.error("--output is required for simulation")
    if args.repeats != 5:
        parser.error("This P0 protocol requires exactly five loaded replays")
    args.amplitude = plan["source_amplitude"]
    # Preserve the source's absolute nominal ending time across checkpoints.
    args.steps = plan["source_rollout_sim_steps"] - selected["source_tick"] - 1
    if args.steps < 5:
        parser.error("Source has too little continuation after the selected checkpoint")
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "report.json"
    if report_path.exists():
        raise RuntimeError("Output already exists; choose a fresh --output")
    report = dict(status="starting", gpu_requested=args.gpu, state_tensor_device="cpu",
                  gpu_dynamics_requested=True, repeats=args.repeats, steps=args.steps,
                  normalized_translation_command=args.amplitude, robot="Fetch", fixed_base=True,
                  action_semantics="normalized end-effector pose increments plus other robot controller inputs",
                  scope="one moving-block tabletop pushing checkpoint; task/drop consistency screening, no PNR boundary",
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  limitations=["One scripted tabletop task and checkpoint; no PNR boundary or recovery-library sensitivity evaluation",
                               "Stored simulator time is not assumed restored; relative ticks used",
                               "Only goals/filter state exposed by controller dump_state are audited",
                               "No PID integral is tested; memory here is the IK smoothing filter",
                               "No policy network, task wrapper or cross-process restore is tested"])
    report["scope"] = "One selected critical tabletop pre-drop snapshot, restored five times; not full P0"
    report["critical_selection_plan"] = plan
    report["critical_index"] = args.critical_index
    report["restore_variant"] = "kinematic_refresh_candidate_v1"
    report["ancestor_worker37_sha256"] = "b5fdb4b5140afe5a539b65ef298f965e99b6c43b10da2c480a98a49ac074e29a"
    report["kinematic_refresh_audit"] = []
    report["candidate_status"] = "Unvalidated repair candidate; original failed baseline remains unchanged"
    write_critical_json(out/"critical_plan.json", plan)

    def save_report():
        tmp = report_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=2))
        tmp.replace(report_path)
        if report["status"] in ["setup_error", "execution_error"]:
            compact={k:report[k] for k in ["status","scope","error","traceback","fixture_setup",
                                         "contact_setup_steps","checkpoint_contact","task_definition","reference_task_outcome","last_block_setup_state","initial_block_support_contact_count","placement_sync","settling_final_state","contact_reporting_config"] if k in report}
            if "fixture_setup" in compact:
                compact["fixture_setup"]={k:v for k,v in compact["fixture_setup"].items() if k!="initial_link_clearances"}
            (out/"dynamic_push_summary.json").write_text(json.dumps(compact,indent=2))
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
        fixture = PrimitiveObject(name="pilot_push_block", primitive_type="Cube", scale=[0.06,0.03,0.08],
                                  fixed_base=False, kinematic_only=False,
                                  rgba=(0.9,0.15,0.1,1.),abilities={},include_default_states=False)
        support = PrimitiveObject(name="pilot_push_support", primitive_type="Cube", scale=[0.09,0.14,0.02],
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
        # Explicit low-friction physics material, separate from visual materials.
        material=UsdShade.Material.Define(og.sim.stage,"/World/pilot_push_physics_material")
        physics_material=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics_material.CreateStaticFrictionAttr().Set(0.15)
        physics_material.CreateDynamicFrictionAttr().Set(0.10)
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
        # Stop early if the pinned runtime cannot provide the proposed API.
        # No warm-up or render fallback is allowed to change the experiment.
        require_kinematic_update(og.sim)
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

        def sync_kinematics(phase):
            def generalized():
                return dict(joint_pos=native(robot.get_joint_positions()),
                            joint_vel=native(robot.get_joint_velocities()),
                            held_motor=native(read_actuator_state(robot._articulation_view)))
            def invalidate():
                PoseAPI.invalidate()
                ControllableObjectViewAPI.clear()
            audit = guarded_kinematic_refresh(
                og.sim, controllers_state, generalized, sync, invalidate)
            audit["phase"] = phase
            report["kinematic_refresh_audit"].append(audit)
            save_report()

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
        report["fixture_setup"]=dict(type="dynamic block on fixed support",block_dimensions_m=[0.06,0.03,0.08],
            support_dimensions_m=[0.09,0.14,0.02],block_mass_kg=float(fixture.root_link.mass),
            friction=dict(static=0.15,dynamic=0.10,restitution=0.),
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
        task=dict(initial_block_x_m=initial_x,goal_x_min_m=initial_x+0.010,goal_x_max_m=initial_x+0.020,
                  goal_y_min_m=initial_y-0.020,goal_y_max_m=initial_y+0.020,
                  support_top_m=support_top,table_edge_x_m=table_edge,block_height_m=0.08,
                  drop_center_z_below_m=support_top-0.03,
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
        if any(c["count"] or c["unwanted_count"] for c in initial_checks) or not support_contacts or abs(float(bp[0])-initial_x)>0.002:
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
            block_x=float(fixture.get_position_orientation()[0][0])
            if tick>=12 and consecutive>=3 and task["goal_x_min_m"]+0.002<=block_x<=task["goal_x_max_m"] and float(fixture.get_linear_velocity()[0])>0.001:
                break
        (out/"contact_setup_trace.json").write_text(json.dumps(setup_trace,indent=2))
        report["contact_setup_steps"]=len(setup_trace)
        report["checkpoint_contact"]=setup_trace[-1]["contact"]
        checkpoint_x=float(fixture.get_position_orientation()[0][0])
        report["last_block_setup_state"]=dict(position=native(fixture.get_position_orientation()[0]),velocity=native(fixture.get_linear_velocity()))
        if consecutive<3 or not (task["goal_x_min_m"]+0.002<=checkpoint_x<=task["goal_x_max_m"]) or float(fixture.get_linear_velocity()[0])<=0.001:
            report["status"]="setup_error"
            report["error"]="No moving contact checkpoint inside the task goal zone; replay not evaluated"
            save_report()
            print("CONTACT_SETUP_ERROR: inspect report.json and contact_setup_trace.json",flush=True)
            return 3
        print(f"[CONTACT] checkpoint after {len(setup_trace)} setup steps: {report['checkpoint_contact']}",flush=True)

        # Reconstruct the ORIGINAL nominal prefix, before saving the new snapshot.
        # Source tick 1 held the saved goal; ticks 2+ applied the positive command.
        # No state setters, reinitialization or recovery action are used here.
        if abs(float(og.sim.get_sim_step_dt()) - plan["sim_step_s"]) > 1e-12:
            raise RuntimeError("Source/control timesteps differ; cannot reconstruct checkpoint")
        critical_prefix = [state()]
        for tick in range(selected["source_tick"]):
            if tick > 0:
                robot.apply_action(positive.clone())
            og.sim.step()
            critical_prefix.append(state())
        write_critical_json(out/"critical_prefix_trace.json", dict(states=critical_prefix))
        observation = checkpoint_observation(critical_prefix[-1], task)
        source_states = read_critical_json(args.reference_run/"reference.json")["states"]
        report["critical_qualification"] = dict(
            index=args.critical_index, source_tick=selected["source_tick"],
            planned_drop_lead_s=selected["expected_drop_lead_s"],
            snapshot_observation=observation,
            prefix_vs_source_errors=eef_errors(source_states[:selected["source_tick"]+1], critical_prefix),
            critical_clip_confirmed=False,
            continuation_schedule="One saved-goal step, then positive push commands; identical in reference and five loads",
            note="Prefix constructs the snapshot only. The subsequent five trials each load that snapshot.")
        report["checkpoint_contact"] = critical_prefix[-1]["contact"]
        save_report()
        if not observation["candidate_before_drop"]:
            report.update(status="setup_error", error="Selected state is not a supported moving near-edge pre-drop state")
            save_report()
            return 3
        print(f"[CRITICAL] selected {args.critical_index}/10, source tick {selected['source_tick']}: {observation}", flush=True)

        before_snapshot_sync = state()
        sync_kinematics("before_snapshot_and_uninterrupted_reference")
        after_snapshot_sync = state()
        report["snapshot_refresh_pose_difference"] = eef_errors([before_snapshot_sync], [after_snapshot_sync])
        report["critical_qualification"]["snapshot_observation"] = checkpoint_observation(after_snapshot_sync, task)
        if not report["critical_qualification"]["snapshot_observation"]["candidate_before_drop"]:
            raise RuntimeError("Critical qualification lost after kinematic refresh; do not count this clip")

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
            sync_kinematics("after_scene_load_before_motor_restore")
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
        report["reference_contact_frames"]=sum(t["contact"]["count"]>0 for t in reference[1:])
        report["contact_initial_sample_note"]=(
            "Contact metadata at restored sample zero may be stale. Contact coverage/timelines use samples 1+ only.")
        if report["reference_contact_frames"]==0:
            report["status"]="setup_error"
            report["error"]="Reference lost all measured contact; this is not a valid contact replay test"
            save_report(); return 3
        report["reference_task_outcome"]=task_outcome(reference,task)
        if report["reference_task_outcome"]["drop_tick"] is None:
            report.update(status="setup_error",error="Nominal rollout did not drop within horizon; hazard scenario not established")
            save_report();return 3
        actual_lead = report["reference_task_outcome"]["drop_tick"] * float(og.sim.get_sim_step_dt())
        qualification = report["critical_qualification"]
        qualification["actual_reference_drop_lead_s"] = actual_lead
        qualification["critical_clip_confirmed"] = 0 < actual_lead <= args.selection_window_s + plan["sim_step_s"] + 1e-9
        qualification["selection_time_tolerance_s"] = plan["sim_step_s"]
        save_report()
        if not qualification["critical_clip_confirmed"]:
            report.update(status="setup_error", error="Current nominal continuation did not confirm drop in the declared selection window")
            save_report()
            return 3
        report["reference_rollout_wall_s"] = reference_wall
        report["physics_control_samples_per_rollout"] = len(reference_control)
        # Use the actuator-augmented restore already validated in free space.
        # No additional native-restore probe is required in this new fixture.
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

        # Audit loaded repeats BEFORE the alternate-action engineering probe.
        # Its legacy screening outcome does not replace the proposal metrics.
        critical_summary = summarize_critical(
            plan, args.critical_index, report["critical_qualification"], report,
            reference, replay_traces, [task_outcome(t, task) for t in replay_traces])
        critical_summary["restore_variant"] = report["restore_variant"]
        critical_summary["kinematic_refresh_audit"] = copy.deepcopy(report["kinematic_refresh_audit"])
        critical_summary["candidate_fix_confirmed"] = False
        critical_summary["candidate_note"] = "One clip probe only; a pass requires full same-plan regression before P0 regrading"
        report["critical_clip_summary"] = critical_summary
        write_critical_json(out/"critical_clip_summary.json", critical_summary)
        save_report()
        print("[CRITICAL] " + json.dumps(critical_summary, ensure_ascii=False), flush=True)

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
        fixture_ok=all(d["fixture_position_m"]<limits["position_m"] and
                       d["fixture_orientation_rad"]<limits["orientation_rad"] and
                       d["fixture_linear_velocity_m_s"]<limits["linear_velocity_m_s"] and
                       d["support_position_m"]<limits["position_m"] and
                       d["support_orientation_rad"]<limits["orientation_rad"]
                       for d in [worst,pairwise]+[r["immediate_errors"] for r in report["replays"]]
                       +[branch_restore["immediate_errors"]])
        replay_contact_frames=[sum(t["contact"]["count"]>0 for t in trace[1:]) for trace in replay_traces]
        contact_coverage_ok=all(n>0 for n in replay_contact_frames)
        retreat_released=alternate[-1]["contact"]["count"]==0
        unwanted_contact_free=all(t["contact"]["unwanted_impulse_norm_sum_Ns"]<=1e-10
                                  for trace in [reference,alternate]+replay_traces for t in trace[1:])
        report["non_gripper_contact_free_pass"]=unwanted_contact_free
        report["fixture_state_pass"]=fixture_ok
        report["contact_coverage_pass"]=contact_coverage_ok
        report["retreat_release_pass"]=retreat_released
        if not (fixture_ok and contact_coverage_ok and retreat_released and unwanted_contact_free):
            report["status"]="screening_fail"
        replay_outcomes=[task_outcome(trace,task) for trace in replay_traces]
        reference_outcome=report["reference_task_outcome"]
        alternate_outcome=task_outcome(alternate,task)
        event_errors=[None if row["drop_tick"] is None else abs(row["drop_tick"]-reference_outcome["drop_tick"])
                      for row in replay_outcomes]
        events_ok=all(value is not None and value<=1 for value in event_errors)
        report["drop_event_consistency_pass"]=events_ok
        report["drop_event_tolerance_control_ticks"]=1
        if not events_ok: report["status"]="screening_fail"
        physical_protocol_ok=physical_ok and arm_ok and memory_ok and motor_ok and fixture_ok and contact_coverage_ok and branch_ok and retreat_released and unwanted_contact_free and events_ok
        report["physical_task_protocol_pass"]=physical_protocol_ok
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
        summary=dict(status=report["status"],
            scope="One moving-block task checkpoint; not ten independent clips or a PNR boundary",
            physical_task_protocol_pass=physical_protocol_ok,
            extra_first_output_pass=first_output_ok,
            physical_replay_pass=physical_ok,block_and_support_replay_pass=fixture_ok,
            controller_memory_pass=memory_ok,actuator_state_restore_pass=motor_ok,
            contact_coverage_pass=contact_coverage_ok,non_gripper_contact_free_pass=unwanted_contact_free,
            action_branch_pass=branch_ok,retreat_release_pass=retreat_released,
            drop_event_consistency_pass=events_ok,
            contact_reporting_config=report["contact_reporting_config"],
            placement_sync=report["placement_sync"],settling_final_state=report["settling_final_state"],
            task_definition=task,reference_outcome=reference_outcome,replay_outcomes=replay_outcomes,
            alternate_outcome=alternate_outcome,drop_tick_errors=event_errors,
            max_physical_errors=worst,max_pairwise_errors=pairwise,
            max_first_output_error=max(r["first_physics_output_max_abs_error"] for r in report["replays"]),
            checkpoint_contact=report["checkpoint_contact"],approach_setup_steps=report["contact_setup_steps"],
            branch_endpoint_separation_m=branch_separation,
            physical_limits=limits,extra_limits=extra_limits,
            caution="Safe/completed are operational finite-horizon predicates for this one scripted task. One early withdrawal is not a recovery library or PNR annotation.")
        (out/"dynamic_push_summary.json").write_text(json.dumps(summary,indent=2))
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
