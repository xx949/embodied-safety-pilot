#!/usr/bin/env python3
"""Single-parameter release-gate worker, OmniGibson 1.1.1; final task predicate unchanged.

CPU self-tests cover comparison logic only. The GPU experiment must run on the
target server. Uses a fixed robot base, a physical gripper pushing a dynamic block on a short support, and
an IK controller with explicit moving-average memory. This is not a PNR annotation; physical grasping must be validated on the server.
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
import subprocess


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


# CPU-only geometry and state machine. All object motion is produced by robot actions.
def vecnorm(v):
    return math.sqrt(sum(float(x)*float(x) for x in v))


def difference(a,b):
    return [float(x)-float(y) for x,y in zip(a,b)]


def quaternion_product(a,b):
    x,y,z,w=a;X,Y,Z,W=b
    return [w*X+x*W+y*Z-z*Y,w*Y-x*Z+y*W+z*X,w*Z+x*Y-y*X+z*W,w*W-x*X-y*Y-z*Z]


def quat_rotation(q):
    x,y,z,w=q;n=sum(v*v for v in q)
    if n<=0: raise ValueError('Zero quaternion')
    return [[1-2*(y*y+z*z)/n,2*(x*y-z*w)/n,2*(x*z+y*w)/n],
            [2*(x*y+z*w)/n,1-2*(x*x+z*z)/n,2*(y*z-x*w)/n],
            [2*(x*z-y*w)/n,2*(y*z+x*w)/n,1-2*(x*x+y*y)/n]]


def orientation_delta(target,current):
    n=sum(v*v for v in current)
    error=quaternion_product(target,[-current[0]/n,-current[1]/n,-current[2]/n,current[3]/n])
    if error[3]<0: error=[-v for v in error]
    v=vecnorm(error[:3])
    if v<1e-12: return [0.,0.,0.]
    angle=2*math.atan2(v,error[3]);return [angle*x/v for x in error[:3]]


def to_robot_frame(vector,base_quat):
    rotation=quat_rotation(base_quat)
    return [sum(rotation[j][i]*vector[j] for j in range(3)) for i in range(3)]


def normalize_delta(delta,output_limits,input_limits):
    low,high=output_limits;inlow,inhigh=input_limits
    result=[]
    for x,a,b,c,d in zip(delta,low,high,inlow,inhigh):
        if b<=a or d<=c: raise ValueError('Invalid IK command limits')
        result.append(max(c,min(d,c+(x-a)*(d-c)/(b-a))))
    return result


class PhysicalRegraspPolicy:
    """Oracle state-feedback physical regrasp; finite deadline, no body pose writes."""
    def __init__(self,observation,task,dt):
        self.task=task;self.dt=dt;self.phase='lift_clear';self.age=0;self.stable=0
        self.events=[];self.failure=None;self.bilateral_streak=0;self.max_bilateral_streak=0
        self.grasp_confirmed=False;self.lift_confirmed=False;self.release_confirmed=False
        self.return_motion_confirmed=False;self.max_lift_m=0.;self.min_carry_x=None
        self.max_unwanted_impulse_Ns=0.;self.initial=copy.deepcopy(observation)
        center=observation['grip_center'];block=observation['block_pose'];boxes=observation['finger_bounds']
        centers=[[(lo[i]+hi[i])/2 for i in range(3)] for lo,hi in boxes]
        axis=difference(centers[0],centers[1]);axis_length=vecnorm(axis)
        if axis_length<=0 or abs(axis[0])/axis_length<.9:
            raise ValueError('Current hand opening axis is not approximately world X; this policy is not applicable')
        if quat_rotation(observation['eef_quat'])[2][0]>-.9:
            raise ValueError('Current gripper approach axis is not sufficiently downward')
        left,right=sorted(boxes,key=lambda box:(box[0][0]+box[1][0])/2)
        gap=right[0][0]-left[1][0]
        block_width=observation['block_bounds'][1][0]-observation['block_bounds'][0][0]
        if gap<block_width+.004:
            raise ValueError('Open finger inner gap has insufficient clearance for the block')
        min_finger_offset=min(box[0][2] for box in boxes)-center[2]
        palm_low_offset=observation['palm_bounds'][0][2]-center[2]
        block_top=observation['block_bounds'][1][2]
        self.hover_z=block_top+.015-min_finger_offset
        self.grasp_z=max(block[2],task['support_top_m']+.006-min_finger_offset,
                         block_top+.006-palm_low_offset)
        if self.grasp_z+min_finger_offset>block_top-.012:
            raise ValueError('No vertical interval with finger overlap and palm/table clearance')
        self.target=[center[0],center[1],self.hover_z]
        self.target_quat=observation['eef_quat'][:]
        self.home=[(task['goal_x_min_m']+task['goal_x_max_m'])/2,
                   (task['goal_y_min_m']+task['goal_y_max_m'])/2]
        self.open_joint_sum=sum(observation['gripper_joint_pos'])
        self.geometry=dict(open_inner_gap_m=gap,block_projected_width_m=block_width,
            min_finger_offset_z_m=min_finger_offset,palm_low_offset_z_m=palm_low_offset,
            hover_center_z_m=self.hover_z,grasp_center_z_m=self.grasp_z,
            target_block_xy_m=self.home,downward_axis=quat_rotation(observation['eef_quat'])[2][0])
        self.phase_limits={'lift_clear':28,'align_above':28,'descend':24,'close':16,
                           'lift_grasp':20,'carry_home':24,'lower':24,'open':16,'clear_hand':24}

    def transition(self,phase,obs,tick):
        self.events.append(dict(tick=tick,from_phase=self.phase,to_phase=phase))
        self.phase=phase;self.age=0;self.stable=0
        center=obs['grip_center'];block=obs['block_pose']
        if phase=='align_above': self.target=[block[0],block[1],self.hover_z]
        elif phase=='descend': self.target=[block[0],block[1],self.grasp_z]
        elif phase=='close': self.target=center[:];self.close_start_block=block[:3]
        elif phase=='lift_grasp':
            self.grasp_confirmed=True;self.lift_start_block=block[:3]
            self.target=[center[0],center[1],center[2]+.025];self.lift_center_z=self.target[2]
        elif phase=='carry_home': self.target=[center[0],center[1],self.lift_center_z]
        elif phase=='lower': self.target=center[:]
        elif phase=='open': self.target=center[:]
        elif phase in ['clear_hand','abort_raise']: self.target=[center[0],center[1],self.hover_z]
        elif phase=='done': self.target=center[:]

    def abort(self,reason,obs,tick):
        if self.failure is None:
            self.failure=reason;self.transition('abort_raise',obs,tick)

    def command(self,obs,tick):
        self.age+=1;phase=self.phase;center=obs['grip_center'];block=obs['block_pose']
        self.max_unwanted_impulse_Ns=max(self.max_unwanted_impulse_Ns,obs['unwanted_impulse_Ns'])
        if phase not in ['abort_raise','done']:
            if obs['unwanted_impulse_Ns']>1e-5:
                self.abort('loaded non-gripper or robot-support collision observed',obs,tick)
            elif block[2]<self.task['drop_center_z_below_m']:
                self.abort('block dropped',obs,tick)
            elif self.age>self.phase_limits[phase]:
                self.abort('phase timeout: '+phase,obs,tick)
        phase=self.phase
        if phase in ['align_above','descend']:
            self.target[:2]=block[:2]
        elif phase=='carry_home':
            self.target=[center[0]+self.home[0]-block[0],center[1]+self.home[1]-block[1],self.lift_center_z]
        elif phase=='lower':
            wanted_z=self.task['support_top_m']+self.task['block_height_m']/2
            self.target=[center[0]+self.home[0]-block[0],center[1]+self.home[1]-block[1],
                         center[2]+wanted_z-block[2]]
        closed=phase in ['close','lift_grasp','carry_home','lower'] or (phase=='abort_raise' and self.grasp_confirmed)
        executing_target=self.target[:]
        error=difference(self.target,center)
        delta=[2.0*v for v in error];length=vecnorm(delta)
        if length>.06: delta=[v*.06/length for v in delta]
        rotation=[.6*v for v in orientation_delta(self.target_quat,obs['eef_quat'])]
        angle=vecnorm(rotation)
        if angle>.06: rotation=[v*.06/angle for v in rotation]
        reached=vecnorm(error)<.003
        condition=False;next_phase=None
        if phase in ['lift_clear','align_above','descend','clear_hand']:
            condition=reached
            next_phase={'lift_clear':'align_above','align_above':'descend','descend':'close','clear_hand':'done'}[phase]
        elif phase=='close':
            loaded_both=all(v>1e-7 for v in obs['finger_block_impulses_Ns'])
            narrowed=self.open_joint_sum-sum(obs['gripper_joint_pos'])>.005
            self.bilateral_streak=self.bilateral_streak+1 if loaded_both and narrowed else 0
            self.max_bilateral_streak=max(self.max_bilateral_streak,self.bilateral_streak)
            condition=self.bilateral_streak>=3;next_phase='lift_grasp'
        elif phase=='lift_grasp':
            self.max_lift_m=max(self.max_lift_m,block[2]-self.lift_start_block[2])
            condition=reached and block[2]-self.lift_start_block[2]>=.012
            if condition:self.lift_confirmed=True
            next_phase='carry_home'
        elif phase=='carry_home':
            self.min_carry_x=block[0] if self.min_carry_x is None else min(self.min_carry_x,block[0])
            moved_back=self.lift_start_block[0]-block[0]>=.004
            if moved_back:self.return_motion_confirmed=True
            condition=vecnorm(difference(self.home,block[:2]))<.0015 and abs(center[2]-self.lift_center_z)<.003 and moved_back
            next_phase='lower'
        elif phase=='lower':
            wanted_z=self.task['support_top_m']+self.task['block_height_m']/2
            condition=obs['support_contact_count']>0 and abs(block[2]-wanted_z)<.003 and vecnorm(obs['block_velocity'][:3])<.02
            next_phase='open'
        elif phase=='open':
            condition=sum(obs['gripper_joint_pos'])>=self.open_joint_sum-.005
            if condition:self.release_confirmed=True
            next_phase='clear_hand'
        self.stable=self.stable+1 if condition else 0
        # Three consecutive loaded samples already checked in close; other phase
        # predicates require two sampled observations. At most one transition/tick.
        if next_phase and ((phase=='close' and condition) or self.stable>=2):
            self.transition(next_phase,obs,tick)
        return dict(phase_executing=phase,next_phase=self.phase,translation_world_m=delta,
                    orientation_world_axisangle=rotation,gripper=-1. if closed else 1.,target_grip_center_m=executing_target,
                    failure=self.failure)

    def summary(self):
        return dict(final_phase=self.phase,failure=self.failure,grasp_confirmed=self.grasp_confirmed,
            max_bilateral_loaded_samples=self.max_bilateral_streak,lift_confirmed=self.lift_confirmed,
            max_lift_m=self.max_lift_m,return_motion_confirmed=self.return_motion_confirmed,
            release_confirmed=self.release_confirmed,max_unwanted_impulse_Ns=self.max_unwanted_impulse_Ns,
            sequence_finished=self.phase=='done' and self.failure is None,geometry=self.geometry,events=self.events)




def action_kind(destination_tick,intervention_tick):
    if destination_tick<1: raise ValueError("Destination tick must be positive")
    if destination_tick-1>=intervention_tick: return "retreat"
    return "held" if destination_tick==1 else "nominal"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output", default="outputs/p0_fresh_prefix_worker")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--intervention-tick", type=int, required=True)
    parser.add_argument("--amplitude", type=float, default=0.02)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--contact-gap", type=float, default=0.004,
                        help="Initial gripper-to-fixture AABB clearance in meters; setup only")
    parser.add_argument("--approach-max-steps", type=int, default=80)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not 0 <= args.intervention_tick <= args.steps:
        parser.error("Intervention must precede the fixed evaluation deadline")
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
                  scope="one physical regrasp/return functionality probe using prefix reexecution; no load_state or PNR annotation",
                  recovery_strategy="physical_regrasp_and_return_v2_lower02",
                  release_gate_probe=dict(parameter="lower_transition_max_speed_m_s",old_value=0.01,new_value=0.02,
                                          final_task_max_speed_m_s=0.005,lower_phase_limit_ticks=24),
                  intervention_tick=args.intervention_tick,
                  horizon_protocol=f"New budget protocol: checkpoint-relative deadline tick{args.steps+1}; intervention tick{args.intervention_tick}; {args.steps+1-args.intervention_tick} post-intervention steps",
                  fresh_process_pid=os.getpid(),host=os.uname().nodename,seed=42,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  limitations=["One scripted tabletop task and checkpoint; no PNR boundary or recovery-library sensitivity evaluation",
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
        report["post_intervention_budget_s"] = (args.steps+1-args.intervention_tick)*og.sim.get_sim_step_dt()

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

        def observe_hand(row):
            finger_bounds=[[native(v) for v in finger.aabb] for finger in robot.finger_links[arm]]
            centers=[[(lo[i]+hi[i])/2 for i in range(3)] for lo,hi in finger_bounds]
            center=[sum(c[i] for c in centers)/len(centers) for i in range(3)]
            finger_paths=[finger.prim_path for finger in robot.finger_links[arm]]
            impulses=[sum(pair["impulse_norm_Ns"] for pair in row["contact"]["pairs"]
                          if pair["query_link"]==path) for path in finger_paths]
            return dict(grip_center=center,eef_quat=row["eef"][3:7],
                block_pose=row["fixture_pose"],block_velocity=row["fixture_velocity"],
                block_bounds=[native(v) for v in fixture.root_link.aabb],
                finger_bounds=finger_bounds,finger_paths=finger_paths,
                palm_bounds=[native(v) for v in robot.eef_links[arm].aabb],
                gripper_joint_pos=native(robot.get_joint_positions()[robot.gripper_control_idx[arm]]),
                finger_block_impulses_Ns=impulses,support_contact_count=row["block_support_contact_count"],
                unwanted_impulse_Ns=row["contact"]["unwanted_impulse_norm_sum_Ns"])

        def recovery_action(request):
            base_quat=native(robot.get_position_orientation()[1])
            translation=to_robot_frame(request["translation_world_m"],base_quat)
            rotation=to_robot_frame(request["orientation_world_axisangle"],base_quat)
            arm_command=normalize_delta(translation+rotation,native(controller._command_output_limits),
                                        native(controller._command_input_limits))
            action=zero.clone()
            action[indices]=th.tensor(arm_command,dtype=action.dtype,device=action.device)
            gripper_indices=robot.controller_action_idx[f"gripper_{arm}"]
            if len(gripper_indices)!=1:raise RuntimeError("Expected one binary gripper command")
            action[gripper_indices]=request["gripper"]
            if not bool(th.isfinite(action).all()) or float(th.max(th.abs(action)))>1.00001:
                raise RuntimeError("Recovery command is non-finite or outside normalized action bounds")
            return action

        def rollout(name, actions):
            control_samples.clear()
            diagnostic_samples.clear()
            sync(); t = time.perf_counter()
            trajectory = [state()]
            executed=[];telemetry=[];policy=None
            report["recovery_interface"]=dict(grasping_mode=robot.grasping_mode,
                input_limits=native(controller._command_input_limits),output_limits=native(controller._command_output_limits),
                max_translation_request_norm_m=.06,max_orientation_request_rad=.06,
                gripper_action_indices=native(robot.controller_action_idx[f"gripper_{arm}"]),
                gripper_joint_dof_indices=native(robot.gripper_control_idx[arm]),
                feedback="Oracle simulator state at control ticks; no perception or inference latency modeled",
                contact_audit="Loaded contacts sampled at control ticks, not all physics substeps")
            if robot.grasping_mode!="physical":raise RuntimeError("Physical grasping required; no assisted constraints permitted")
            for tick in range(1,len(actions)+2):
                kind=action_kind(tick,args.intervention_tick)
                if kind=="retreat":
                    observation=observe_hand(trajectory[-1])
                    if policy is None:
                        report["recovery_geometry_at_intervention"]=copy.deepcopy(observation);save_report()
                        policy=PhysicalRegraspPolicy(observation,task,og.sim.get_sim_step_dt())
                    request=policy.command(observation,tick-1)
                    action=recovery_action(request);robot.apply_action(action)
                    telemetry.append(dict(tick_before_action=tick-1,observation=observation,request=request))
                    kind="physical_regrasp"
                    if len(telemetry)%10==1:
                        print(f"[REGRASP] tick {tick-1} phase={request['phase_executing']} failure={request['failure']}",flush=True)
                elif kind=="nominal":
                    action=actions[tick-2].clone();robot.apply_action(action)
                else:
                    action=None  # Same initial held-goal step as the validated reference.
                executed.append(dict(destination_tick=tick,kind=kind,action=native(action) if action is not None else None))
                og.sim.step();trajectory.append(state())
            (out/"executed_actions.json").write_text(json.dumps(executed,indent=2))
            (out/"regrasp_telemetry.json").write_text(json.dumps(telemetry,indent=2))
            report["physical_regrasp"]=policy.summary() if policy else dict(failure="No recovery commands executed")
            if policy and policy.phase not in ["done","abort_raise"]:
                report["physical_regrasp"]["budget_exhausted"]=True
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
        report["reference_task_outcome"]=task_outcome(reference,task)
        report["reference_rollout_wall_s"] = reference_wall
        report["physics_control_samples_per_rollout"] = len(reference_control)
        report.update(status="counterfactual_complete",
                      diagnostic_notice="Fresh process executes nominal prefix then physical regrasp, with no checkpoint load; functionality only")
        save_report()
        (out/"worker_summary.json").write_text(json.dumps(dict(
            status=report["status"],pid=os.getpid(),outcome=report["reference_task_outcome"],
            contact_setup_steps=report["contact_setup_steps"]),indent=2))
        print("COUNTERFACTUAL_COMPLETE (not a P0 or PNR verdict)",flush=True)
        return 0
    except Exception as exc:
        report.update(status="execution_error", error=str(exc), traceback=traceback.format_exc())
        save_report(); traceback.print_exc()
        return 1
    finally:
        if og is not None and og.app is not None:
            print("[FETCH] Closing; verdict is saved in report.json", flush=True)
            og.shutdown()



COMPARISON_LIMITS=dict(position_m=.001,orientation_rad=.01,linear_velocity_m_s=.01,
    fixture_position_m=.001,fixture_orientation_rad=.01,fixture_linear_velocity_m_s=.01,
    support_position_m=.001,support_orientation_rad=.01,arm_joint_position_rad=.01)


def combine_errors(items):
    return {key:max(item[key] for item in items) for key in items[0]}


def within_limits(errors):
    return all(errors[key]<value for key,value in COMPARISON_LIMITS.items())


def pair_summary(a,b,drop_a,drop_b):
    if not a or len(a)!=len(b): raise ValueError("Unaligned fresh trajectory lengths")
    last_prefix=min(drop_a,drop_b)-1
    if last_prefix<0: raise ValueError("No valid pre-drop comparison prefix")
    return dict(initial=eef_errors(a[:1],b[:1]),full=eef_errors(a,b),
                before_any_drop=eef_errors(a[:last_prefix+1],b[:last_prefix+1]),
                prefix_end_tick=last_prefix)


def policy_fingerprint(path):
    import ast
    names={'PhysicalRegraspPolicy','vecnorm','difference','quaternion_product','quat_rotation','orientation_delta',
           'to_robot_frame','normalize_delta','observe_hand','recovery_action','rollout'}
    tree=ast.parse(Path(path).read_text())
    items={node.name:ast.dump(node,include_attributes=False) for node in ast.walk(tree)
           if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in names}
    if set(items)!=names:raise ValueError('Incomplete policy fingerprint')
    return hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest()


def comparable_task(a,b):
    if set(a)!=set(b):return False
    # Only this explicitly reported horizon field may differ. All spatial,
    # safety, speed and support criteria stay fixed.
    return all(a[k]==b[k] for k in a if k!='evaluation_horizon_s')


def complete_functionality(report):
    m=report['physical_regrasp']
    return (all(m.get(k,False) for k in ['grasp_confirmed','lift_confirmed','return_motion_confirmed','release_confirmed','sequence_finished'])
        and m.get('max_bilateral_loaded_samples',0)>=3 and m.get('max_lift_m',0)>=.012
        and m.get('max_unwanted_impulse_Ns',float('inf'))<=1e-5
        and report['recovery_interface']['grasping_mode']=='physical')


def geometry_guard_audit(scan):
    g=scan.get('geometry');result=dict(scan_status=scan.get('status'),failed_tick=scan.get('failed_tick'),error=scan.get('error'),
        interpretation='Last scan point remains unevaluated; geometry guard is not a universal impossibility proof')
    if g and 'finger_bounds' in g and 'block_bounds' in g:
        left,right=sorted(g['finger_bounds'],key=lambda box:(box[0][0]+box[1][0])/2)
        gap=right[0][0]-left[1][0];width=g['block_bounds'][1][0]-g['block_bounds'][0][0]
        result.update(open_gap_m=gap,current_block_world_x_projection_m=width,required_extra_clearance_m=.004,
            available_minus_required_m=gap-width-.004,block_pose=g.get('block_pose'))
    return result


def driver_self_test():
    assert policy_fingerprint(Path(__file__).with_name('18_physical_regrasp_probe.py'))==policy_fingerprint(__file__)
    assert comparable_task({'evaluation_horizon_s':6.05,'goal':1},{'evaluation_horizon_s':7.05,'goal':1})
    assert not comparable_task({'evaluation_horizon_s':6.05,'goal':1},{'evaluation_horizon_s':7.05,'goal':2})
    for tick in [40,70]:
        steps=tick+101-1
        assert steps+1-tick==101
    print('BUDGET_PROTOCOL_SELF_TEST_PASS: identical policy fingerprint, only horizon metadata differs; no GPU run')


def driver_main():
    parser=argparse.ArgumentParser(description="Two controlled probes: same regrasp policy, fixed 5.05s after intervention")
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--baseline',default='outputs/p0_fresh_prefix_run1/fresh_01')
    parser.add_argument('--old-scan',default='outputs/p1_two_policy_run1')
    parser.add_argument('--original-worker',default=str(Path(__file__).with_name('18_physical_regrasp_probe.py')))
    parser.add_argument('--output',default='outputs/p1_budget_probe_run1')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:driver_self_test();return 0
    source=Path(args.original_worker).resolve()
    if policy_fingerprint(source)!=policy_fingerprint(__file__):raise ValueError('Physical recovery policy changed; this would confound a budget-only comparison')
    source_sha=hashlib.sha256(source.read_bytes()).hexdigest()
    baseline_path=Path(args.baseline).resolve();br=json.loads((baseline_path/'report.json').read_text());reference=json.loads((baseline_path/'reference.json').read_text())
    if br['status']!='fresh_reference_complete' or br['steps']!=120 or br['gpu_requested']!=args.gpu:raise ValueError('Invalid script14 baseline/GPU')
    if br['timesteps_s']['sim_step']!=.05 or abs(br['timesteps_s']['physics']-1/120)>1e-12:raise ValueError('Expected original 20Hz/120Hz')
    old_path=Path(args.old_scan).resolve();old=json.loads((old_path/'library_summary.json').read_text())
    indexed={r['tick']:r for r in old['rows']}
    for tick in [40,70]:
        if tick not in indexed or indexed[tick].get('regrasp_source_directory') is None:raise ValueError('Missing old comparison at '+str(tick))
    root=Path(args.output).resolve()
    if root.exists() and any(root.iterdir()):raise RuntimeError('Choose a new empty output directory')
    root.mkdir(parents=True,exist_ok=True);path=root/'budget_summary.json'
    summary=dict(status='running',scope='Two controlled budget-sensitivity probes, prospectively changed evaluation horizon',
        protocol_change='Old fixed checkpoint deadline6.05s versus new fixed post-intervention recovery window5.05s; old results unchanged',
        original_policy_fingerprint=policy_fingerprint(source),planned_ticks=[40,70],recovery_steps=101,recovery_duration_s=5.05,
        original_scan=geometry_guard_audit(old),rows=[],
        notice='Spatial/safety/completion predicates and policy unchanged; no q, unique PNR or full Pilot completion inferred. Old tick95 is still unevaluated.')
    def save():
        temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(summary,indent=2));temp.replace(path)
        brief=dict(status=summary['status'],protocol_change=summary['protocol_change'],original_scan=summary['original_scan'],
            completed_points=len(summary['rows']),points=[{k:r[k] for k in [
                'intervention_tick','intervention_time_s','old_remaining_time_s','new_remaining_time_s','new_deadline_from_checkpoint_s',
                'prefix_validation_pass','overlapping_old_trajectory_match','old_task_success','new_task_success',
                'new_functionality_pass','new_phase','new_failure','new_budget_exhausted','extra_time_changes_this_task_outcome']} for r in summary['rows']],
            error=summary.get('error'),notice=summary['notice'])
        (root/'budget_brief.json').write_text(json.dumps(brief,indent=2))
    save()
    try:
        for itick in [40,70]:
            prior_row=indexed[itick];prior_folder=Path(prior_row['regrasp_source_directory'])
            prior=json.loads((prior_folder/'report.json').read_text());pt=json.loads((prior_folder/'reference.json').read_text())
            if prior['status']!='counterfactual_complete' or prior['script_sha256']!=source_sha or prior['intervention_tick']!=itick:
                raise ValueError('Old policy identity or timing mismatch')
            if prior['steps']!=120 or len(pt['states'])!=122 or len(pt['arm_control_outputs'])!=726:raise ValueError('Old comparison has wrong horizon/trace shape')
            total=itick+101;child=root/f'regrasp_H101_t{itick:03d}';log=root/f'regrasp_H101_t{itick:03d}.log'
            print(f'[BUDGET] Starting tick {itick}: old remaining {(121-itick)*.05:.2f}s, new remaining 5.05s',flush=True)
            command=[sys.executable,str(Path(__file__).resolve()),'--worker','--gpu',str(args.gpu),
                '--intervention-tick',str(itick),'--steps',str(total-1),'--output',str(child)]
            start=time.perf_counter()
            with log.open('w') as stream:process=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
            elapsed=time.perf_counter()-start;rp=child/'report.json';r=json.loads(rp.read_text()) if rp.exists() else {}
            if process.returncode!=0 or r.get('status')!='counterfactual_complete':
                summary.update(status='worker_error',failed_tick=itick,error=r.get('error','Worker incomplete'),geometry=r.get('recovery_geometry_at_intervention'),
                    last_log_lines=log.read_text(errors='replace').splitlines()[-15:]);save();return 1
            trace=json.loads((child/'reference.json').read_text())
            if len(trace['states'])!=total+1 or len(trace['arm_control_outputs'])!=total*6:raise ValueError('New trace has wrong recovery window')
            keys=['versions','timesteps_s','contact_setup_steps','seed','gpu_requested','gpu_dynamics_requested','normalized_translation_command']
            config=all(r[k]==prior[k]==br[k] for k in keys) and comparable_task(r['task_definition'],prior['task_definition']) and comparable_task(prior['task_definition'],br['task_definition'])
            config=config and r['fixture_setup']['selected_link']==prior['fixture_setup']['selected_link']==br['fixture_setup']['selected_link']
            config=config and r['steps']==total-1 and abs(r['task_definition']['evaluation_horizon_s']-total*.05)<1e-10 and abs(r['post_intervention_budget_s']-5.05)<1e-10
            prefix=eef_errors(reference['states'][:itick+1],trace['states'][:itick+1])
            old_prefix=eef_errors(reference['states'][:itick+1],pt['states'][:itick+1])
            n=itick*6
            prefix_output=control_error(reference['arm_control_outputs'][:n],trace['arm_control_outputs'][:n])
            old_prefix_output=control_error(reference['arm_control_outputs'][:n],pt['arm_control_outputs'][:n])
            valid=config and within_limits(prefix) and within_limits(old_prefix) and max(prefix_output,old_prefix_output)<=1e-4
            overlap=eef_errors(pt['states'],trace['states'][:122]);overlap_output=control_error(pt['arm_control_outputs'],trace['arm_control_outputs'][:726])
            overlap_match=within_limits(overlap) and overlap_output<=1e-4
            prior_outcome=task_outcome(pt['states'],prior['task_definition']);outcome=task_outcome(trace['states'],r['task_definition'])
            for report,actual in [(prior,prior_outcome),(r,outcome)]:
                for key in ['drop_tick','safe_within_horizon','completed_at_horizon','safe_and_completed']:
                    if actual[key]!=report['reference_task_outcome'][key]:raise ValueError('Stored task verdict disagrees with raw trace')
            mechanics=r['physical_regrasp'];success=outcome['safe_and_completed']
            row=dict(intervention_tick=itick,intervention_time_s=itick*.05,old_remaining_time_s=(121-itick)*.05,new_remaining_time_s=5.05,
                new_deadline_from_checkpoint_s=total*.05,prefix_validation_pass=valid,overlapping_old_trajectory_match=overlap_match,
                prefix_state_errors=prefix,old_prefix_state_errors=old_prefix,prefix_control_error=prefix_output,
                old_overlap_state_errors=overlap,old_overlap_control_error=overlap_output,old_task_success=prior_outcome['safe_and_completed'],
                new_task_success=success,new_functionality_pass=valid and overlap_match and success and complete_functionality(r),
                old_task_outcome=prior_outcome,new_task_outcome=outcome,new_phase=mechanics['final_phase'],new_failure=mechanics.get('failure'),
                new_budget_exhausted=mechanics.get('budget_exhausted',False),physical_regrasp=mechanics,
                extra_time_changes_this_task_outcome=(not prior_outcome['safe_and_completed'] and success) if valid and overlap_match else None,
                independent_process_wall_s=elapsed,continuation_wall_s=r['reference_rollout_wall_s'],source_directory=str(child))
            summary['rows'].append(row);save()
            print(f'[BUDGET] tick {itick}: prefix={valid}, overlap={overlap_match}, task_success={success}, phase={mechanics["final_phase"]}',flush=True)
            if not (valid and overlap_match):
                summary.update(status='controlled_comparison_failed',error='Prefix or overlapping trajectory differs; do not attribute outcome change to time alone');save();return 1
        summary.update(status='budget_probe_complete');save();print(f'[BUDGET] Finished: {path}',flush=True);return 0
    except Exception as exc:
        summary.update(status='execution_error',error=str(exc),traceback=traceback.format_exc());save();raise


if __name__=='__main__':
    if '--worker' not in sys.argv:
        raise SystemExit('Use 29_release_gate_probe.py to run the controlled comparison')
    sys.argv.remove('--worker');sys.exit(main())
