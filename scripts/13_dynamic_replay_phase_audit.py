#!/usr/bin/env python3
"""Read-only CPU audit of dynamic block divergence before/after drop and near-floor events.

No simulator imports. Retains the original full-trajectory verdict. Prefixes are
additional diagnostics, not retrospective changes to the acceptance protocol.
"""
import argparse
import itertools
import json
import math
from pathlib import Path


def norm(values):
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Nonfinite trace value")
    return math.sqrt(sum(v*v for v in values))


def distance(a,b):
    if len(a)!=len(b): raise ValueError("Mismatched vector dimensions")
    return norm([x-y for x,y in zip(a,b)])


def quaternion_angle(a,b):
    na,nb=norm(a),norm(b)
    if not na or not nb: raise ValueError("Zero quaternion")
    return 2*math.acos(min(1.,max(0.,abs(sum(x*y for x,y in zip(a,b))/(na*nb)))))


def metrics(a,b):
    pa,pb=a["fixture_pose"],b["fixture_pose"]
    va,vb=a["fixture_velocity"],b["fixture_velocity"]
    if len(pa)!=7 or len(pb)!=7 or len(va)!=6 or len(vb)!=6:
        raise ValueError("Invalid block pose/velocity dimensions")
    return dict(position_m=distance(pa[:3],pb[:3]),orientation_rad=quaternion_angle(pa[3:],pb[3:]),
                linear_velocity_m_s=distance(va[:3],vb[:3]),angular_velocity_rad_s=distance(va[3:],vb[3:]))


def lower_z(state,dimensions):
    p=state["fixture_pose"];q=p[3:];n=norm(q)
    if not n: raise ValueError("Zero quaternion")
    x,y,z,w=[v/n for v in q]
    row=[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]
    return p[2]-sum(abs(r)*d/2 for r,d in zip(row,dimensions))


def event_ticks(trace,task,dimensions,floor_z,floor_tolerance):
    drop=next((i for i,s in enumerate(trace) if s["fixture_pose"][2]<task["drop_center_z_below_m"]),None)
    near_floor=next((i for i,s in enumerate(trace) if drop is not None and i>=drop and
                     lower_z(s,dimensions)<=floor_z+floor_tolerance),None)
    # Skip sample zero: contact records immediately after load may be stale.
    # Two consecutive unsupported control samples reduce single-sample flicker;
    # this remains a diagnostic event, not an unsafe/PNR definition.
    support_loss=next((i for i in range(1,len(trace)-1)
                       if trace[i].get("block_support_contact_count") == 0 and
                          trace[i+1].get("block_support_contact_count") == 0),None)
    return dict(drop_tick=drop,near_floor_tick=near_floor,sustained_support_loss_tick=support_loss)


def compare(reference,replay,limits,dt):
    if not reference or len(reference)!=len(replay):
        raise ValueError("Empty or unaligned trajectory")
    rows=[metrics(a,b) for a,b in zip(reference,replay)]
    first={}
    for key,limit in limits.items():
        tick=next((i for i,r in enumerate(rows) if r[key]>=limit),None)
        first[key]=None if tick is None else dict(tick=tick,time_from_checkpoint_s=tick*dt,
                                                value=rows[tick][key],limit=limit)
    return rows,first


def maxima(rows,start,end):
    selected=rows[start:end+1]
    if not selected: return None
    return {key:max(row[key] for row in selected) for key in selected[0]}


def aggregate(items):
    items=[item for item in items if item is not None]
    if not items: return None
    return {key:max(item[key] for item in items) for key in items[0]}


def audit(traces,reference_name,task,dimensions,limits,dt,floor_z,floor_tolerance):
    reference=traces[reference_name]
    if dt<=0 or len(dimensions)!=3 or any(v<=0 for v in dimensions):
        raise ValueError("Invalid timestep or block dimensions")
    if any(len(trace)!=len(reference) for trace in traces.values()):
        raise ValueError("Trajectory lengths differ")
    events={name:event_ticks(trace,task,dimensions,floor_z,floor_tolerance) for name,trace in traces.items()}
    drops=[v["drop_tick"] for v in events.values() if v["drop_tick"] is not None]
    floors=[v["near_floor_tick"] for v in events.values() if v["near_floor_tick"] is not None]
    losses=[v["sustained_support_loss_tick"] for v in events.values() if v["sustained_support_loss_tick"] is not None]
    earliest_drop=min(drops) if drops else None
    earliest_floor=min(floors) if floors else None
    last=len(reference)-1
    ranges=dict(initial_state=[0,0],full=[0,last])
    if losses:
        ranges["before_any_sustained_support_loss"]=[0,min(losses)-1]
    if earliest_drop is not None:
        ranges["before_any_drop"]=[0,earliest_drop-1]
        ranges["drop_onwards"]=[earliest_drop,last]
    if earliest_floor is not None:
        ranges["before_any_near_floor"]=[0,earliest_floor-1]
        ranges["near_floor_onwards"]=[earliest_floor,last]
    comparisons=[];pairwise=[]
    for name,trace in traces.items():
        if name==reference_name: continue
        rows,first=compare(reference,trace,limits,dt)
        comparisons.append(dict(branch=name,first_threshold_crossings=first,
                                phases={phase:maxima(rows,*bounds) for phase,bounds in ranges.items()}))
    replay_names=[name for name in traces if name!=reference_name]
    for a,b in itertools.combinations(replay_names,2):
        rows,_=compare(traces[a],traces[b],limits,dt)
        pairwise.append(dict(branches=[a,b],phases={phase:maxima(rows,*bounds) for phase,bounds in ranges.items()}))
    earliest={}
    for key in limits:
        values=[dict(branch=item["branch"],**item["first_threshold_crossings"][key])
                for item in comparisons if item["first_threshold_crossings"][key] is not None]
        earliest[key]=min(values,key=lambda x:x["tick"]) if values else None
    return dict(events=events,phase_tick_ranges_inclusive=ranges,
                phase_time_ranges_s={k:[v[0]*dt,v[1]*dt] for k,v in ranges.items()},
                worst_versus_reference_by_phase={k:aggregate(c["phases"][k] for c in comparisons) for k in ranges},
                worst_between_replays_by_phase={k:aggregate(c["phases"][k] for c in pairwise) for k in ranges},
                earliest_threshold_crossings=earliest,comparisons=comparisons,pairwise=pairwise)


def self_test():
    def state(x,z):
        return dict(fixture_pose=[x,0.,z,0.,0.,0.,1.],fixture_velocity=[0.]*6,
                    block_support_contact_count=1 if z>1. else 0)
    ref=[state(0,z) for z in [1.04,1.04,1.04,.8,.3,.04,.04]]
    replay=[dict(fixture_pose=list(s["fixture_pose"]),fixture_velocity=list(s["fixture_velocity"]),
                 block_support_contact_count=s["block_support_contact_count"]) for s in ref]
    replay[5]["fixture_pose"][0]=.03;replay[6]["fixture_pose"][0]=.03
    task=dict(drop_center_z_below_m=.97)
    limits=dict(position_m=.001,orientation_rad=.01,linear_velocity_m_s=.01)
    result=audit(dict(reference=ref,replay=replay),'reference',task,[.06,.03,.08],limits,.05,0.,.002)
    assert result['events']['reference']==dict(drop_tick=3,near_floor_tick=5,sustained_support_loss_tick=3)
    assert result['worst_versus_reference_by_phase']['before_any_drop']['position_m']==0.
    assert result['worst_versus_reference_by_phase']['before_any_near_floor']['position_m']==0.
    assert result['worst_versus_reference_by_phase']['full']['position_m']==.03
    assert result['earliest_threshold_crossings']['position_m']['tick']==5
    upright=state(0,.04);assert abs(lower_z(upright,[.06,.03,.08]))<1e-12
    sideways=state(0,.015);sideways['fixture_pose'][3:]=[math.sqrt(.5),0.,0.,math.sqrt(.5)]
    assert abs(lower_z(sideways,[.06,.03,.08]))<1e-12
    assert quaternion_angle([0,0,0,1],[0,0,0,-1])==0.
    print('DYNAMIC_PHASE_AUDIT_SELF_TEST_PASS (synthetic CPU trajectories only)')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',default='outputs/p0_dynamic_push_run5')
    parser.add_argument('--output',default=None)
    parser.add_argument('--floor-z',type=float,default=0.)
    parser.add_argument('--floor-tolerance-m',type=float,default=.002)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test: self_test();return
    root=Path(args.input)
    report=json.loads((root/'report.json').read_text())
    def read(name): return json.loads((root/(name+'.json')).read_text())['states']
    traces=dict(reference=read('reference'))
    for item in report['replays']:
        name=f"replay_{item['replay']:02d}";traces[name]=read(name)
    limits=report['physical_limits'];dt=report['timesteps_s']['sim_step']
    result=audit(traces,'reference',report['task_definition'],report['fixture_setup']['block_dimensions_m'],
                 limits,dt,args.floor_z,args.floor_tolerance_m)
    result.update(original_status=report['status'],limits=limits,control_dt_s=dt,
                  floor_geometry_assumption=dict(floor_z_m=args.floor_z,proximity_tolerance_m=args.floor_tolerance_m),
                  caution='Prefixes are diagnostics only; original full-trajectory failure is retained. Near-floor ticks are inferred from oriented block bounds, not measured floor-contact reports. No PNR is inferred.')
    output=Path(args.output) if args.output else root/'phase_audit.json'
    with output.open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
    brief={k:v for k,v in result.items() if k not in ['comparisons','pairwise','phase_time_ranges_s']}
    print(json.dumps(brief,indent=2,allow_nan=False))
    print(f'\nFull phase audit saved to {output}')


if __name__=='__main__': main()
