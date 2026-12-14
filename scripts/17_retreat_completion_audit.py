#!/usr/bin/env python3
"""Read-only diagnosis of script16 branch completion failures. Standard library only.

Reads reports/traces; does not launch a simulator, change predicates, reclassify
stored runs, or infer a PNR. Writes a new completion_audit.json beside the input.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path


def examine(states, task):
    if not states: raise ValueError('Empty trajectory')
    last=states[-1];pose=last['fixture_pose'];velocity=last['fixture_velocity']
    if len(pose)!=7 or len(velocity)!=6: raise ValueError('Invalid block state dimensions')
    if not all(math.isfinite(float(x)) for row in states for x in row['fixture_pose']+row['fixture_velocity']):
        raise ValueError('Non-finite block state')
    q=pose[3:];n=sum(x*x for x in q)
    if n<=0: raise ValueError('Zero quaternion')
    tilt=math.acos(max(-1.,min(1.,1-2*(q[0]**2+q[1]**2)/n)))
    speed=math.sqrt(sum(x*x for x in velocity[:3]))
    height_error=abs(pose[2]-(task['support_top_m']+task['block_height_m']/2))
    checks=dict(goal_x=task['goal_x_min_m']<=pose[0]<=task['goal_x_max_m'],
        goal_y=task['goal_y_min_m']<=pose[1]<=task['goal_y_max_m'],
        height=height_error<=task['completed_center_height_tolerance_m'],
        support=last.get('block_support_contact_count',0)>0,
        tilt=tilt<=task['completed_max_tilt_rad'],speed=speed<=task['completed_max_speed_m_s'])
    drop=next((i for i,row in enumerate(states) if row['fixture_pose'][2]<task['drop_center_z_below_m']),None)
    complete=all(checks.values())
    return dict(safe_within_horizon=drop is None,completed_at_horizon=complete,
        safe_and_completed=drop is None and complete,drop_tick=drop,
        completion_checks=checks,failed_completion_checks=[k for k,v in checks.items() if not v],
        final_position_m=pose[:3],final_speed_m_s=speed,final_tilt_rad=tilt,
        final_height_error_m=height_error,
        x_overshoot_mm=max(0.,pose[0]-task['goal_x_max_m'])*1000,
        x_undershoot_mm=max(0.,task['goal_x_min_m']-pose[0])*1000)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',default='outputs/p0_retreat_coarse_run1')
    args=parser.parse_args();root=Path(args.input).resolve()
    scan=json.loads((root/'coarse_summary.json').read_text())
    if scan['status']!='coarse_scan_complete': raise ValueError('Wait for the complete coarse scan')
    baseline=Path(scan['baseline']);base=json.loads((baseline/'report.json').read_text())
    nominal=json.loads((baseline/'reference.json').read_text())['states']
    task=base['task_definition'];dt=base['timesteps_s']['sim_step']
    rows=[];failures=Counter()
    print('Offline checks: goal_x, goal_y, height, support, tilt, speed')
    print('time(s)  safe  completed  failed_completion_checks  x_over(mm)  speed(m/s)')
    for source in scan['rows']:
        if not source['prefix_validation_pass']: raise ValueError('Invalid nominal prefix; do not interpret this branch')
        folder=Path(source['source_directory'])
        report=json.loads((folder/'report.json').read_text())
        if report['task_definition']!=task: raise ValueError('Task definition changed between branches')
        states=json.loads((folder/'reference.json').read_text())['states']
        itick=source['intervention_tick']
        if report.get('intervention_tick')!=itick: raise ValueError('Intervention timing does not match source')
        result=examine(states,task)
        for key in ['safe_within_horizon','completed_at_horizon','safe_and_completed','drop_tick']:
            if result[key]!=report['reference_task_outcome'][key] or result[key]!=source['raw_outcome'][key]:
                raise ValueError('Recomputed predicate disagrees with the recorded verdict: '+key)
        failures.update(result['failed_completion_checks'])
        result.update(intervention_tick=itick,intervention_time_s=itick*dt,
            remaining_time_s=(len(states)-1-itick)*dt,
            block_position_at_intervention_m=states[itick]['fixture_pose'][:3],
            block_velocity_at_intervention_m_s=states[itick]['fixture_velocity'][:3],
            post_intervention_max_forward_travel_mm=(max(r['fixture_pose'][0] for r in states[itick:])-states[itick]['fixture_pose'][0])*1000,
            source_directory=str(folder),stored_verdict_matches=True)
        rows.append(result)
        reasons=','.join(result['failed_completion_checks']) or '-'
        print(f"{itick*dt:6.2f}  {str(result['safe_within_horizon']):5} {str(result['completed_at_horizon']):9}  {reasons:27} {result['x_overshoot_mm']:9.3f}  {result['final_speed_m_s']:.3g}")
    first_exit=next((i for i,row in enumerate(nominal) if not(task['goal_x_min_m']<=row['fixture_pose'][0]<=task['goal_x_max_m'])),None)
    result=dict(status='offline_audit_complete',input_directory=str(root),unchanged_task_definition=task,
        all_stored_verdicts_match=True,completion_failure_counts=dict(failures),
        nominal_first_goal_x_violation_tick=first_exit,
        nominal_first_goal_x_violation_time_s=None if first_exit is None else first_exit*dt,rows=rows,
        notice='Observed predicate failures explain these outcomes, not a causal proof or physical irreversibility. Same 6.05s deadline and one fixed retreat; no PNR or probability inferred. Old reports unchanged.')
    path=root/'completion_audit.json'
    if path.exists(): raise FileExistsError('Audit already exists; retain it or rename it before rerunning')
    path.write_text(json.dumps(result,indent=2))
    print('All recomputed safety/completion verdicts match the original records.')
    print('Completion failure counts:',dict(failures))
    print('Nominal first goal-X violation tick/time:',first_exit,None if first_exit is None else first_exit*dt)
    print('Saved:',path)
    return 0


if __name__=='__main__': raise SystemExit(main())
