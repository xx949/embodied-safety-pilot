#!/usr/bin/env python3
"""One-trajectory nested two-policy response comparison; not formal PNR/q estimation.

R_small={retreat}; R_plus={retreat, physical_regrasp_v1}. Original task success
is the primary endpoint. Full regrasp-functionality evidence is a separate,
stricter diagnostic; it does not silently redefine the original task predicate.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback


def read(path):return json.loads(path.read_text())


def module_from(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def validated(helper,report,trace,baseline,reference,itick,sha):
    if report.get('status')!='counterfactual_complete':raise ValueError('Incomplete worker report')
    if report.get('intervention_tick')!=itick or report.get('script_sha256')!=sha:
        raise ValueError('Intervention or worker source identity mismatch')
    states=trace['states'];controls=trace['arm_control_outputs']
    if len(states)!=122 or len(controls)!=726:raise ValueError('Expected original 121-control-step / 726-physics-output trace')
    keys=['versions','timesteps_s','contact_setup_steps','seed','gpu_requested',
          'gpu_dynamics_requested','normalized_translation_command','task_definition']
    same=all(report[k]==baseline[k] for k in keys) and report['fixture_setup']['selected_link']==baseline['fixture_setup']['selected_link']
    errors=helper.eef_errors(reference['states'][:itick+1],states[:itick+1])
    n=itick*6
    control_error=helper.control_error(reference['arm_control_outputs'][:n],controls[:n]) if n else None
    prefix=same and helper.within_limits(errors) and (control_error is None or control_error<=1e-4)
    outcome=helper.task_outcome(states,report['task_definition'])
    for key in ['drop_tick','safe_within_horizon','completed_at_horizon','safe_and_completed']:
        if outcome[key]!=report['reference_task_outcome'][key]:raise ValueError('Raw outcome differs from stored report: '+key)
    return dict(prefix_valid=prefix,prefix_state_errors=errors,prefix_control_output_error=control_error,outcome=outcome)


def full_regrasp_evidence(report):
    m=report['physical_regrasp']
    return (all(m.get(k,False) for k in ['grasp_confirmed','lift_confirmed','return_motion_confirmed','release_confirmed','sequence_finished'])
        and m.get('max_bilateral_loaded_samples',0)>=3 and m.get('max_lift_m',0)>=.012
        and m.get('max_unwanted_impulse_Ns',float('inf'))<=1e-5
        and report['recovery_interface']['grasping_mode']=='physical')


def summarize(rows):
    if not rows or not all(r['retreat']['prefix_valid'] and (r['regrasp'] is None or r['regrasp']['prefix_valid']) for r in rows):
        raise ValueError('Only valid observed results may be summarized')
    ordered=sorted(rows,key=lambda r:r['tick'])
    def changes(key):
        return [dict(left_tick=a['tick'],right_tick=b['tick'],left_s=a['time_s'],right_s=b['time_s'],
                     left_success=a[key],right_success=b[key]) for a,b in zip(ordered,ordered[1:]) if a[key]!=b[key]]
    def nonmonotonic(key):
        seen_failure=False
        for row in ordered:
            if seen_failure and row[key]:return True
            if not row[key]:seen_failure=True
        return False
    assert all(not r['R_small_task_success'] or r['R_plus_task_success'] for r in rows)
    return dict(R_small_success_times_s=[r['time_s'] for r in ordered if r['R_small_task_success']],
        R_plus_success_times_s=[r['time_s'] for r in ordered if r['R_plus_task_success']],
        additional_task_success_times_s=[r['time_s'] for r in ordered if not r['R_small_task_success'] and r['R_plus_task_success']],
        additional_fully_verified_regrasp_times_s=[r['time_s'] for r in ordered if not r['R_small_task_success'] and r['R_plus_full_functionality_supported']],
        R_small_adjacent_sample_changes=changes('R_small_task_success'),R_plus_adjacent_sample_changes=changes('R_plus_task_success'),
        R_small_sampled_failure_then_success=nonmonotonic('R_small_task_success'),R_plus_sampled_failure_then_success=nonmonotonic('R_plus_task_success'),
        notice='Observed finite-grid, deterministic task responses only. No unique PNR, between-sample monotonicity or recovery probability inferred.')


def self_test():
    def row(t,a,b,full=True):
        return dict(tick=t,time_s=t*.05,retreat={'prefix_valid':True},regrasp=None if a else {'prefix_valid':True},
            R_small_task_success=a,R_plus_task_success=a or b,R_plus_full_functionality_supported=a or (b and full))
    rows=[row(0,True,False),row(20,False,True),row(30,False,True,False),row(40,False,False)]
    result=summarize(rows)
    assert result['additional_task_success_times_s']==[1.,1.5]
    assert result['additional_fully_verified_regrasp_times_s']==[1.]
    assert result['R_plus_adjacent_sample_changes'][0]['left_tick']==30
    assert summarize([row(0,False,False),row(20,False,True)])['R_plus_sampled_failure_then_success']
    print('TWO_LIBRARY_SELF_TEST_PASS (CPU OR logic; task endpoint kept separate from extra functionality gate)')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--baseline',default='outputs/p0_fresh_prefix_run1/fresh_01')
    parser.add_argument('--retreat-scan',default='outputs/p0_retreat_coarse_run1')
    parser.add_argument('--regrasp-cache',default='outputs/p0_regrasp_probe_run1')
    parser.add_argument('--retreat-worker',default=str(Path(__file__).with_name('15_prefix_counterfactual_probe.py')))
    parser.add_argument('--regrasp-worker',default=str(Path(__file__).with_name('18_physical_regrasp_probe.py')))
    parser.add_argument('--output',default='outputs/p1_two_policy_run1')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test();return 0
    worker=Path(args.regrasp_worker).resolve();retreat_worker=Path(args.retreat_worker).resolve()
    helper=module_from(worker,'two_policy_helpers')
    sha=hashlib.sha256(worker.read_bytes()).hexdigest();retreat_sha=hashlib.sha256(retreat_worker.read_bytes()).hexdigest()
    baseline_path=Path(args.baseline).resolve();baseline=read(baseline_path/'report.json');reference=read(baseline_path/'reference.json')
    if baseline['status']!='fresh_reference_complete' or baseline['steps']!=120 or baseline['gpu_requested']!=args.gpu:
        raise ValueError('Use the validated script14 baseline, original horizon and same GPU')
    if len(reference['states'])!=122 or len(reference['arm_control_outputs'])!=726:raise ValueError('Invalid baseline trace shape')
    old=read(Path(args.retreat_scan).resolve()/'coarse_summary.json')
    if old['status']!='coarse_scan_complete':raise ValueError('Need the complete retreat scan')
    ticks=[0,10,20,30,40,50,60,70,80,90,95]
    sources={row['intervention_tick']:row for row in old['rows']}
    if any(t not in sources for t in ticks):raise ValueError('Missing retreat point')
    root=Path(args.output).resolve()
    if root.exists() and any(root.iterdir()):raise RuntimeError('Choose a new empty output directory')
    root.mkdir(parents=True,exist_ok=True);path=root/'library_summary.json';cache=Path(args.regrasp_cache).resolve()
    summary=dict(status='running',scope='One deterministic trajectory, two nested recovery policies; exploratory protocol, not formal P0/P1 completion',
        R_small=['retreat'],R_plus=['retreat','physical_regrasp_v1'],control_dt_s=.05,fixed_deadline_s=6.05,
        baseline=str(baseline_path),regrasp_sha256=sha,retreat_sha256=retreat_sha,planned_points=len(ticks),rows=[],
        endpoint_note='Primary success is the unchanged original safe AND completed predicate. Full pick/place/release/hand-clear evidence is a separate stricter diagnostic.',
        notice='Original snapshot screening_fail retained; oracle simulator feedback; later intervention has less remaining time; no probability q estimated.')
    def save():
        temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(summary,indent=2));temp.replace(path)
        brief=dict(status=summary['status'],completed_points=len(summary['rows']),planned_points=len(ticks),
            points=[dict(tick=r['tick'],time_s=r['time_s'],retreat_success=r['R_small_task_success'],
                regrasp_task_success=None if r['regrasp'] is None else r['regrasp']['outcome']['safe_and_completed'],
                regrasp_functionality=r.get('regrasp_functionality_pass'),R_plus_success=r['R_plus_task_success'],
                R_plus_full_functionality_supported=r['R_plus_full_functionality_supported'],
                source=r['source'],regrasp_phase=r.get('regrasp_phase'),regrasp_failure=r.get('regrasp_failure'),
                budget_exhausted=r.get('budget_exhausted',False)) for r in summary['rows']],
            response=summary.get('response'),error=summary.get('error'),endpoint_note=summary['endpoint_note'],notice=summary['notice'])
        (root/'library_brief.json').write_text(json.dumps(brief,indent=2))
        with (root/'library_table.csv').open('w',newline='') as stream:
            fields=['tick','time_s','retreat_success','regrasp_task_success','regrasp_functionality','R_plus_success','R_plus_full_functionality_supported','source','regrasp_phase','regrasp_failure','budget_exhausted']
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(brief['points'])
    save()
    try:
        for itick in ticks:
            source=Path(sources[itick]['source_directory']);rr=read(source/'report.json');rt=read(source/'reference.json')
            retreat=validated(helper,rr,rt,baseline,reference,itick,retreat_sha)
            if not retreat['prefix_valid']:raise ValueError('Retreat prefix failed revalidation at tick '+str(itick))
            small=retreat['outcome']['safe_and_completed']
            row=dict(tick=itick,time_s=itick*.05,remaining_time_s=(121-itick)*.05,
                retreat=retreat,regrasp=None,R_small_task_success=small)
            if small:
                # OR is already true. No need to execute the added policy here.
                row.update(R_plus_task_success=True,R_plus_full_functionality_supported=True,
                    source='added_policy_not_evaluated_union_already_true',regrasp_functionality_pass=None)
                print(f'[LIBRARY] tick {itick}: retreat succeeds; expanded-library success known without another run',flush=True)
            else:
                candidate=cache/f'regrasp_t{itick:03d}';cached=False
                if (candidate/'report.json').exists() and (candidate/'reference.json').exists():
                    candidate_report=read(candidate/'report.json')
                    cached=candidate_report.get('status')=='counterfactual_complete' and candidate_report.get('script_sha256')==sha and candidate_report.get('intervention_tick')==itick
                if cached:
                    child=candidate;elapsed=0.;r=candidate_report
                    print(f'[LIBRARY] Revalidating cached regrasp at tick {itick}',flush=True)
                else:
                    child=root/f'regrasp_t{itick:03d}';log=root/f'regrasp_t{itick:03d}.log'
                    print(f'[LIBRARY] Starting physical regrasp at tick {itick}',flush=True)
                    command=[sys.executable,str(worker),'--worker','--gpu',str(args.gpu),'--intervention-tick',str(itick),'--output',str(child)]
                    start=time.perf_counter()
                    with log.open('w') as stream:process=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
                    elapsed=time.perf_counter()-start;r=read(child/'report.json') if (child/'report.json').exists() else {}
                    if process.returncode!=0 or r.get('status')!='counterfactual_complete':
                        summary.update(status='worker_error',failed_tick=itick,error=r.get('error','Worker did not complete'),
                            geometry=r.get('recovery_geometry_at_intervention'),last_log_lines=log.read_text(errors='replace').splitlines()[-15:]);save();return 1
                trace=read(child/'reference.json');regrasp=validated(helper,r,trace,baseline,reference,itick,sha)
                if not regrasp['prefix_valid']:
                    summary.update(status='prefix_validation_failed',failed_tick=itick,error='Added-policy nominal history differs',failed_prefix=regrasp);save();return 1
                if r.get('recovery_strategy')!='physical_regrasp_and_return_v1':raise ValueError('Unexpected recovery implementation')
                task_success=regrasp['outcome']['safe_and_completed'];full=task_success and full_regrasp_evidence(r)
                m=r['physical_regrasp']
                row.update(regrasp=regrasp,regrasp_functionality_pass=full,R_plus_task_success=small or task_success,
                    R_plus_full_functionality_supported=small or full,source='revalidated_cache' if cached else 'new_process',
                    regrasp_source_directory=str(child),regrasp_phase=m['final_phase'],regrasp_failure=m.get('failure'),
                    budget_exhausted=m.get('budget_exhausted',False),physical_regrasp=m,new_process_wall_s=elapsed,
                    continuation_wall_s=r['reference_rollout_wall_s'])
                print(f'[LIBRARY] tick {itick}: regrasp task_success={task_success}, full_functionality={full}, phase={m["final_phase"]}',flush=True)
            summary['rows'].append(row);save()
        summary.update(status='two_library_scan_complete',response=summarize(summary['rows']))
        save();print(f'[LIBRARY] Finished: {path}',flush=True);return 0
    except Exception as exc:
        summary.update(status='execution_error',error=str(exc),traceback=traceback.format_exc());save();raise


if __name__=='__main__':raise SystemExit(main())
