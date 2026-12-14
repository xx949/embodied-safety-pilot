#!/usr/bin/env python3
"""Single-trajectory, single-retreat coarse response scan; not a PNR annotation.

Uses the existing script15 worker without editing physics or recovery actions.
Revalidates and reuses matching t0/t95 raw probe files. Every other point launches
one fresh simulator process. Shared checkpoint-relative deadline remains 6.05s.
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


def load_helpers(path):
    spec=importlib.util.spec_from_file_location('prefix_probe_helpers',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_json(path):
    return json.loads(path.read_text())


def validate_branch(helper,report,trace,baseline,reference,itick,worker_sha):
    if report.get('status')!='counterfactual_complete':
        raise ValueError('Worker did not complete a counterfactual')
    if report.get('intervention_tick')!=itick:
        raise ValueError('Intervention tick differs from requested tick')
    if report.get('script_sha256')!=worker_sha:
        raise ValueError('Worker source differs from current script15; cached result cannot be silently reused')
    states=trace['states'];controls=trace['arm_control_outputs']
    if len(states)!=len(reference['states']): raise ValueError('Unaligned trajectory length')
    dt=baseline['timesteps_s']['sim_step'];pdt=baseline['timesteps_s']['physics']
    substeps=round(dt/pdt)
    if abs(substeps*pdt-dt)>1e-10: raise ValueError('Expected an integer physics/control-step ratio')
    expected=(len(states)-1)*substeps
    if len(controls)!=expected or len(reference['arm_control_outputs'])!=expected:
        raise ValueError('Incomplete substep controller-output record')
    keys=['versions','timesteps_s','contact_setup_steps','seed','gpu_requested',
          'gpu_dynamics_requested','normalized_translation_command','task_definition']
    comparable=all(report[k]==baseline[k] for k in keys)
    comparable=comparable and report['fixture_setup']['selected_link']==baseline['fixture_setup']['selected_link']
    errors=helper.eef_errors(reference['states'][:itick+1],states[:itick+1])
    count=itick*substeps
    output_error=helper.control_error(reference['arm_control_outputs'][:count],controls[:count]) if count else None
    valid=comparable and helper.within_limits(errors) and (output_error is None or output_error<=1e-4)
    outcome=report['reference_task_outcome']
    # Verify the stored worker verdict against its complete raw trace.
    recomputed=helper.task_outcome(states,report['task_definition'])
    for key in ['drop_tick','safe_within_horizon','completed_at_horizon','safe_and_completed']:
        if outcome[key]!=recomputed[key]: raise ValueError('Stored outcome disagrees with raw trace: '+key)
    return dict(intervention_tick=itick,intervention_time_s=itick*dt,
        remaining_time_s=(len(states)-1-itick)*dt,inputs_comparable=comparable,
        prefix_state_errors=errors,prefix_control_output_max_abs_error=output_error,
        prefix_validation_pass=valid,raw_outcome=outcome,
        safe_and_completed_if_valid=outcome['safe_and_completed'] if valid else None)


def response_summary(rows):
    if not rows or not all(r['prefix_validation_pass'] for r in rows):
        raise ValueError('Only valid complete rows may be summarized')
    rows=sorted(rows,key=lambda r:r['intervention_tick'])
    changes=[];seen_failure=False;nonmonotonic=False
    for index,row in enumerate(rows):
        ok=row['raw_outcome']['safe_and_completed']
        if seen_failure and ok: nonmonotonic=True
        if not ok: seen_failure=True
        if index and ok!=rows[index-1]['raw_outcome']['safe_and_completed']:
            previous=rows[index-1]
            changes.append(dict(left_tick=previous['intervention_tick'],right_tick=row['intervention_tick'],
                left_time_s=previous['intervention_time_s'],right_time_s=row['intervention_time_s'],
                left_success=previous['raw_outcome']['safe_and_completed'],right_success=ok))
    def ticks(key): return [r['intervention_tick'] for r in rows if r['raw_outcome'][key]]
    return dict(sampled_success_ticks=ticks('safe_and_completed'),sampled_safe_ticks=ticks('safe_within_horizon'),
        sampled_completion_ticks=ticks('completed_at_horizon'),
        sampled_drop_intervention_ticks=[r['intervention_tick'] for r in rows if r['raw_outcome']['drop_tick'] is not None],
        sampled_safe_but_incomplete_ticks=[r['intervention_tick'] for r in rows if r['raw_outcome']['safe_within_horizon'] and not r['raw_outcome']['completed_at_horizon']],
        adjacent_sampled_response_changes=changes,sampled_failure_then_later_success=nonmonotonic,
        interpretation='Sampled responses only: no monotonicity assumed between points, no recovery probability, no library-relative PNR inferred')


def self_test():
    def row(t,safe,completed):
        return dict(intervention_tick=t,intervention_time_s=t*.05,prefix_validation_pass=True,
            raw_outcome=dict(safe_and_completed=safe and completed,safe_within_horizon=safe,
                completed_at_horizon=completed,drop_tick=None if safe else 96))
    result=response_summary([row(0,True,True),row(10,True,False),row(20,False,False)])
    assert result['sampled_safe_but_incomplete_ticks']==[10]
    assert result['sampled_drop_intervention_ticks']==[20]
    assert not result['sampled_failure_then_later_success']
    assert result['adjacent_sampled_response_changes'][0]['right_tick']==10
    assert response_summary([row(0,True,True),row(10,True,False),row(20,True,True)])['sampled_failure_then_later_success']
    print('COARSE_SCAN_SELF_TEST_PASS (CPU response logic only)')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--baseline',default='outputs/p0_fresh_prefix_run1/fresh_01')
    parser.add_argument('--cache',default='outputs/p0_prefix_branch_run1')
    parser.add_argument('--output',default='outputs/p0_retreat_coarse_run1')
    parser.add_argument('--worker',default=str(Path(__file__).with_name('15_prefix_counterfactual_probe.py')))
    parser.add_argument('--ticks',default='0,10,20,30,40,50,60,70,80,90,95')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test: self_test();return 0
    worker=Path(args.worker).resolve()
    helper=load_helpers(worker)
    worker_sha=hashlib.sha256(worker.read_bytes()).hexdigest()
    ticks=sorted(set(int(t.strip()) for t in args.ticks.split(',')))
    if not ticks or min(ticks)<0 or max(ticks)>95: parser.error('Use ticks in [0,95]')
    baseline_path=Path(args.baseline).resolve();baseline=load_json(baseline_path/'report.json')
    reference=load_json(baseline_path/'reference.json')
    if baseline['status']!='fresh_reference_complete' or baseline['steps']!=120 or len(reference['states'])!=122:
        raise ValueError('Expected the original script14 baseline with 121 continuation steps')
    if baseline['gpu_requested']!=args.gpu: raise ValueError('Use the baseline GPU')
    root=Path(args.output).resolve()
    if root.exists() and any(root.iterdir()): raise RuntimeError('Choose a fresh empty output directory')
    root.mkdir(parents=True,exist_ok=True)
    path=root/'coarse_summary.json';cache=Path(args.cache).resolve()
    summary=dict(status='running',scope='Prospective prefix-reexecution engineering exploration on one trajectory and one fixed retreat; not formal P0/P1 completion',
        baseline=str(baseline_path),worker_script=str(worker),worker_sha256=worker_sha,
        planned_intervention_ticks=ticks,fixed_deadline_tick=121,control_dt_s=.05,
        old_snapshot_status='screening_fail retained',rows=[],completed_points=0,
        warning='Common deadline: later intervention has less time. One deterministic trial per point does not estimate recovery probability.')
    def save():
        temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(summary,indent=2));temp.replace(path)
        fields=['intervention_tick','intervention_time_s','remaining_time_s','source','prefix_validation_pass',
                'safe_within_horizon','completed_at_horizon','safe_and_completed','drop_tick','new_process_wall_s']
        with (root/'response_table.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for row in summary['rows']:
                record={key:row.get(key) for key in fields}
                record.update({key:row['raw_outcome'][key] for key in ['safe_within_horizon','completed_at_horizon','safe_and_completed','drop_tick']})
                writer.writerow(record)
        brief=dict(status=summary['status'],completed_points=len(summary['rows']),planned_points=len(ticks),
            fixed_deadline_s=6.05,points=[dict(tick=r['intervention_tick'],time_s=r['intervention_time_s'],
                prefix_valid=r['prefix_validation_pass'],safe=r['raw_outcome']['safe_within_horizon'],
                completed=r['raw_outcome']['completed_at_horizon'],safe_and_completed=r['raw_outcome']['safe_and_completed'],
                drop_tick=r['raw_outcome']['drop_tick'],source=r['source']) for r in summary['rows']],
            response=summary.get('response'),error=summary.get('error'),notice=summary['warning'])
        if summary['rows']:
            brief['max_prefix_state_errors']=helper.combine_errors([r['prefix_state_errors'] for r in summary['rows']])
            brief['max_prefix_control_output_error']=max((r['prefix_control_output_max_abs_error'] or 0.) for r in summary['rows'])
        (root/'coarse_brief.json').write_text(json.dumps(brief,indent=2))
    save()
    try:
        for itick in ticks:
            candidate=cache/f'retreat_t{itick:03d}'
            cached=False
            if (candidate/'report.json').exists() and (candidate/'reference.json').exists():
                r=load_json(candidate/'report.json')
                cached=r.get('script_sha256')==worker_sha and r.get('status')=='counterfactual_complete' and r.get('intervention_tick')==itick
            if cached:
                child=candidate;elapsed=0.
                print(f'[SCAN] Revalidating cached tick {itick}',flush=True)
            else:
                child=root/f'retreat_t{itick:03d}';log=root/f'retreat_t{itick:03d}.log'
                print(f'[SCAN] Starting new process at intervention tick {itick}',flush=True)
                start=time.perf_counter()
                command=[sys.executable,str(worker),'--worker','--gpu',str(args.gpu),'--intervention-tick',str(itick),'--output',str(child)]
                with log.open('w') as stream: result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
                elapsed=time.perf_counter()-start
                r=load_json(child/'report.json') if (child/'report.json').exists() else {}
                if result.returncode!=0 or r.get('status')!='counterfactual_complete':
                    summary.update(status='worker_error',failed_tick=itick,error=r.get('error','Worker did not complete'),
                        last_log_lines=log.read_text(errors='replace').splitlines()[-15:]);save();return 1
            trace=load_json(child/'reference.json')
            row=validate_branch(helper,r,trace,baseline,reference,itick,worker_sha)
            row.update(source='revalidated_cache' if cached else 'new_process',source_directory=str(child),
                new_process_wall_s=elapsed,continuation_wall_s=r['reference_rollout_wall_s'])
            summary['rows'].append(row);summary['completed_points']=len(summary['rows']);save()
            print(f"[SCAN] tick {itick}: valid={row['prefix_validation_pass']} safe={row['raw_outcome']['safe_within_horizon']} completed={row['raw_outcome']['completed_at_horizon']}",flush=True)
            if not row['prefix_validation_pass']:
                summary.update(status='prefix_validation_failed',failed_tick=itick,error='Invalid nominal history; do not interpret this counterfactual');save();return 1
        summary.update(status='coarse_scan_complete',response=response_summary(summary['rows']))
        save();print(f'[SCAN] Finished: {path}',flush=True);return 0
    except Exception as exc:
        summary.update(status='execution_error',error=str(exc),traceback=traceback.format_exc());save();raise


if __name__=='__main__': sys.exit(main())
