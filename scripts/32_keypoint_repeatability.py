#!/usr/bin/env python3
"""Four frozen counterfactuals, two additional processes each; no q estimate.

Retains all prior labels. Stops on validation/repeatability disagreement.
Uses the existing 31/20/22/29 validation and startup-cleanup mechanisms.
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import signal
import sys
import traceback

POINTS=((34,'v1',False),(35,'v1',True),(38,'v2',True),(39,'v2',False))


def read(path):return json.loads(Path(path).read_text())


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def completion_checks(outcome,task):
    x,y,z=outcome['final_block_position_m']
    return dict(goal_x=task['goal_x_min_m']<=x<=task['goal_x_max_m'],
        goal_y=task['goal_y_min_m']<=y<=task['goal_y_max_m'],
        height=abs(z-task['support_top_m']-task['block_height_m']/2)<=task['completed_center_height_tolerance_m'],
        support=outcome['final_support_contact'],
        tilt=outcome['final_tilt_rad']<=task['completed_max_tilt_rad'],
        speed=outcome['final_speed_m_s']<=task['completed_max_speed_m_s'])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scan',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--gpu',type=int,default=0)
    ap.add_argument('--worker-timeout-s',type=float,default=300.)
    ap.add_argument('--plan-only',action='store_true')
    args=ap.parse_args();source=args.scan.resolve();out=args.output.resolve()
    if out.exists():ap.error('Use a fresh output directory; prior data must be retained')
    if source==out or source in out.parents:ap.error('Output must be outside the old scan')
    if not math.isfinite(args.worker_timeout_s) or args.worker_timeout_s<60:ap.error('Use a finite timeout >=60s')
    scripts=Path(__file__).resolve().parent
    scan=load(scripts/'31_frozen_library_time_scan.py','keypoint_scan')
    helper=load(scripts/'20_regrasp_budget_probe.py','keypoint_helper')
    engine=load(scripts/'22_prefix_episode_matrix.py','keypoint_supervisor')
    retry=load(scripts/'29_release_gate_probe.py','keypoint_retry')
    old=read(source/'library_curve.json')
    if (old['status']!='library_refinement_complete' or old['completed_times']!=16
        or old['gpu']!=args.gpu or old['recovery_window_s']!=5.05
        or old['policy_sha256']!=scan.SHAS or old['driver_sha256']!=scan.digest(scripts/'31_frozen_library_time_scan.py')
        or old['time_grid_ticks']!=sorted(set(scan.TICKS+scan.FINE_TICKS))):
        raise ValueError('Need the completed frozen fine scan on this GPU with the same driver/policies')
    if any(scan.digest(scripts/fn)!=scan.SHAS[p] for p,fn in scan.FILES.items()):raise ValueError('Frozen worker source changed')
    if (scripts/scan.FILES['v2']).read_text()!=retry.expected_worker((scripts/scan.FILES['v1']).read_text()):raise ValueError('Unexpected V2 changes')
    nominal=Path(old['baseline']).resolve()
    if nominal==out or nominal in out.parents:ap.error('Output must be outside the nominal source')
    baseline_trial=engine.read_trial(nominal,scan.BASELINE_SHA,args.gpu,.036)
    baseline=baseline_trial['report'];reference=baseline_trial['raw']
    if helper.task_outcome(reference['states'],baseline['task_definition'])['drop_tick']!=57:raise ValueError('Nominal event differs')
    by_tick={r['tick']:r for r in old['rows']};points=[];old_traces={};pids=set()
    # Revalidate original raw evidence. Audit goal/speed/etc without new simulation.
    for t,p,expected in POINTS:
        entry=by_tick[t]['policies'][p]
        e=scan.complete_evidence(entry['source_directory'],p,t,baseline,reference,helper,reused=True)
        if e['task_success'] is not expected or entry['task_success'] is not expected:raise ValueError('Expected original keypoint label differs')
        folder=Path(e['source_directory']);rp=read(folder/'report.json');raw=read(folder/'reference.json')
        checks=completion_checks(e['outcome'],rp['task_definition'])
        if all(checks.values())!=e['outcome']['completed_at_horizon']:raise ValueError('Completion component mismatch')
        pid=rp['fresh_process_pid']
        if pid in pids:raise ValueError('Original keypoint PIDs not distinct')
        pids.add(pid);old_traces[(t,p)]=raw
        points.append(dict(tick=t,time_s=t*.05,policy=p,original=e,completion_checks=checks,
            failed_completion_checks=[k for k,v in checks.items() if not v],repeats=[]))
    out.mkdir(parents=True)
    summary=dict(status='plan_ready' if args.plan_only else 'running',source_scan=str(source),gpu=args.gpu,
        baseline=str(nominal),recovery_window_s=5.05,seed=42,additional_repeats_per_point=2,
        planned_new_valid_runs=8,completed_new_valid_runs=0,points=points,attempts=[],current_job=None,
        policy_sha256=scan.SHAS,driver_sha256=scan.digest(Path(__file__)),
        notice='Same-seed deterministic reproducibility only; not q, independent stochastic trials, unique PNR or formal P1 Go. Old labels and raw files remain unchanged.')
    def save():
        tmp=out/'repeat_summary.json.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(out/'repeat_summary.json')
        brief={k:v for k,v in summary.items() if k!='points'}
        brief['points']=[dict(tick=x['tick'],time_s=x['time_s'],policy=x['policy'],
            original_success=x['original']['task_success'],original_phase=x['original']['final_phase'],
            original_full_functionality=x['original']['full_functionality'],
            failed_completion_checks=x['failed_completion_checks'],repeats=x['repeats']) for x in points]
        (out/'repeat_brief.json').write_text(json.dumps(brief,indent=2))
    save()
    if args.plan_only:print('[REPEAT] Plan only; no worker launched',flush=True);return 0
    def interrupt(signum,frame):raise KeyboardInterrupt('Parent received termination signal')
    previous=signal.signal(signal.SIGTERM,interrupt)
    try:
        for point in points:
            t=point['tick'];p=point['policy']
            print(f"[AUDIT] t={t*.05:.2f}s {p}: failed completion checks={point['failed_completion_checks']}",flush=True)
            for repeat in [1,2]:
                for attempt in [0,1]:
                    name=f't{t:03d}_{p}_repeat{repeat}'+('_retry1' if attempt else '')
                    folder=out/name;log=out/(name+'.log')
                    summary['current_job']=dict(tick=t,policy=p,repeat=repeat,attempt=attempt+1,output=str(folder),log=str(log));save()
                    def heartbeat(update):summary['current_job'].update(update);save()
                    command=[sys.executable,'-u',str(scripts/scan.FILES[p]),'--worker','--gpu',str(args.gpu),
                        '--amplitude','0.036','--intervention-tick',str(t),'--steps',str(t+100),'--output',str(folder)]
                    print(f'[REPEAT] t={t*.05:.2f}s {p}, new repeat {repeat}/2, attempt {attempt+1}',flush=True)
                    result=engine.run_worker(command,log,folder/'report.json',args.worker_timeout_s,heartbeat)
                    summary['attempts'].append(dict(tick=t,policy=p,repeat=repeat,output=str(folder),log=str(log),**result));save()
                    if result['timed_out']:
                        if attempt==0 and retry.retryable(result,log):continue
                        summary.update(status='worker_timeout' if result['cleanup_complete'] else 'cleanup_incomplete',current_job=None);save();return 2
                    report=read(folder/'report.json') if (folder/'report.json').exists() else {}
                    if result['returncode']!=0 or report.get('status')!='counterfactual_complete':
                        summary.update(status='worker_error',error=report.get('error','Incomplete worker'),current_job=None);save();return 2
                    if report.get('fresh_process_pid')!=result['pid'] or result['pid'] in pids:raise ValueError('New worker identity is not independent')
                    e=scan.complete_evidence(folder,p,t,baseline,reference,helper)
                    pids.add(result['pid']);new_raw=read(folder/'reference.json');old_raw=old_traces[(t,p)]
                    physical=helper.eef_errors(old_raw['states'],new_raw['states'])
                    old_outcome=point['original']['outcome'];new_outcome=e['outcome']
                    same_label=all(old_outcome[k]==new_outcome[k] for k in ['safe_within_horizon','completed_at_horizon','safe_and_completed'])
                    a,b=old_outcome['drop_tick'],new_outcome['drop_tick']
                    event_match=(a is None and b is None) or (a is not None and b is not None and abs(a-b)<=1)
                    record=dict(repeat=repeat,task_success=e['task_success'],full_functionality=e['full_functionality'],
                        full_functionality_matches=e['full_functionality']==point['original']['full_functionality'],
                        final_phase=e['final_phase'],policy_failure=e['policy_failure'],outcome=e['outcome'],
                        physical_errors=physical,physical_repeatability_pass=helper.within_limits(physical),
                        outcome_matches=same_label,drop_event_matches=event_match,
                        full_control_output_error_diagnostic=helper.control_error(old_raw['arm_control_outputs'],new_raw['arm_control_outputs']),
                        source_directory=str(folder),pid=result['pid'])
                    point['repeats'].append(record);summary['completed_new_valid_runs']+=1;summary['current_job']=None;save()
                    if not (record['physical_repeatability_pass'] and same_label and event_match):
                        summary['status']='repeatability_mismatch';save();print('[REPEAT] Disagreement retained; batch stopped',flush=True);return 2
                    break
        summary.update(status='keypoint_repeatability_pass',current_job=None);save()
        print('[REPEAT] Complete:',out/'repeat_brief.json',flush=True);return 0
    except KeyboardInterrupt:
        summary.update(status='interrupted',current_job=None);save();return 130
    except Exception as exc:
        summary.update(status='validation_error',error=str(exc),traceback=traceback.format_exc(),current_job=None);save();traceback.print_exc();return 1
    finally:signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':raise SystemExit(main())
