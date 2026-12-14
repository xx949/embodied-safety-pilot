#!/usr/bin/env python3
"""Frozen three-library coarse response on the existing slow-push trajectory.

Eight fixed times, H=5.05s. Same scene and deterministic seed, not formal P1.
No strategy tuning, binary search, q estimate or automatic PNR annotation.
"""
import argparse
import importlib.util
import json
import signal
import sys
import traceback
from pathlib import Path

TICKS=(0,20,42,60,74,84,94,104)
AMPLITUDE=.018
SCAN31_SHA='31042a887b074430304275675f8179c0b550cb0035fccc0d87ba214e109a777f'


def read(path):return json.loads(Path(path).read_text())


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--validation',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--cache',nargs='*',type=Path,default=[])
    ap.add_argument('--gpu',type=int,default=0)
    ap.add_argument('--worker-timeout-s',type=float,default=300.)
    ap.add_argument('--plan-only',action='store_true')
    args=ap.parse_args();root=args.output.resolve();validation=args.validation.resolve()
    if root.exists():ap.error('Use a fresh output directory; old results must be retained')
    if root==validation or validation in root.parents:ap.error('Output must be outside old validation')
    if not 60<=args.worker_timeout_s<float('inf'):ap.error('Use a finite timeout >=60s')
    scripts=Path(__file__).resolve().parent
    scan=load(scripts/'31_frozen_library_time_scan.py','slow_scan_validation')
    helper=load(scripts/'20_regrasp_budget_probe.py','slow_scan_helper')
    engine=load(scripts/'22_prefix_episode_matrix.py','slow_scan_supervisor')
    retry=load(scripts/'29_release_gate_probe.py','slow_scan_retry')
    if scan.digest(scripts/'31_frozen_library_time_scan.py')!=SCAN31_SHA:raise ValueError('Keep the audited 31 helper version')
    if any(scan.digest(scripts/fn)!=scan.SHAS[p] for p,fn in scan.FILES.items()):raise ValueError('Frozen worker source changed')
    if (scripts/scan.FILES['v2']).read_text()!=retry.expected_worker((scripts/scan.FILES['v1']).read_text()):raise ValueError('V2 has unexpected changes')
    previous=read(validation/'validation_summary.json')
    if (previous['status']!='frozen_validation_complete' or previous['gpu']!=args.gpu
        or previous['policy_versions']!={k:scan.SHAS[k] for k in ['v1','v2']} or previous['recovery_window_s']!=5.05):
        raise ValueError('Need the completed frozen-policy validation on this GPU')
    selected=[x for x in previous['rows'] if x['case_id']=='push_018' and abs(x['amplitude']-AMPLITUDE)<1e-12]
    if len(selected)!=2 or {x['intervention_tick'] for x in selected}!={42,74}:raise ValueError('Need the two slow-push validation points')
    sources={str(Path(x['baseline']).resolve()) for x in selected}
    if len(sources)!=1:raise ValueError('Slow-push cached records use different baselines')
    nominal=Path(sources.pop())
    if root==nominal or nominal in root.parents:ap.error('Output must be outside the baseline')
    trial=engine.read_trial(nominal,scan.BASELINE_SHA,args.gpu,AMPLITUDE);base=trial['report'];raw=trial['raw']
    outcome=helper.task_outcome(raw['states'],base['task_definition'])
    if outcome['drop_tick']!=106 or any(outcome[k]!=base['reference_task_outcome'][k] for k in ['drop_tick','safe_within_horizon','completed_at_horizon','safe_and_completed']):
        raise ValueError('Slow nominal outcome differs from the frozen baseline')
    cache={}
    for row in selected:
        t=row['intervention_tick']
        for p in ['v1','v2']:
            evidence=scan.complete_evidence(row[p+'_source'],p,t,base,raw,helper,reused=True)
            if evidence['task_success']!=row[p+'_success']:raise ValueError('Cached validation label changed')
            scan.merge_cache(cache,(t,p),evidence,TICKS)
    for folder in args.cache:
        folder=folder.resolve();old=read(folder/'library_curve.json')
        if root==folder or folder in root.parents:ap.error('Output must be outside cache directories')
        if (old.get('protocol')!='slow_push_coarse_v1' or old['policy_sha256']!=scan.SHAS
            or old['gpu']!=args.gpu or old['time_grid_ticks']!=list(TICKS)
            or Path(old['baseline']).resolve()!=nominal or old['recovery_window_s']!=5.05):
            raise ValueError('Additional cache protocol differs')
        for row in old['rows']:
            t=row['tick']
            for p,e in row['policies'].items():
                if e['kind']=='complete_observed_window':
                    scan.merge_cache(cache,(t,p),scan.complete_evidence(e['source_directory'],p,t,base,raw,helper,reused=True),TICKS)
                elif e['kind']=='geometry_guard_unknown':
                    scan.merge_cache(cache,(t,p),scan.geometry_unknown(e['source_directory'],p,t,base,helper,reused=True),TICKS)
    rows=[dict(tick=t,time_s=t*.05,policies={p:cache.get((t,p),dict(task_success=None,kind='pending')) for p in scan.POLICIES}) for t in TICKS]
    frozen=dict(protocol='slow_push_coarse_v1',baseline=str(nominal),gpu=args.gpu,amplitude=AMPLITUDE,
        nominal_drop_tick=106,time_grid_ticks=list(TICKS),policy_sha256=scan.SHAS,
        libraries={k:list(v) for k,v in scan.LIBRARIES.items()},recovery_steps=101,recovery_window_s=5.05,
        final_task_max_speed_m_s=.005,seed=42,driver_sha256=scan.digest(Path(__file__)),helper31_sha256=SCAN31_SHA,
        maximum_policy_records=24,cached_records=len(cache),
        maximum_new_evaluations=sum(e['kind']=='pending' for row in rows for e in row['policies'].values()))
    root.mkdir(parents=True);(root/'scan_plan.json').write_text(json.dumps(frozen,indent=2))
    summary=dict(status='plan_ready' if args.plan_only else 'running',**frozen,
        scope='Second nominal motion in the same scene; three small libraries, not a second scene or formal5/8/15',
        completed_times=0,new_complete_records=0,new_geometry_unknowns=0,attempts=[],current_job=None,rows=rows,
        notice='Success ORs are distinct from individual unevaluated policies. Retain unknowns/nonmonotonicity. No q, unique PNR or formal P1 Go.')
    def save():
        for row in rows:row['libraries']=scan.labels(row)
        summary['curve_analysis']=scan.curve_analysis(rows)
        summary['nested_success_consistency']=all(not(row['libraries']['R1'] is True and row['libraries']['R2'] is not True) and not(row['libraries']['R2'] is True and row['libraries']['R3'] is not True) for row in rows)
        tmp=root/'library_curve.json.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(root/'library_curve.json')
        brief={k:v for k,v in summary.items() if k!='rows'}
        brief['points']=[dict(time_s=x['time_s'],**x['libraries'],policy_success={p:e['task_success'] for p,e in x['policies'].items()},policy_evidence={p:e['kind'] for p,e in x['policies'].items()}) for x in rows]
        (root/'library_brief.json').write_text(json.dumps(brief,indent=2))
    save();print('[SLOW] Cached:',len(cache),'maximum new evaluations:',frozen['maximum_new_evaluations'],flush=True)
    if args.plan_only:print('[SLOW] Plan only; no simulation launched',flush=True);return 0
    def interrupt(signum,frame):raise KeyboardInterrupt('Parent received termination signal')
    previous_signal=signal.signal(signal.SIGTERM,interrupt)
    try:
        for row in rows:
            t=row['tick']
            for index,p in enumerate(scan.POLICIES):
                if row['policies'][p]['kind']!='pending':continue
                if any(row['policies'][earlier]['task_success'] is True for earlier in scan.POLICIES[:index]):
                    row['policies'][p]=dict(task_success=None,kind='not_needed_nested_union_already_true');save();continue
                for attempt in [0,1]:
                    name=f't{t:03d}_{p}'+('_retry1' if attempt else '')
                    folder=root/name;log=root/(name+'.log')
                    summary['current_job']=dict(tick=t,policy=p,attempt=attempt+1,output=str(folder),log=str(log));save()
                    def heartbeat(update):summary['current_job'].update(update);save()
                    command=[sys.executable,'-u',str(scripts/scan.FILES[p]),'--worker','--gpu',str(args.gpu),'--amplitude','0.018',
                        '--intervention-tick',str(t),'--steps',str(t+100),'--output',str(folder)]
                    print(f'[SLOW] t={t*.05:.2f}s {p}, H=5.05s, attempt={attempt+1}',flush=True)
                    result=engine.run_worker(command,log,folder/'report.json',args.worker_timeout_s,heartbeat)
                    summary['attempts'].append(dict(tick=t,policy=p,output=str(folder),log=str(log),**result));save()
                    if result['timed_out']:
                        if attempt==0 and retry.retryable(result,log):continue
                        summary.update(status='worker_timeout' if result['cleanup_complete'] else 'cleanup_incomplete',current_job=None);save();return 2
                    report=read(folder/'report.json') if (folder/'report.json').exists() else {}
                    if result['returncode']==0 and report.get('status')=='counterfactual_complete':
                        if result['pid']!=report.get('fresh_process_pid'):raise ValueError('Worker PID mismatch')
                        evidence=scan.complete_evidence(folder,p,t,base,raw,helper)
                        evidence['independent_process_wall_s']=result['elapsed_s'];summary['new_complete_records']+=1;break
                    if p!='retreat' and report.get('status')=='execution_error' and report.get('error') in scan.GEOMETRY_GUARDS:
                        evidence=scan.geometry_unknown(folder,p,t,base,helper);summary['new_geometry_unknowns']+=1;break
                    summary.update(status='worker_error',error=report.get('error','Worker incomplete'),current_job=None);save();return 2
                row['policies'][p]=evidence;summary['current_job']=None;save()
                print(f"[SLOW] task_success={evidence['task_success']}, kind={evidence['kind']}",flush=True)
            summary['completed_times']+=1;save()
        summary.update(status='slow_library_coarse_scan_complete',current_job=None);save()
        print('[SLOW] Finished:',root/'library_brief.json',flush=True);return 0
    except KeyboardInterrupt:
        summary.update(status='interrupted',current_job=None);save();return 130
    except Exception as exc:
        summary.update(status='validation_error',error=str(exc),traceback=traceback.format_exc(),current_job=None);save();traceback.print_exc();return 1
    finally:signal.signal(signal.SIGTERM,previous_signal)


if __name__=='__main__':raise SystemExit(main())
