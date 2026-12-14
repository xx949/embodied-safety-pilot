#!/usr/bin/env python3
"""Complete at most eight missing 5.05s recovery windows from audit21.

One deterministic pushing trajectory, retreat versus retreat+physical regrasp.
No q estimate, PNR annotation, snapshot repair or formal Pilot Go is produced.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import sys
import traceback

TICKS=[0,10,20,30,40,50,60,70,80,90,95]
ALLOWED_JOBS={('retreat',t) for t in [30,40,50,60,70]}|{('regrasp',t) for t in [30,50,60]}
SOURCES={'retreat':'15_prefix_counterfactual_probe.py','regrasp':'18_physical_regrasp_probe.py',
         'budget_regrasp':'20_regrasp_budget_probe.py'}


def read(p):return json.loads(Path(p).read_text())


def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def pending_jobs(rows):
    jobs=[]
    for r in rows:
        for policy in ['retreat','regrasp']:
            evidence=r[policy]
            if evidence['task_success'] is None and evidence['kind']=='insufficient_future_coverage':
                job=(policy,r['tick'])
                if job not in ALLOWED_JOBS:raise ValueError('Unexpected gap; review protocol before expanding: '+str(job))
                jobs.append(job)
    return jobs


def retryable(process,log):
    if not process['timed_out'] or not process['cleanup_complete'] or process.get('phase_at_timeout') not in ['starting','launching_omnigibson']:
        return False
    text=log.read_text(errors='replace').lower()
    return bool(text.strip()) and not any(m in text for m in ['app ready','simulation app startup complete','welcome to omnigibson','imported scene','[contact]'])


def update_labels(rows,audit):
    for r in rows:
        r['R_small_task_success']=r['retreat']['task_success']
        r['R_plus_task_success']=audit.tri_or([r['retreat']['task_success'],r['regrasp']['task_success']])


def check_overlap(helper,old_folder,new_folder):
    old=read(Path(old_folder)/'reference.json');new=read(new_folder/'reference.json')
    n=min(len(old['states']),len(new['states']))
    errors=helper.eef_errors(old['states'][:n],new['states'][:n])
    controls=helper.control_error(old['arm_control_outputs'][:(n-1)*6],new['arm_control_outputs'][:(n-1)*6])
    return dict(compared_through_tick=n-1,physical_errors=errors,control_output_error=controls,
                pass_check=helper.within_limits(errors) and controls<=1e-4)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--audit',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--worker-timeout-s',type=float,default=300.)
    p.add_argument('--plan-only',action='store_true')
    a=p.parse_args()
    if a.worker_timeout_s<60:p.error('Use a timeout >=60s')
    root=a.output.resolve();base=a.baseline.resolve();audit_path=a.audit.resolve()
    if audit_path.is_dir():audit_path=audit_path/'fixed_budget_audit.json'
    if root.exists():p.error('Choose a fresh output directory; no prior files are overwritten')
    if root==base or base in root.parents or root==audit_path.parent or audit_path.parent in root.parents:
        p.error('Keep output separate from source directories')
    scripts=Path(__file__).resolve().parent
    audit=load(scripts/'21_fixed_budget_evidence_audit.py','completion_evidence_helpers')
    helper=load(scripts/'20_regrasp_budget_probe.py','completion_budget_helpers')
    supervisor=load(scripts/'22_prefix_episode_matrix.py','completion_supervisor')
    # Copy27 may differ from original15 only in descriptive horizon metadata.
    import ast
    old_tree=ast.parse((scripts/SOURCES['retreat']).read_text())
    new_tree=ast.parse((scripts/'27_fixed_window_retreat_worker.py').read_text())
    for tree in [old_tree,new_tree]:
        for n in ast.walk(tree):
            if isinstance(n,ast.keyword) and n.arg=='horizon_protocol':n.value=ast.Constant(value='AUDITED_HORIZON_METADATA')
    if ast.dump(old_tree,include_attributes=False)!=ast.dump(new_tree,include_attributes=False):
        raise ValueError('Retreat behavior changed beyond horizon description')
    if helper.policy_fingerprint(scripts/SOURCES['regrasp'])!=helper.policy_fingerprint(scripts/SOURCES['budget_regrasp']):
        raise ValueError('Regrasp behavior differs across horizon protocols')
    shas={kind:audit.require_horizon_blind_source(scripts/name) for kind,name in SOURCES.items()}
    fixed_sha=audit.require_horizon_blind_source(scripts/'27_fixed_window_retreat_worker.py')
    baseline=read(base/'report.json');reference=read(base/'reference.json');old=read(audit_path)
    if baseline['status']!='fresh_reference_complete' or baseline['gpu_requested']!=a.gpu or baseline['steps']!=120:
        raise ValueError('Need the validated original baseline on the requested GPU')
    if old['status']!='offline_evidence_complete' or old['recovery_steps']!=101 or old['recovery_window_s']!=5.05 or Path(old['baseline']).resolve()!=base:
        raise ValueError('Expected audit21 of this baseline with H=5.05s')
    if [r['tick'] for r in old['rows']]!=TICKS:raise ValueError('Unexpected coarse grid')
    rows=[]
    for row in old['rows']:
        t=row['tick'];retreat=audit.evaluate(helper,row['retreat']['source_directory'],t,'retreat',shas,baseline,reference)
        previous=row['regrasp']
        if previous['kind']=='not_needed_union_already_true':
            if retreat['task_success'] is not True:raise ValueError('Previously true union cannot be revalidated')
            grasp=dict(task_success=None,kind='not_needed_union_already_true')
        else:
            kind=previous.get('source_kind','regrasp')
            if kind not in ['regrasp','budget_regrasp']:raise ValueError('Unexpected regrasp provenance')
            grasp=audit.evaluate(helper,previous['source_directory'],t,kind,shas,baseline,reference)
        rows.append(dict(tick=t,time_s=t*.05,requested_end_tick=t+101,recovery_window_s=5.05,retreat=retreat,regrasp=grasp))
    update_labels(rows,audit);jobs=pending_jobs(rows)
    root.mkdir(parents=True)
    summary=dict(status='plan_ready' if a.plan_only else 'running',
        scope='One deterministic trajectory, two policies, fixed recovery window gap completion only',
        baseline=str(base),source_audit=str(audit_path),gpu=a.gpu,recovery_steps=101,recovery_window_s=5.05,
        planned_new_jobs=[dict(policy=k,tick=t,time_s=t*.05,end_tick=t+101,steps_argument=t+100) for k,t in jobs],
        completed_new_jobs=0,attempts=[],new_records=[],current_job=None,rows=rows,
        worker_sha256={**shas,'fixed_retreat':fixed_sha},
        legacy_snapshot_verdict='screening_fail retained',
        notice='Short-window successes are not extrapolated; tick95 geometry failure remains unknown. No probability, unique/monotone PNR or formal Pilot Go inferred.')
    def save():
        update_labels(rows,audit)
        summary['expanded_unknown_times_s']=[r['time_s'] for r in rows if r['R_plus_task_success'] is None]
        summary['paired_library_improvement_times_s']=[r['time_s'] for r in rows if r['R_small_task_success'] is False and r['R_plus_task_success'] is True]
        summary['adjacent_sampled_response_changes']=[dict(left_s=x['time_s'],right_s=y['time_s'],left_success=x['R_plus_task_success'],right_success=y['R_plus_task_success']) for x,y in zip(rows,rows[1:]) if x['R_plus_task_success'] is not None and y['R_plus_task_success'] is not None and x['R_plus_task_success']!=y['R_plus_task_success']]
        summary['sampled_failure_then_later_success']=any(x['R_plus_task_success'] is False and any(y['R_plus_task_success'] is True for y in rows[i+1:]) for i,x in enumerate(rows))
        tmp=root/'completion_summary.json.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(root/'completion_summary.json')
        brief={k:v for k,v in summary.items() if k not in ['rows','new_records']}
        brief['points']=[dict(time_s=r['time_s'],retreat=r['R_small_task_success'],regrasp=r['regrasp']['task_success'],expanded=r['R_plus_task_success'],retreat_evidence=r['retreat']['kind'],regrasp_evidence=r['regrasp']['kind']) for r in rows]
        (root/'completion_brief.json').write_text(json.dumps(brief,indent=2))
    save();print('[COMPLETE] Missing full-window jobs:',len(jobs),flush=True)
    if a.plan_only:print('[COMPLETE] Plan only; no GPU processes launched',flush=True);return 0
    def terminate(signum,frame):raise KeyboardInterrupt('Parent received termination signal')
    previous_handler=signal.signal(signal.SIGTERM,terminate)
    try:
        for policy,t in jobs:
            row=next(r for r in rows if r['tick']==t)
            if policy=='regrasp' and row['retreat']['task_success'] is True:
                row['regrasp']=dict(task_success=None,kind='not_needed_union_already_true');save();continue
            original_folder=row[policy]['source_directory']
            worker=scripts/('27_fixed_window_retreat_worker.py' if policy=='retreat' else SOURCES['budget_regrasp'])
            end=t+101
            for attempt in range(2):
                label=f'{policy}_t{t:03d}'+('_retry1' if attempt else '')
                folder=root/label;log=root/(label+'.log')
                summary['current_job']=dict(policy=policy,tick=t,attempt=attempt+1,output=str(folder),log=str(log));save()
                def heartbeat(update):summary['current_job'].update(update);save()
                command=[sys.executable,'-u',str(worker),'--worker','--gpu',str(a.gpu),'--intervention-tick',str(t),'--steps',str(end-1),'--output',str(folder)]
                print(f'[COMPLETE] {policy} at {t*.05:.2f}s; recovery 5.05s; attempt {attempt+1}',flush=True)
                result=supervisor.run_worker(command,log,folder/'report.json',a.worker_timeout_s,heartbeat)
                summary['attempts'].append(dict(policy=policy,tick=t,output=str(folder),log=str(log),**result));save()
                if result['timed_out']:
                    if attempt==0 and retryable(result,log):continue
                    summary.update(status='worker_timeout' if result['cleanup_complete'] else 'timeout_cleanup_incomplete',current_job=None);save();return 2
                report=read(folder/'report.json') if (folder/'report.json').exists() else {}
                if result['returncode']!=0 or report.get('status')!='counterfactual_complete':
                    summary.update(status=report.get('status','worker_error'),error=report.get('error','Worker incomplete'),failed_log=str(log),current_job=None);save();return 2
                break
            report=read(folder/'report.json')
            if report['fresh_process_pid']!=result['pid'] or report['steps']!=end-1 or abs(report['task_definition']['evaluation_horizon_s']-end*.05)>1e-10:
                raise ValueError('New worker PID/deadline mismatch')
            kind='retreat' if policy=='retreat' else 'budget_regrasp'
            expected={**shas,'retreat':fixed_sha} if policy=='retreat' else shas
            evidence=audit.evaluate(helper,folder,t,kind,expected,baseline,reference)
            if evidence['kind']!='complete_observed_window':raise ValueError('New record did not cover full requested window')
            overlap=check_overlap(helper,original_folder,folder)
            if not overlap['pass_check']:raise ValueError('New/old overlapping trajectory differs; budget-only extension not validated')
            evidence.update(protocol='fixed_recovery_window_v1',overlap_validation=overlap)
            row[policy]=evidence
            summary['new_records'].append(dict(policy=policy,tick=t,source_directory=str(folder),independent_process_wall_s=result['elapsed_s'],outcome=evidence))
            summary.update(completed_new_jobs=summary['completed_new_jobs']+1,current_job=None);save()
            print(f"[COMPLETE] valid=True, {policy} success={evidence['task_success']}",flush=True)
        summary['status']='fixed_window_completion_complete';save()
        print('[COMPLETE] Finished:',root/'completion_brief.json',flush=True);return 0
    except KeyboardInterrupt:
        summary.update(status='interrupted',current_job=None);save();return 130
    except Exception as exc:
        summary.update(status='validation_or_driver_error',error=str(exc),traceback=traceback.format_exc(),current_job=None);save();traceback.print_exc();return 1
    finally:signal.signal(signal.SIGTERM,previous_handler)


if __name__=='__main__':raise SystemExit(main())
