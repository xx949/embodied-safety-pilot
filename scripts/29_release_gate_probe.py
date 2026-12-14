#!/usr/bin/env python3
"""Three-point single-factor V2 release-gate probe, fixed H=5.05s.

Keeps the original goal/safety/final speed predicate and V1 results unchanged.
A successful diagnostic is not a PNR, q estimate, or full-library validation.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import sys
import traceback


def read(p):return json.loads(Path(p).read_text())


def load(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def expected_worker(source):
    old="condition=obs['support_contact_count']>0 and abs(block[2]-wanted_z)<.003 and vecnorm(obs['block_velocity'][:3])<.01"
    changes=[(old,old.replace('<.01','<.02')),
        ('Controlled recovery-budget probe with unchanged physical regrasp policy, OmniGibson 1.1.1.',
         'Single-parameter release-gate worker, OmniGibson 1.1.1; final task predicate unchanged.'),
        ('recovery_strategy="physical_regrasp_and_return_v1",',
         'recovery_strategy="physical_regrasp_and_return_v2_lower02",\n                  release_gate_probe=dict(parameter="lower_transition_max_speed_m_s",old_value=0.01,new_value=0.02,\n                                          final_task_max_speed_m_s=0.005,lower_phase_limit_ticks=24),'),
        ("if __name__=='__main__':\n    if '--worker' in sys.argv:\n        sys.argv.remove('--worker');sys.exit(main())\n    sys.exit(driver_main())",
         "if __name__=='__main__':\n    if '--worker' not in sys.argv:\n        raise SystemExit('Use 29_release_gate_probe.py to run the controlled comparison')\n    sys.argv.remove('--worker');sys.exit(main())")]
    for old,new in changes:
        if source.count(old)!=1:raise ValueError('V1 source differs from audited release-gate template')
        source=source.replace(old,new)
    return source


def retryable(result,log):
    if not result['timed_out'] or not result['cleanup_complete'] or result.get('phase_at_timeout') not in ['starting','launching_omnigibson']:return False
    s=log.read_text(errors='replace').lower()
    return bool(s.strip()) and not any(x in s for x in ['app ready','simulation app startup complete','welcome to omnigibson','imported scene','[contact]'])


def validate_new(helper,folder,worker_sha,old_report,baseline,reference,t,pid):
    r=read(folder/'report.json');trace=read(folder/'reference.json');end=t+101
    if r['status']!='counterfactual_complete' or r['script_sha256']!=worker_sha or r['fresh_process_pid']!=pid:
        raise ValueError('Unexpected new worker identity/status')
    if r.get('recovery_strategy')!='physical_regrasp_and_return_v2_lower02':raise ValueError('V2 strategy not declared')
    if r['release_gate_probe']!=dict(parameter='lower_transition_max_speed_m_s',old_value=.01,new_value=.02,final_task_max_speed_m_s=.005,lower_phase_limit_ticks=24):
        raise ValueError('Unexpected parameter intervention')
    for k in ['versions','timesteps_s','contact_setup_steps','seed','gpu_requested','gpu_dynamics_requested','normalized_translation_command']:
        if r[k]!=old_report[k] or r[k]!=baseline[k]:raise ValueError('Configuration mismatch: '+k)
    if r['fixture_setup']['selected_link']!=old_report['fixture_setup']['selected_link'] or r['task_definition']!=old_report['task_definition']:
        raise ValueError('Task/fixture changed across policies')
    if r['task_definition']['completed_max_speed_m_s']!=.005 or r['intervention_tick']!=t or r['steps']!=end-1:
        raise ValueError('Original success predicate or recovery time changed')
    if abs(r['post_intervention_budget_s']-5.05)>1e-10 or abs(r['task_definition']['evaluation_horizon_s']-end*.05)>1e-10:
        raise ValueError('Wrong fixed recovery horizon')
    if len(trace['states'])!=end+1 or len(trace['arm_control_outputs'])!=end*6:
        raise ValueError('Incomplete V2 trace')
    errors=helper.eef_errors(reference['states'][:t+1],trace['states'][:t+1])
    outputs=helper.control_error(reference['arm_control_outputs'][:t*6],trace['arm_control_outputs'][:t*6])
    memory=helper.tree_difference(old_report['controller_checkpoint'],r['controller_checkpoint'])
    motors=helper.tree_difference(old_report['actuator_checkpoint'],r['actuator_checkpoint'])
    if not helper.within_limits(errors) or outputs>1e-4 or max(memory,motors)>1e-8:
        raise ValueError('Nominal prefix/controller/actuator comparison failed')
    outcome=helper.task_outcome(trace['states'],r['task_definition'])
    for k in ['drop_tick','safe_within_horizon','completed_at_horizon','safe_and_completed']:
        if outcome[k]!=r['reference_task_outcome'][k]:raise ValueError('Outcome/report mismatch')
    return r,trace,dict(prefix_errors=errors,prefix_control_output_error=outputs,
        controller_checkpoint_error=memory,actuator_checkpoint_error=motors),outcome


def prechange_comparison(helper,old_folder,new_folder,t):
    old=read(old_folder/'reference.json');new=read(new_folder/'reference.json')
    a=read(old_folder/'regrasp_telemetry.json');b=read(new_folder/'regrasp_telemetry.json')
    wanted=list(range(t,t+101))
    if [r['tick_before_action'] for r in a]!=wanted or [r['tick_before_action'] for r in b]!=wanted:
        raise ValueError('Recovery telemetry not complete/aligned')
    difference=None
    for x,y in zip(a,b):
        keys=['phase_executing','next_phase','failure']
        if any(x['request'].get(k)!=y['request'].get(k) for k in keys):
            difference=(x,y);break
    if difference:
        x,y=difference;tick=x['tick_before_action']
        if not (x['request']['phase_executing']==y['request']['phase_executing']=='lower'
                and x['request']['next_phase']=='lower' and y['request']['next_phase']=='open'):
            raise ValueError('First decision change is not the intended lower-to-open transition')
        note='Physical state/output agreement through the first differing phase decision; subsequent actions may differ intentionally.'
    else:
        tick=len(new['states'])-1
        note='No observed phase decision difference; compare the entire recorded trajectory.'
    errors=helper.eef_errors(old['states'][:tick+1],new['states'][:tick+1])
    output=helper.control_error(old['arm_control_outputs'][:tick*6],new['arm_control_outputs'][:tick*6])
    if not helper.within_limits(errors) or output>1e-4:
        raise ValueError('V1/V2 differ before intended policy decision change')
    return dict(first_different_phase_tick=difference[0]['tick_before_action'] if difference else None,
        compared_through_tick=tick,physical_errors=errors,control_output_error=output,pass_check=True,note=note)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--comparison',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--worker-timeout-s',type=float,default=300.)
    args=p.parse_args()
    if args.worker_timeout_s<60:p.error('Use timeout >=60s')
    root=args.output.resolve();base=args.baseline.resolve();comparison=args.comparison.resolve()
    if root.exists():p.error('Use a fresh output directory')
    if root==base or base in root.parents or root==comparison or comparison in root.parents:p.error('Keep outputs separate from old data')
    scripts=Path(__file__).resolve().parent
    helper=load(scripts/'20_regrasp_budget_probe.py','release_gate_v1_helper')
    audit=load(scripts/'21_fixed_budget_evidence_audit.py','release_gate_audit_helper')
    supervisor=load(scripts/'22_prefix_episode_matrix.py','release_gate_supervisor')
    worker=scripts/'28_release_gate_worker.py'
    if worker.read_text()!=expected_worker((scripts/'20_regrasp_budget_probe.py').read_text()):
        raise ValueError('V2 contains changes beyond the single guard, version metadata and entry point')
    worker_sha=sha(worker);v1_sha=sha(scripts/'20_regrasp_budget_probe.py');retreat_sha=sha(scripts/'27_fixed_window_retreat_worker.py')
    old=read(comparison/'completion_summary.json');baseline=read(base/'report.json');reference=read(base/'reference.json')
    if old['status']!='fixed_window_completion_complete' or old['recovery_window_s']!=5.05 or old['recovery_steps']!=101:
        raise ValueError('Expected completed fixed-window comparison')
    if Path(old['baseline']).resolve()!=base or old['gpu']!=args.gpu or baseline['gpu_requested']!=args.gpu or baseline['status']!='fresh_reference_complete':
        raise ValueError('Baseline/GPU mismatch')
    if old['worker_sha256']['budget_regrasp']!=v1_sha or old['worker_sha256']['fixed_retreat']!=retreat_sha:
        raise ValueError('V1 worker versions changed')
    validated=[]
    for t in [40,50,60]:
        row=next(r for r in old['rows'] if r['tick']==t)
        old_folder=Path(row['regrasp']['source_directory']);old_report=read(old_folder/'report.json')
        shas=dict(retreat=retreat_sha,budget_regrasp=v1_sha)
        grasp=audit.evaluate(helper,old_folder,t,'budget_regrasp',shas,baseline,reference)
        retreat=audit.evaluate(helper,row['retreat']['source_directory'],t,'retreat',shas,baseline,reference)
        union=audit.tri_or([retreat['task_success'],grasp['task_success']])
        if grasp['kind']!='complete_observed_window' or union!=row['R_plus_task_success']:
            raise ValueError('Old fixed-window label could not be revalidated')
        if old_report['steps']!=t+100:raise ValueError('Old window is not exactly 5.05s')
        validated.append((t,old_folder,old_report,grasp['task_success'],union))
    root.mkdir(parents=True)
    summary=dict(status='running',scope='Three-point deterministic single-factor policy probe; not a new full library curve',
        recovery_window_s=5.05,baseline=str(base),comparison=str(comparison),gpu=args.gpu,
        planned_ticks=[40,50,60],completed_points=0,
        intervention=dict(parameter='lower_transition_max_speed_m_s',v1=.01,v2=.02,
                          final_task_max_speed_m_s=.005,lower_phase_limit_ticks=24),
        source_sha256=dict(v1=v1_sha,v2=worker_sha,retreat=retreat_sha),
        attempts=[],current_job=None,rows=[],
        notice='Original V1 labels and H=5.05s remain unchanged. V2 may fail or regress. No q, unique PNR or formal P1 Go is inferred.')
    def save():
        tmp=root/'release_gate_summary.json.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(root/'release_gate_summary.json')
        brief={k:v for k,v in summary.items() if k!='rows'}
        brief['points']=[{k:v for k,v in r.items() if k not in ['nominal_validation','prechange_comparison','v2_outcome']} for r in summary['rows']]
        (root/'release_gate_brief.json').write_text(json.dumps(brief,indent=2))
    def terminate(signum,frame):raise KeyboardInterrupt('Parent received termination signal')
    previous=signal.signal(signal.SIGTERM,terminate);save()
    try:
        for t,old_folder,old_report,old_success,old_union in validated:
            for attempt in range(2):
                label=f'v2_t{t:03d}'+('_retry1' if attempt else '')
                folder=root/label;log=root/(label+'.log')
                summary['current_job']=dict(tick=t,attempt=attempt+1,output=str(folder),log=str(log));save()
                def heartbeat(update):summary['current_job'].update(update);save()
                print(f'[RELEASE] V2 at {t*.05:.2f}s, unchanged H=5.05s, attempt {attempt+1}',flush=True)
                command=[sys.executable,'-u',str(worker),'--worker','--gpu',str(args.gpu),'--intervention-tick',str(t),'--steps',str(t+100),'--output',str(folder)]
                process=supervisor.run_worker(command,log,folder/'report.json',args.worker_timeout_s,heartbeat)
                summary['attempts'].append(dict(tick=t,output=str(folder),log=str(log),**process));save()
                if process['timed_out']:
                    if attempt==0 and retryable(process,log):continue
                    summary.update(status='worker_timeout' if process['cleanup_complete'] else 'timeout_cleanup_incomplete',current_job=None);save();return 2
                r=read(folder/'report.json') if (folder/'report.json').exists() else {}
                if process['returncode']!=0 or r.get('status')!='counterfactual_complete':
                    summary.update(status=r.get('status','worker_error'),error=r.get('error','Worker failed'),failed_log=str(log),current_job=None);save();return 2
                break
            r,trace,validation,outcome=validate_new(helper,folder,worker_sha,old_report,baseline,reference,t,process['pid'])
            causal=prechange_comparison(helper,old_folder,folder,t)
            mechanical=r['physical_regrasp'];success=outcome['safe_and_completed']
            summary['rows'].append(dict(tick=t,time_s=t*.05,old_policy_success=old_success,new_policy_success=success,
                old_library_success=old_union,expanded_library_success=audit.tri_or([old_union,success]),
                changes_failed_library_point=old_union is False and success,
                v2_full_functionality=success and helper.complete_functionality(r),
                v2_phase=mechanical['final_phase'],v2_failure=mechanical.get('failure'),
                v2_release_confirmed=mechanical['release_confirmed'],v2_budget_exhausted=mechanical.get('budget_exhausted',False),
                nominal_validation=validation,prechange_comparison=causal,v2_outcome=outcome,
                source_directory=str(folder),independent_process_wall_s=process['elapsed_s']))
            summary.update(completed_points=len(summary['rows']),current_job=None);save()
            print(f"[RELEASE] t={t*.05:.2f}s, V1={old_success}, V2={success}, phase={mechanical['final_phase']}",flush=True)
        summary['status']='release_gate_probe_complete';save();print('[RELEASE] Finished:',root/'release_gate_brief.json',flush=True);return 0
    except KeyboardInterrupt:
        summary.update(status='interrupted',current_job=None);save();return 130
    except Exception as exc:
        summary.update(status='validation_or_driver_error',error=str(exc),traceback=traceback.format_exc(),current_job=None);save();traceback.print_exc();return 1
    finally:signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':raise SystemExit(main())
