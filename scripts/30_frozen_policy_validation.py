#!/usr/bin/env python3
"""Frozen V1/V2 validation on two nominal motions not used for gate tuning.

Reuses existing P0 baselines at amplitudes .018 and .036, in the same geometry.
Two predeclared intervention fractions per motion; fixed H=5.05s. No tuning,
new stochastic trials, full-library boundary inference or formal Pilot Go.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import sys
import traceback

V1_SHA='a428337cc1a036377828a71925058cb245c27a15c0e18f3e4f16ce70630c0cdd'
V2_SHA='d7a18030747b8e3f6e4b0d5293f9d975967dc01b2bb32cb673ad29baabf5a7df'
BASELINE_SHA='c91879d4e9ccafdbecd28f91f629c5b701cbe03a07c387f5186127fd7d565de4'
AMPLITUDES=(.018,.036)
FRACTIONS=(.4,.7)


def read(path):return json.loads(Path(path).read_text())


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path,name):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def plan(matrix,engine,gpu):
    if matrix['status']!='prefix_matrix_pass' or matrix['worker_sha256']!=BASELINE_SHA:
        raise ValueError('Need the passing original P0 full matrix')
    rows=[]
    for amp in AMPLITUDES:
        cases=[c for c in matrix['cases'] if abs(c['normalized_push_command']-amp)<1e-12]
        if len(cases)!=1 or not cases[0]['case_pass']:raise ValueError('Missing validated amplitude case')
        c=cases[0]
        if len(c['trials'])!=5:raise ValueError('Expected five P0 records per motion')
        folder=Path(c['trials'][0]['path']).resolve()
        baseline=engine.read_trial(folder,BASELINE_SHA,gpu,amp)
        if baseline['report']['reference_task_outcome']['drop_tick']!=c['drop_ticks'][0]:raise ValueError('Changed nominal event')
        drop=baseline['report']['reference_task_outcome']['drop_tick']
        ticks=[int(drop*f) for f in FRACTIONS]
        if len(set(ticks))!=2 or not all(0<t<drop for t in ticks):raise ValueError('Invalid predetermined intervention grid')
        for fraction,t in zip(FRACTIONS,ticks):
            rows.append(dict(case_id=c['case_id'],amplitude=amp,baseline=str(folder),nominal_drop_tick=drop,
                             nominal_drop_time_s=drop*.05,fraction=fraction,intervention_tick=t,
                             intervention_time_s=t*.05,end_tick=t+101,recovery_steps=101,
                             recovery_window_s=5.05,steps_argument=t+100))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--matrix',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--worker-timeout-s',type=float,default=300.)
    p.add_argument('--plan-only',action='store_true')
    a=p.parse_args()
    if a.worker_timeout_s<60:p.error('Use timeout >=60s')
    root=a.output.resolve();matrix_path=a.matrix.resolve()
    if matrix_path.is_dir():matrix_path=matrix_path/'matrix_summary.json'
    if root.exists():p.error('Choose a fresh output directory; existing results are not overwritten')
    if root==matrix_path.parent or matrix_path.parent in root.parents:p.error('Keep outputs separate from the source matrix')
    scripts=Path(__file__).resolve().parent
    helper=load(scripts/'20_regrasp_budget_probe.py','frozen_v1_helpers')
    audit=load(scripts/'21_fixed_budget_evidence_audit.py','frozen_evidence_helpers')
    engine=load(scripts/'22_prefix_episode_matrix.py','frozen_supervisor')
    paired=load(scripts/'29_release_gate_probe.py','frozen_pair_helpers')
    v1=scripts/'20_regrasp_budget_probe.py';v2=scripts/'28_release_gate_worker.py'
    if sha(v1)!=V1_SHA or sha(v2)!=V2_SHA or v2.read_text()!=paired.expected_worker(v1.read_text()):
        raise ValueError('Frozen policy version changed; do not tune validation data')
    matrix=read(matrix_path);grid=plan(matrix,engine,a.gpu)
    # Loading the plan above validates all baseline files before launching any GPU work.
    sources={row['baseline']:(read(Path(row['baseline'])/'report.json'),read(Path(row['baseline'])/'reference.json')) for row in grid}
    for report,trace in sources.values():
        computed=helper.task_outcome(trace['states'],report['task_definition'])
        if any(computed[k]!=report['reference_task_outcome'][k] for k in ['drop_tick','safe_within_horizon','completed_at_horizon','safe_and_completed']):
            raise ValueError('Raw baseline outcome differs from the recorded nominal event')
    root.mkdir(parents=True)
    frozen=dict(policy_versions={'v1':V1_SHA,'v2':V2_SHA},baseline_worker_sha256=BASELINE_SHA,
        controller_source_sha256=sha(scripts/'29_release_gate_probe.py'),
        amplitudes=list(AMPLITUDES),intervention_fractions=list(FRACTIONS),
        rounding='floor(nominal_drop_tick * fraction)',recovery_steps=101,recovery_window_s=5.05,
        final_task_max_speed_m_s=.005,v1_lower_gate_m_s=.01,v2_lower_gate_m_s=.02,
        planned_pairs=grid,planned_worker_runs=8,
        development_motion_amplitude=.020,
        coverage_note='These two nominal motions were previously checked in P0; recovery-policy labels were not used for this gate tuning. Same scene and geometry, not unseen rooms or stochastic recovery trials.')
    (root/'validation_plan.json').write_text(json.dumps(frozen,indent=2))
    summary=dict(status='plan_ready' if a.plan_only else 'running',scope=frozen['coverage_note'],
        matrix_source=str(matrix_path),gpu=a.gpu,policy_versions=frozen['policy_versions'],
        planned_pairs=4,planned_worker_runs=8,completed_pairs=0,completed_worker_runs=0,
        recovery_window_s=5.05,attempts=[],current_job=None,rows=[],
        notice='Frozen-policy validation; V2 failures and regressions are retained. No parameter updates, probability estimates, full library curve or PNR inferred.')
    def save():
        tmp=root/'validation_summary.json.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(root/'validation_summary.json')
        brief={k:v for k,v in summary.items() if k!='rows'}
        brief['points']=[{k:v for k,v in row.items() if k not in ['v1_validation','v2_validation','prechange_comparison','v1_outcome','v2_outcome']} for row in summary['rows']]
        (root/'validation_brief.json').write_text(json.dumps(brief,indent=2))
    save()
    print('[VALIDATE] Frozen grid:',[(r['amplitude'],r['intervention_time_s']) for r in grid],flush=True)
    if a.plan_only:print('[VALIDATE] Plan only; no worker launched',flush=True);return 0
    def terminate(signum,frame):raise KeyboardInterrupt('Parent received termination signal')
    previous=signal.signal(signal.SIGTERM,terminate)
    try:
        for item in grid:
            amp=item['amplitude'];t=item['intervention_tick'];baseline,reference=sources[item['baseline']]
            collected={}
            for version,worker,expected_sha in [('v1',v1,V1_SHA),('v2',v2,V2_SHA)]:
                for attempt in range(2):
                    label=f"{item['case_id']}_t{t:03d}_{version}"+('_retry1' if attempt else '')
                    folder=root/label;log=root/(label+'.log')
                    summary['current_job']=dict(case_id=item['case_id'],tick=t,version=version,attempt=attempt+1,output=str(folder),log=str(log));save()
                    def heartbeat(update):summary['current_job'].update(update);save()
                    print(f'[VALIDATE] amp={amp:.3f}, t={t*.05:.2f}s, policy={version}, H=5.05s, attempt={attempt+1}',flush=True)
                    command=[sys.executable,'-u',str(worker),'--worker','--gpu',str(a.gpu),'--amplitude',str(amp),
                             '--intervention-tick',str(t),'--steps',str(t+100),'--output',str(folder)]
                    result=engine.run_worker(command,log,folder/'report.json',a.worker_timeout_s,heartbeat)
                    summary['attempts'].append(dict(case_id=item['case_id'],tick=t,version=version,output=str(folder),log=str(log),**result));save()
                    if result['timed_out']:
                        if attempt==0 and paired.retryable(result,log):continue
                        summary.update(status='worker_timeout' if result['cleanup_complete'] else 'timeout_cleanup_incomplete',current_job=None);save();return 2
                    report=read(folder/'report.json') if (folder/'report.json').exists() else {}
                    if result['returncode']!=0 or report.get('status')!='counterfactual_complete':
                        summary.update(status=report.get('status','worker_error'),error=report.get('error','Worker incomplete'),
                                       failed_log=str(log),failed_output=str(folder),current_job=None);save();return 2
                    break
                if version=='v1':
                    if report['fresh_process_pid']!=result['pid'] or report['steps']!=t+100 or abs(report['post_intervention_budget_s']-5.05)>1e-10 or abs(report['task_definition']['evaluation_horizon_s']-(t+101)*.05)>1e-10:
                        raise ValueError('V1 worker PID/recovery horizon mismatch')
                    evidence=audit.evaluate(helper,folder,t,'budget_regrasp',{'budget_regrasp':expected_sha},baseline,reference)
                    if evidence['kind']!='complete_observed_window':raise ValueError('V1 did not cover requested window')
                    outcome=evidence['endpoint_outcome'];validation=evidence
                else:
                    report,trace,validation,outcome=paired.validate_new(helper,folder,expected_sha,collected['v1']['report'],baseline,reference,t,result['pid'])
                collected[version]=dict(folder=folder,report=report,validation=validation,outcome=outcome,
                    full_functionality=outcome['safe_and_completed'] and helper.complete_functionality(report),wall_s=result['elapsed_s'])
                summary['completed_worker_runs']+=1
                # Keep a completed V1 even if the subsequent V2 launch fails.
                summary['current_job'].update(validated_record=True,task_success=outcome['safe_and_completed']);save()
            causal=paired.prechange_comparison(helper,collected['v1']['folder'],collected['v2']['folder'],t)
            x,y=collected['v1'],collected['v2'];xs=x['outcome']['safe_and_completed'];ys=y['outcome']['safe_and_completed']
            summary['rows'].append(dict(case_id=item['case_id'],amplitude=amp,baseline=item['baseline'],time_s=t*.05,
                intervention_tick=t,fraction=item['fraction'],nominal_drop_time_s=item['nominal_drop_time_s'],
                v1_success=xs,v2_success=ys,v2_improves_this_pair=not xs and ys,v2_regresses_this_pair=xs and not ys,
                v1_full_functionality=x['full_functionality'],v2_full_functionality=y['full_functionality'],
                v1_phase=x['report']['physical_regrasp']['final_phase'],v2_phase=y['report']['physical_regrasp']['final_phase'],
                v1_failure=x['report']['physical_regrasp'].get('failure'),v2_failure=y['report']['physical_regrasp'].get('failure'),
                v1_source=str(x['folder']),v2_source=str(y['folder']),v1_wall_s=x['wall_s'],v2_wall_s=y['wall_s'],
                v1_validation=x['validation'],v2_validation=y['validation'],prechange_comparison=causal,
                v1_outcome=x['outcome'],v2_outcome=y['outcome']))
            summary.update(completed_pairs=len(summary['rows']),current_job=None);save()
            print(f'[VALIDATE] Pair complete: V1={xs}, V2={ys}',flush=True)
        summary.update(status='frozen_validation_complete',
            v1_observed_success_pairs=sum(r['v1_success'] for r in summary['rows']),
            v2_observed_success_pairs=sum(r['v2_success'] for r in summary['rows']),
            improved_pairs=sum(r['v2_improves_this_pair'] for r in summary['rows']),
            regressed_pairs=sum(r['v2_regresses_this_pair'] for r in summary['rows']))
        save();print('[VALIDATE] Finished:',root/'validation_brief.json',flush=True);return 0
    except KeyboardInterrupt:
        summary.update(status='interrupted',current_job=None);save();return 130
    except Exception as exc:
        summary.update(status='validation_or_driver_error',error=str(exc),traceback=traceback.format_exc(),current_job=None);save();traceback.print_exc();return 1
    finally:signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':raise SystemExit(main())
