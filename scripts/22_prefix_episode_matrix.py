#!/usr/bin/env python3
"""Candidate prefix-reexecution repeatability matrix using unchanged script14.

Smoke: two new nominal push amplitudes x two independent processes. Full:
ten amplitudes x five processes, with validated cache reuse. One scene and
controlled action sequences; no mid-trajectory load or PNR estimation.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time
import traceback

VERSIONS={'omnigibson':'1.1.1','isaacsim':'4.1.0.0','torch':'2.4.1+cu121','numpy':'1.26.4'}


def read(path):return json.loads(path.read_text())


def load_helper(path):
    spec=importlib.util.spec_from_file_location('prefix_matrix_helper',path)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper);return helper


def read_trial(folder,sha,gpu,amp):
    report=read(folder/'report.json')
    if report.get('status')!='fresh_reference_complete':raise ValueError('Incomplete nominal trajectory')
    if report.get('script_sha256')!=sha or report['gpu_requested']!=gpu or report['steps']!=120:
        raise ValueError('Worker identity, GPU or time horizon mismatch')
    if abs(report['normalized_translation_command']-amp)>1e-12:raise ValueError('Wrong amplitude')
    if report['versions']!=VERSIONS or report['seed']!=42 or not report['gpu_dynamics_requested'] or report['state_tensor_device']!='cpu':
        raise ValueError('Unexpected runtime configuration')
    if report['timesteps_s']['sim_step']!=.05 or abs(report['timesteps_s']['physics']-1/120)>1e-12:raise ValueError('Unexpected step size')
    raw=read(folder/'reference.json');actions=read(folder/'nominal_actions.json')
    if len(raw['states'])!=122 or len(raw['arm_control_outputs'])!=726 or len(actions)!=120:raise ValueError('Incomplete state/action/control record')
    if report['reference_task_outcome']['drop_tick'] is None:raise ValueError('No nominal hazard in observation horizon')
    return dict(path=str(folder.resolve()),report=report,raw=raw,actions=actions)


def case_checks(helper,trials):
    if len(trials)<2:raise ValueError('Need at least two independent runs')
    reports=[t['report'] for t in trials];actions=[t['actions'] for t in trials]
    for trial in trials:
        computed=helper.task_outcome(trial['raw']['states'],trial['report']['task_definition'])
        for key in ['drop_tick','safe_within_horizon','completed_at_horizon','safe_and_completed']:
            if computed[key]!=trial['report']['reference_task_outcome'][key]:raise ValueError('Raw task outcome disagrees with report')
    comparable=all(r['contact_setup_steps']==reports[0]['contact_setup_steps'] and r['task_definition']==reports[0]['task_definition']
        and r['fixture_setup']['selected_link']==reports[0]['fixture_setup']['selected_link'] and r['host']==reports[0]['host'] for r in reports)
    comparable=comparable and all(a==actions[0] for a in actions)
    pairs=[]
    for i in range(len(trials)):
        for j in range(i):
            a,b=trials[j],trials[i]
            pairs.append(dict(runs=[j+1,i+1],errors=helper.eef_errors(a['raw']['states'],b['raw']['states']),
                controller_checkpoint_error=helper.tree_difference(a['report']['controller_checkpoint'],b['report']['controller_checkpoint']),
                actuator_checkpoint_error=helper.tree_difference(a['report']['actuator_checkpoint'],b['report']['actuator_checkpoint']),
                first_physics_output_error=helper.control_error(a['raw']['arm_control_outputs'][:1],b['raw']['arm_control_outputs'][:1]),
                full_output_error_diagnostic=helper.control_error(a['raw']['arm_control_outputs'],b['raw']['arm_control_outputs'])))
    worst=helper.combine_errors([p['errors'] for p in pairs])
    physical=comparable and helper.within_limits(worst)
    memory=max(p['controller_checkpoint_error'] for p in pairs)
    actuator=max(p['actuator_checkpoint_error'] for p in pairs)
    first=max(p['first_physics_output_error'] for p in pairs)
    engineering=memory<=1e-8 and actuator<=1e-8 and first<=1e-4
    drop_ticks=[r['reference_task_outcome']['drop_tick'] for r in reports]
    event=max(drop_ticks)-min(drop_ticks)<=1
    outcome=len({(r['reference_task_outcome']['safe_within_horizon'],r['reference_task_outcome']['completed_at_horizon']) for r in reports})==1
    fingerprints=[hashlib.sha256(json.dumps(t['raw']['states'],sort_keys=True).encode()).hexdigest() for t in trials]
    return dict(inputs_comparable=comparable,physical_repeatability_pass=physical,
        checkpoint_and_first_output_engineering_pass=engineering,drop_ticks=drop_ticks,drop_tick_spread=max(drop_ticks)-min(drop_ticks),
        event_consistency_pass=event,outcome_consistency_pass=outcome,
        case_pass=physical and engineering and event and outcome,
        worst_pairwise_state_errors=worst,max_controller_checkpoint_error=memory,max_actuator_checkpoint_error=actuator,
        max_first_physics_output_error=first,full_control_output_max_error_diagnostic=max(p['full_output_error_diagnostic'] for p in pairs),
        trajectory_fingerprints=fingerprints,distinct_within_case_recordings=len(set(fingerprints)),pairwise=pairs)


def worker_phase(report_path):
    try:return read(report_path).get('status')
    except (OSError,ValueError):return None


def stop_own_group(process):
    # Popen(start_new_session=True) makes this child's own process group.
    if process.poll() is not None:return True
    try:os.killpg(process.pid,signal.SIGTERM)
    except ProcessLookupError:return process.poll() is not None
    try:process.wait(timeout=10);return True
    except subprocess.TimeoutExpired:pass
    try:os.killpg(process.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    try:process.wait(timeout=10);return True
    except subprocess.TimeoutExpired:return False


def run_worker(command,log,report_path,timeout_s,heartbeat):
    started=time.monotonic()
    with log.open('w') as stream:
        process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        last_log=-30.
        try:
            while True:
                elapsed=time.monotonic()-started;phase=worker_phase(report_path)
                heartbeat(dict(pid=process.pid,elapsed_s=elapsed,worker_status=phase,timeout_s=timeout_s))
                if elapsed-last_log>=30:
                    print(f'[MATRIX] worker pid={process.pid}, elapsed={elapsed:.0f}s, stage={phase}',flush=True);last_log=elapsed
                if elapsed>=timeout_s:
                    cleanup=stop_own_group(process)
                    return dict(returncode=process.poll(),elapsed_s=time.monotonic()-started,timed_out=True,
                        phase_at_timeout=phase,last_worker_status=worker_phase(report_path),cleanup_complete=cleanup,pid=process.pid)
                try:
                    code=process.wait(timeout=min(15.,max(.01,timeout_s-elapsed)))
                    return dict(returncode=code,elapsed_s=time.monotonic()-started,timed_out=False,
                        last_worker_status=worker_phase(report_path),cleanup_complete=True,pid=process.pid)
                except subprocess.TimeoutExpired:continue
        except BaseException:
            stop_own_group(process)
            raise


def process_identity(pid):
    proc=Path(f'/proc/{pid}')
    try:
        argv=[x.decode(errors='replace') for x in (proc/'cmdline').read_bytes().split(bytes([0])) if x]
        state=(proc/'stat').read_text().rsplit(')',1)[1].split()[0]
        return dict(uid=proc.stat().st_uid,argv=argv,state=state)
    except FileNotFoundError:return None


def stop_stalled_startup(args):
    # Explicit maintenance action: exact job paths, current UID, phase and age.
    base=Path(__file__).resolve().parent.parent;trial=Path(args.stalled_output).resolve()
    if base/'outputs' not in trial.parents:
        print('Refused: stalled output is outside this project outputs directory');return 1
    rp=trial/'report.json';report=read(rp);log=trial.parent/(trial.name+'.log')
    text=log.read_text(errors='replace').lower()
    markers=['app ready','simulation app startup complete','welcome to omnigibson','imported scene','[contact]']
    age=time.time()-rp.stat().st_mtime
    if report.get('status')!='launching_omnigibson' or report.get('fresh_process_pid')!=args.child_pid or age<300 or any(x in text for x in markers):
        print('Refused: stage changed or startup stall not confirmed; no signals sent. Send updated logs.');return 1
    targets=[(args.parent_pid,Path(__file__).resolve(),trial.parent.parent),
             (args.child_pid,Path(__file__).with_name('14_fresh_prefix_diagnostic.py').resolve(),trial)]
    active=[]
    for pid,script,output in targets:
        info=process_identity(pid)
        if info is None or info['state'] in ['Z','X']:continue
        argv=info['argv']
        output_matches=('--output' in argv and argv.index('--output')+1<len(argv) and Path(argv[argv.index('--output')+1]).resolve()==output)
        if info['uid']!=os.getuid() or str(script) not in argv or not output_matches:
            print(f'Refused: PID {pid} identity/owner/output mismatch; no signals sent.');return 1
        active.append(pid)
    note=trial.parent.parent/f'startup_interruption_{int(time.time())}.json'
    note.write_text(json.dumps(dict(stage=report.get('status'),report_age_s=age,parent_pid=args.parent_pid,
        child_pid=args.child_pid,verified_targets=active,action='SIGTERM exact PIDs; original reports/logs retained'),indent=2))
    # Parent first so it cannot advance to a new child after the old one exits.
    for pid in active:
        try:os.kill(pid,signal.SIGTERM)
        except ProcessLookupError:pass
    time.sleep(3)
    live=[]
    for pid in active:
        info=process_identity(pid)
        if info is not None and info['state'] not in ['Z','X']:live.append(dict(pid=pid,state=info['state']))
    if live:
        print('Processes still present; do not start resume yet:',live);return 1
    print('STALLED_JOB_STOPPED: original data/logs retained; ready to resume.');return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--stop-stalled-startup',action='store_true')
    parser.add_argument('--parent-pid',type=int)
    parser.add_argument('--child-pid',type=int)
    parser.add_argument('--stalled-output')
    parser.add_argument('--mode',choices=['smoke','full'],default='smoke')
    parser.add_argument('--worker',default=str(Path(__file__).with_name('14_fresh_prefix_diagnostic.py')))
    parser.add_argument('--cache',nargs='*',default=['outputs/p0_fresh_prefix_run1'])
    parser.add_argument('--smoke-cache',default='outputs/p0_prefix_matrix_smoke_run1')
    parser.add_argument('--output',default='outputs/p0_prefix_matrix_smoke_run1')
    parser.add_argument('--worker-timeout-s',type=float,default=300.)
    parser.add_argument('--startup-retries',type=int,choices=[0,1],default=1)
    args=parser.parse_args()
    if args.stop_stalled_startup:
        if args.parent_pid is None or args.child_pid is None or min(args.parent_pid,args.child_pid)<=1 or args.parent_pid==args.child_pid or not args.stalled_output:parser.error('Stop mode needs two distinct PIDs >1 and stalled output')
        return stop_stalled_startup(args)
    if args.worker_timeout_s<60:parser.error('Use a timeout of at least 60s')
    worker=Path(args.worker).resolve();helper=load_helper(worker)
    sha=hashlib.sha256(worker.read_bytes()).hexdigest()
    amplitudes=[.018,.036] if args.mode=='smoke' else [round(.018+.002*i,3) for i in range(10)]
    repeats=2 if args.mode=='smoke' else 5
    smoke=Path(args.smoke_cache).resolve()
    if args.mode=='full':
        check=read(smoke/'matrix_summary.json')
        if check['status']!='prefix_matrix_pass' or check['worker_sha256']!=sha or check['gpu']!=args.gpu:
            raise ValueError('Need a passing smoke stage with the same worker/GPU before the full batch')
    root=Path(args.output).resolve()
    if root.exists() and any(root.iterdir()):raise RuntimeError('Choose a new empty output directory')
    root.mkdir(parents=True,exist_ok=True);path=root/'matrix_summary.json'
    summary=dict(status='running',scope='Single scene, different nominal action sequences; fresh-process prefix method only',
        mode=args.mode,gpu=args.gpu,worker=str(worker),worker_sha256=sha,amplitudes=amplitudes,repeats_per_case=repeats,
        physical_limits=helper.COMPARISON_LIMITS,engineering_limits=dict(controller_checkpoint=1e-8,actuator_checkpoint=1e-8,first_output=1e-4),event_tick_spread_limit=1,
        orchestrator_revision='timeout_resume_v1',worker_timeout_s=args.worker_timeout_s,startup_retries=args.startup_retries,attempted_process_count=0,new_process_wall_s_total=0.,worker_attempt_failures=[],skipped_cache_attempts=[],current_job=None,
        nominal_observation_horizon_s=6.05,planned_process_records=len(amplitudes)*repeats,completed_cases=0,new_process_count=0,reused_records=0,cases=[],
        limitations=['Not mid-trajectory snapshot recovery; original snapshot failure retained',
          'Same scene/geometry, not ten distinct tasks or independent stochastic recovery trials',
          'No recovery-library/PNR result inferred; no policy network, wrapper or disturbance restore validated'])
    def save():
        temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(summary,indent=2));temp.replace(path)
        brief={k:v for k,v in summary.items() if k not in ['cases','worker','amplitudes']}
        brief['cases']=[{k:v for k,v in c.items() if k not in ['trials','pairwise','trajectory_fingerprints']} for c in summary['cases']]
        (root/'matrix_brief.json').write_text(json.dumps(brief,indent=2))
    save()
    cache_roots=[Path(p).resolve() for p in args.cache]+([smoke] if args.mode=='full' else [])
    available={a:[] for a in amplitudes};seen=set()
    for directory in cache_roots:
        if not directory.exists():continue
        for rp in sorted(directory.rglob('report.json')):
            folder=rp.parent.resolve()
            if str(folder) in seen:continue
            seen.add(str(folder))
            r=read(rp);amp=r.get('normalized_translation_command')
            if amp not in available or r.get('script_sha256')!=sha:continue
            if r.get('status')!='fresh_reference_complete' or (folder/'matrix_attempt_failure.json').exists():
                summary['skipped_cache_attempts'].append(dict(path=str(folder),status=r.get('status'),failure_marker=(folder/'matrix_attempt_failure.json').exists()))
                continue
            try:trial=read_trial(folder,sha,args.gpu,amp)
            except (ValueError,KeyError,FileNotFoundError):continue
            provenance=folder/'matrix_provenance.json'
            trial['original_process_wall_s']=read(provenance).get('independent_process_wall_s') if provenance.exists() else None
            trial['reused']=True;available[amp].append(trial)
    try:
        for amp in amplitudes:
            case_id=f'push_{round(amp*1000):03d}';case_root=root/case_id;case_root.mkdir()
            trials=available[amp][:repeats]
            summary['reused_records']+=len(trials)
            for i in range(len(trials),repeats):
                for attempt in range(args.startup_retries+1):
                    suffix='' if attempt==0 else f'_retry{attempt}'
                    child=case_root/f'trial_{i+1:02d}{suffix}';log=case_root/f'trial_{i+1:02d}{suffix}.log'
                    print(f'[MATRIX] {case_id}: starting process {i+1}/{repeats}, attempt {attempt+1}',flush=True)
                    command=[sys.executable,'-u',str(worker),'--worker','--gpu',str(args.gpu),'--amplitude',str(amp),'--steps','120','--output',str(child)]
                    summary['attempted_process_count']+=1
                    summary['current_job']=dict(case_id=case_id,trial=i+1,attempt=attempt+1,log=str(log),output=str(child))
                    save()
                    def heartbeat(update):
                        summary['current_job'].update(update);save()
                    process=run_worker(command,log,child/'report.json',args.worker_timeout_s,heartbeat)
                    elapsed=process['elapsed_s']
                    summary['new_process_wall_s_total']+=elapsed
                    r=read(child/'report.json') if (child/'report.json').exists() else {}
                    if process['timed_out']:
                        phase=r.get('status')
                        log_text=log.read_text(errors='replace').lower()
                        app_started=any(marker in log_text for marker in ['app ready','simulation app startup complete','welcome to omnigibson','imported scene','[contact]'])
                        startup_only=(process.get('phase_at_timeout') in ['starting','launching_omnigibson'] and
                                      phase in ['starting','launching_omnigibson'] and 'startup' in log_text and not app_started)
                        failure=dict(case_id=case_id,trial=i+1,attempt=attempt+1,log=str(log),output=str(child),
                                     retry_eligible_startup_only=startup_only,application_started_in_log=app_started,**process)
                        summary['worker_attempt_failures'].append(failure)
                        child.mkdir(parents=True,exist_ok=True)
                        (child/'matrix_attempt_failure.json').write_text(json.dumps(failure,indent=2))
                        save()
                        if process['cleanup_complete'] and startup_only and attempt<args.startup_retries:
                            print('[MATRIX] Startup timeout recorded; retrying once in a fresh folder',flush=True)
                            continue
                        summary.update(status='worker_timeout' if process['cleanup_complete'] else 'timeout_cleanup_incomplete',
                            failed_case=case_id,failed_trial=i+1,error='Worker exceeded timeout; original reports retained',
                            worker_status=phase,last_log_lines=log.read_text(errors='replace').splitlines()[-15:]);save();return 1
                    if process['returncode']!=0 or r.get('status')!='fresh_reference_complete':
                        summary.update(status='worker_error',failed_case=case_id,failed_trial=i+1,error=r.get('error','Worker incomplete'),
                            worker_status=r.get('status'),last_log_lines=log.read_text(errors='replace').splitlines()[-15:]);save();return 1
                    break
                trial=read_trial(child,sha,args.gpu,amp)
                trial.update(original_process_wall_s=elapsed,reused=False)
                (child/'matrix_provenance.json').write_text(json.dumps(dict(independent_process_wall_s=elapsed,case_id=case_id,mode=args.mode),indent=2))
                trials.append(trial);summary['new_process_count']+=1;summary['current_job']=None;save()
            result=case_checks(helper,trials)
            result.update(case_id=case_id,normalized_push_command=amp,trials=[dict(path=t['path'],pid=t['report']['fresh_process_pid'],
                reused=t['reused'],original_process_wall_s=t['original_process_wall_s'],continuation_wall_s=t['report']['reference_rollout_wall_s']) for t in trials])
            summary['cases'].append(result);summary['completed_cases']=len(summary['cases']);save()
            print(f'[MATRIX] {case_id}: physical={result["physical_repeatability_pass"]}, engineering={result["checkpoint_and_first_output_engineering_pass"]}, events={result["event_consistency_pass"]}',flush=True)
            if not result['case_pass']:
                summary.update(status='prefix_matrix_fail',failed_case=case_id);save();return 1
        distinct=len({c['trajectory_fingerprints'][0] for c in summary['cases']})
        summary.update(status='prefix_matrix_pass' if distinct==len(amplitudes) else 'prefix_matrix_fail',distinct_reference_trajectories=distinct,
            all_reference_trajectories_distinct=distinct==len(amplitudes),
            had_startup_timeouts=bool(summary['worker_attempt_failures']),
            notice='Pass applies to these controlled motions using fresh process reexecution. It is not complete Pilot-0 Go or a snapshot fix.')
        save();print(f'[MATRIX] Finished: {path}',flush=True);return 0 if summary['status']=='prefix_matrix_pass' else 1
    except Exception as exc:
        summary.update(status='driver_error',error=str(exc),traceback=traceback.format_exc());save();raise


if __name__=='__main__':raise SystemExit(main())
