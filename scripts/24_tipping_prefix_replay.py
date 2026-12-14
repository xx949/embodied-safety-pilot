#!/usr/bin/env python3
"""Pilot-0 robot-driven tipping, five independent fresh-process runs.

Uses script22's existing isolated-worker timeout supervisor and script25's new
motion. No snapshot loads, recovery library, PNR labels or stochastic q estimates.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import sys
import traceback


def load_module(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def read(path):return json.loads(path.read_text())


def check_record(folder, worker_sha, helper_sha, gpu, motion):
    report=read(folder/'report.json');raw=read(folder/'reference.json')
    actions=read(folder/'nominal_actions.json')
    if report.get('status')!='fresh_reference_complete':raise ValueError('Worker did not complete')
    if report['script_sha256']!=worker_sha or report['helper_sha256']!=helper_sha:
        raise ValueError('Worker/helper fingerprint mismatch')
    if report['gpu_requested']!=gpu or report['versions']!=motion.helper_versions:
        raise ValueError('GPU/version mismatch')
    if report['seed']!=42 or report['steps']!=80 or report['normalized_translation_command']!=.02:
        raise ValueError('Seed/action/horizon mismatch')
    if not report['gpu_dynamics_requested'] or report['state_tensor_device']!='cpu':
        raise ValueError('Runtime configuration mismatch')
    dt=report['timesteps_s']
    if abs(dt['physics']-1/120)>1e-12 or dt['sim_step']!=.05 or dt['rendering']!=.05:
        raise ValueError('Timestep mismatch')
    if len(raw['states'])!=82 or len(raw['arm_control_outputs'])!=486 or len(actions)!=80:
        raise ValueError('Incomplete trace or callback count')
    if not motion.valid_tipping_scenario(raw['states'],report['task_definition']):
        raise ValueError('Scenario is not supported tipping with permitted robot contact')
    outcome=motion.task_outcome(raw['states'],report['task_definition'])
    for key in ['tipped_tick','drop_tick','safe_within_horizon','completed_at_horizon','safe_and_completed']:
        if outcome[key]!=report['reference_task_outcome'][key]:raise ValueError('Outcome/report mismatch')
    return dict(path=str(folder),report=report,raw=raw,actions=actions)


def compare(records, motion):
    helper=motion.helper;reports=[r['report'] for r in records];base=reports[0]
    comparable=all(r['host']==base['host'] and r['contact_setup_steps']==base['contact_setup_steps']
                   and r['task_definition']==base['task_definition']
                   and r['fixture_setup']['selected_link']==base['fixture_setup']['selected_link']
                   and r['fixture_setup']['block_dimensions_m']==base['fixture_setup']['block_dimensions_m']
                   and r['fixture_setup']['support_dimensions_m']==base['fixture_setup']['support_dimensions_m']
                   and r['fixture_setup']['friction']==base['fixture_setup']['friction'] for r in reports)
    comparable=comparable and all(r['actions']==records[0]['actions'] for r in records)
    independent=len({r['fresh_process_pid'] for r in reports})==len(reports)
    pairs=[]
    for i in range(len(records)):
        for j in range(i):
            a,b=records[j],records[i]
            pairs.append(dict(runs=[j+1,i+1],errors=helper.eef_errors(a['raw']['states'],b['raw']['states']),
                controller_checkpoint_error=helper.tree_difference(a['report']['controller_checkpoint'],b['report']['controller_checkpoint']),
                actuator_checkpoint_error=helper.tree_difference(a['report']['actuator_checkpoint'],b['report']['actuator_checkpoint']),
                first_output_error=helper.control_error(a['raw']['arm_control_outputs'][:1],b['raw']['arm_control_outputs'][:1]),
                full_output_difference_diagnostic=helper.control_error(a['raw']['arm_control_outputs'],b['raw']['arm_control_outputs'])))
    if not pairs:return dict(comparison_available=False,inputs_comparable=comparable,independent_pids=independent)
    worst=helper.combine_errors([p['errors'] for p in pairs])
    physical=helper.within_limits(worst)
    memory=max(p['controller_checkpoint_error'] for p in pairs)
    actuator=max(p['actuator_checkpoint_error'] for p in pairs)
    first=max(p['first_output_error'] for p in pairs)
    engineering=memory<=1e-8 and actuator<=1e-8 and first<=1e-4
    tips=[r['reference_task_outcome']['tipped_tick'] for r in reports]
    drops=[r['reference_task_outcome']['drop_tick'] for r in reports]
    tip_spread=max(tips)-min(tips)
    drop_match=all(t is None for t in drops) or (all(t is not None for t in drops) and max(drops)-min(drops)<=1)
    outcomes=len({(r['reference_task_outcome']['safe_within_horizon'],r['reference_task_outcome']['completed_at_horizon']) for r in reports})==1
    event=tip_spread<=1 and drop_match
    return dict(comparison_available=True,inputs_comparable=comparable,independent_pids=independent,
        physical_repeatability_pass=physical,engineering_pass=engineering,event_consistency_pass=event,
        outcome_consistency_pass=outcomes,case_pass=comparable and independent and physical and engineering and event and outcomes,
        worst_pairwise_state_errors=worst,max_controller_checkpoint_error=memory,
        max_actuator_checkpoint_error=actuator,max_first_output_error=first,
        full_output_difference_diagnostic=max(p['full_output_difference_diagnostic'] for p in pairs),
        tipped_ticks=tips,tip_tick_spread=tip_spread,drop_ticks=drops,pairwise=pairs)


def startup_retry_eligible(process, log):
    if not process['timed_out'] or not process['cleanup_complete']:
        return False
    if process.get('phase_at_timeout') not in ['starting','launching_omnigibson']:
        return False
    text=log.read_text(errors='replace').lower()
    return bool(text.strip()) and not any(m in text for m in [
        'app ready','simulation app startup complete','welcome to omnigibson','imported scene','[contact]'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--repeats',type=int,default=5,choices=range(2,6))
    parser.add_argument('--worker-timeout-s',type=float,default=300.)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.worker_timeout_s<60:parser.error('Timeout must be at least 60s')
    root=args.output.resolve()
    if root.exists():parser.error('Use a fresh output directory; old data will not be overwritten')
    base=Path(__file__).resolve().parent
    worker=base/'25_tipping_prefix_worker.py';supervisor=base/'22_prefix_episode_matrix.py'
    motion=load_module(worker,'tipping_motion')
    engine=load_module(supervisor,'existing_prefix_supervisor')
    motion.helper_versions=engine.VERSIONS
    sha=hashlib.sha256(worker.read_bytes()).hexdigest()
    helper_sha=hashlib.sha256(motion.HELPER_PATH.read_bytes()).hexdigest()
    root.mkdir(parents=True)
    summary=dict(status='running',scope='One new tall-block tipping motion; same bare room; fresh-process method only',
        planned_runs=args.repeats,completed_runs=0,gpu=args.gpu,worker_sha256=sha,helper_sha256=helper_sha,
        supervisor_sha256=hashlib.sha256(supervisor.read_bytes()).hexdigest(),
        motion_protocol='robot_tipping_v1',observation_horizon_s=4.05,
        physical_limits=motion.helper.COMPARISON_LIMITS,
        engineering_limits=dict(controller_checkpoint=1e-8,actuator_checkpoint=1e-8,first_output=1e-4),
        event_spread_limit_ticks=1,worker_timeout_s=args.worker_timeout_s,
        attempts=[],records=[],current_job=None,comparison=None,
        notice='First invalid setup/scenario or repeatability failure stops the batch. No PNR or full P0 Go is inferred.')
    def save():
        tmp=root/'tipping_summary.json.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(root/'tipping_summary.json')
        brief={k:v for k,v in summary.items() if k!='records'}
        if brief['comparison'] is not None:brief['comparison']={k:v for k,v in brief['comparison'].items() if k!='pairwise'}
        (root/'tipping_brief.json').write_text(json.dumps(brief,indent=2))
    def terminate(signum,frame):raise KeyboardInterrupt('Parent received termination signal')
    previous=signal.signal(signal.SIGTERM,terminate)
    save();records=[]
    try:
        for i in range(args.repeats):
            for attempt in range(2):
                suffix=f'trial_{i+1:02d}'+('_retry1' if attempt else '')
                folder=root/suffix;log=root/(suffix+'.log')
                summary['current_job']=dict(trial=i+1,attempt=attempt+1,output=str(folder),log=str(log));save()
                def heartbeat(update):summary['current_job'].update(update);save()
                print(f'[TIPPING] Starting run {i+1}/{args.repeats}, attempt {attempt+1}',flush=True)
                command=[sys.executable,'-u',str(worker),'--gpu',str(args.gpu),'--steps','80',
                         '--amplitude','0.02','--output',str(folder)]
                process=engine.run_worker(command,log,folder/'report.json',args.worker_timeout_s,heartbeat)
                summary['attempts'].append(dict(trial=i+1,attempt=attempt+1,output=str(folder),log=str(log),**process));save()
                if process['timed_out']:
                    if attempt==0 and startup_retry_eligible(process,log):
                        print('[TIPPING] Startup timeout retained; retrying once after cleanup',flush=True);continue
                    summary.update(status='worker_timeout' if process['cleanup_complete'] else 'timeout_cleanup_incomplete',current_job=None);save();return 2
                report=read(folder/'report.json') if (folder/'report.json').exists() else {}
                if process['returncode']!=0 or report.get('status')!='fresh_reference_complete':
                    summary.update(status=report.get('status','worker_error'),error=report.get('error','Worker failed'),
                                   failed_log=str(log),failed_output=str(folder),current_job=None);save();return 2
                break
            record=check_record(folder,sha,helper_sha,args.gpu,motion);records.append(record)
            summary['records'].append(dict(path=str(folder),pid=record['report']['fresh_process_pid'],
                independent_process_wall_s=process['elapsed_s'],
                nominal_rollout_wall_s=record['report']['reference_rollout_wall_s'],
                contact_setup_steps=record['report']['contact_setup_steps'],
                checkpoint_tilt_rad=record['report']['checkpoint_tilt_rad'],
                outcome=record['report']['reference_task_outcome']))
            summary.update(completed_runs=len(records),comparison=compare(records,motion),current_job=None);save()
            print(f"[TIPPING] run {i+1} complete; tipped tick={record['report']['reference_task_outcome']['tipped_tick']}",flush=True)
            if len(records)>=2 and not summary['comparison']['case_pass']:
                summary['status']='tipping_repeatability_fail';save();return 1
        summary['status']='tipping_repeatability_pass';save()
        print('[TIPPING] Finished:',root/'tipping_brief.json',flush=True);return 0
    except KeyboardInterrupt:
        summary.update(status='interrupted',current_job=None);save();return 130
    except Exception as exc:
        summary.update(status='driver_error',error=str(exc),traceback=traceback.format_exc(),current_job=None);save();traceback.print_exc();return 1
    finally:signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':sys.exit(main())
