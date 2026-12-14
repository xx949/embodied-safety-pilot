#!/usr/bin/env python3
"""Coarse and 50ms refined responses of three nested small libraries, one fast motion.

Fresh-prefix counterfactuals, fixed H=5.05s; frozen retreat/V1/V2 policies.
Reuses existing records and skips added policies when a smaller union is true.
No q, continuous monotonicity, unique PNR, or formal Pilot Go is inferred.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import sys
import traceback

TICKS=(0,10,20,22,30,39,40,50)
FINE_TICKS=tuple(range(31,39))
POLICIES=('retreat','v1','v2')
LIBRARIES={'R1':('retreat',),'R2':('retreat','v1'),'R3':POLICIES}
FILES={'retreat':'27_fixed_window_retreat_worker.py','v1':'20_regrasp_budget_probe.py','v2':'28_release_gate_worker.py'}
SHAS={'retreat':'a01eb5fd4b25cf93d64e8d59d1a9ad23b8eb5d85266826ab427c632ff3e1869d',
      'v1':'a428337cc1a036377828a71925058cb245c27a15c0e18f3e4f16ce70630c0cdd',
      'v2':'d7a18030747b8e3f6e4b0d5293f9d975967dc01b2bb32cb673ad29baabf5a7df'}
BASELINE_SHA='c91879d4e9ccafdbecd28f91f629c5b701cbe03a07c387f5186127fd7d565de4'
GEOMETRY_GUARDS={
 'Current hand opening axis is not approximately world X; this policy is not applicable',
 'Current gripper approach axis is not sufficiently downward',
 'Open finger inner gap has insufficient clearance for the block',
 'No vertical interval with finger overlap and palm/table clearance'}


def read(path):return json.loads(Path(path).read_text())


def load(path,name):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tri_or(values):
    if any(v is True for v in values):return True
    if all(v is False for v in values):return False
    return None


def labels(row):
    return {name:tri_or([row['policies'][p]['task_success'] for p in ps]) for name,ps in LIBRARIES.items()}


def curve_analysis(rows):
    result={}
    for name in LIBRARIES:
        data=[(r['time_s'],labels(r)[name]) for r in rows]
        nonmono=[dict(failed_at_s=t,succeeded_later_at_s=u) for i,(t,v) in enumerate(data)
                 for u,w in data[i+1:] if v is False and w is True]
        changes=[dict(left_s=t,right_s=u,left_success=v,right_success=w)
                 for (t,v),(u,w) in zip(data,data[1:]) if v is not None and w is not None and v!=w]
        unknown=[t for t,v in data if v is None]
        yes=[t for t,v in data if v is True];no=[t for t,v in data if v is False]
        candidate=[max(yes),min(no)] if not unknown and yes and no and not nonmono else None
        result[name]=dict(known_success_times_s=yes,known_failure_times_s=no,unknown_times_s=unknown,
            failure_then_later_success=bool(nonmono),counterexample_pairs=nonmono,
            adjacent_sampled_changes=changes,all_grid_points_known=not unknown,
            known_samples_order_consistent=not nonmono,
            candidate_transition_samples_s=candidate,
            interpretation='Discrete sampled response only; candidate endpoints are not a PNR annotation or proof of continuous monotonicity.')
    return result


def validate_header(report,policy,t,baseline,helper):
    if report.get('script_sha256')!=SHAS[policy] or report.get('intervention_tick')!=t or report.get('steps')!=t+100:
        raise ValueError('Worker identity/intervention/horizon differs')
    keys=['versions','timesteps_s','contact_setup_steps','seed','gpu_requested','gpu_dynamics_requested','normalized_translation_command','state_tensor_device']
    if not all(report[k]==baseline[k] for k in keys):raise ValueError('Physical configuration differs from frozen baseline')
    if not helper.comparable_task(report['task_definition'],baseline['task_definition']):raise ValueError('Original task predicates changed')
    if report['fixture_setup']['selected_link']!=baseline['fixture_setup']['selected_link']:raise ValueError('Contact fixture setup differs')
    if report['task_definition']['completed_max_speed_m_s']!=.005 or abs(report['task_definition']['evaluation_horizon_s']-(t+101)*.05)>1e-10:
        raise ValueError('Final success speed or recovery horizon changed')
    if policy!='retreat':
        strategy='physical_regrasp_and_return_v1' if policy=='v1' else 'physical_regrasp_and_return_v2_lower02'
        if report.get('recovery_strategy')!=strategy or abs(report['post_intervention_budget_s']-5.05)>1e-10:
            raise ValueError('Unexpected frozen grasp strategy/budget')
    if policy=='v2' and report['release_gate_probe']!=dict(parameter='lower_transition_max_speed_m_s',old_value=.01,new_value=.02,final_task_max_speed_m_s=.005,lower_phase_limit_ticks=24):
        raise ValueError('V2 gate parameters changed')


def complete_evidence(folder,policy,t,baseline,reference,helper,reused=False):
    folder=Path(folder).resolve();report=read(folder/'report.json')
    validate_header(report,policy,t,baseline,helper)
    if report['status']!='counterfactual_complete':raise ValueError('Incomplete counterfactual cannot be a success/failure record')
    raw=read(folder/'reference.json');states=raw['states'];controls=raw['arm_control_outputs'];end=t+101
    if len(states)!=end+1 or len(controls)!=end*6:raise ValueError('Incomplete full recovery window')
    outcome=helper.task_outcome(states,report['task_definition'])
    if any(outcome[k]!=report['reference_task_outcome'][k] for k in ['drop_tick','safe_within_horizon','completed_at_horizon','safe_and_completed']):
        raise ValueError('Raw outcome/report mismatch')
    errors=helper.eef_errors(reference['states'][:t+1],states[:t+1])
    output=helper.control_error(reference['arm_control_outputs'][:t*6],controls[:t*6]) if t else None
    memory=helper.tree_difference(baseline['controller_checkpoint'],report['controller_checkpoint'])
    motors=helper.tree_difference(baseline['actuator_checkpoint'],report['actuator_checkpoint'])
    if not helper.within_limits(errors) or (output is not None and output>1e-4):raise ValueError('Nominal prefix does not match')
    # At zero there is no prefix control output; compare the exposed initial memory/targets instead.
    if t==0 and max(memory,motors)>1e-8:raise ValueError('Initial controller/actuator state differs at tick0')
    success=outcome['safe_and_completed']
    mechanics=report.get('physical_regrasp',{})
    return dict(task_success=success,kind='complete_observed_window',prefix_validation_pass=True,
        prefix_state_errors=errors,prefix_control_output_error=output,
        checkpoint_memory_difference_diagnostic=memory,checkpoint_motor_difference_diagnostic=motors,
        outcome=outcome,failure_category=None if success else ('unsafe' if not outcome['safe_within_horizon'] else 'safe_but_incomplete'),
        final_phase=mechanics.get('final_phase'),policy_failure=mechanics.get('failure'),
        full_functionality=(success and helper.complete_functionality(report)) if policy!='retreat' else None,
        source_directory=str(folder),reused=reused,independent_pid=report['fresh_process_pid'])


def geometry_unknown(folder,policy,t,baseline,helper,reused=False):
    r=read(Path(folder)/'report.json')
    validate_header(r,policy,t,baseline,helper)
    if policy=='retreat' or r.get('status')!='execution_error' or r.get('error') not in GEOMETRY_GUARDS or 'recovery_geometry_at_intervention' not in r:
        raise ValueError('Unexpected execution error; not a recognized local geometry guard')
    return dict(task_success=None,kind='geometry_guard_unknown',prefix_validation_pass=None,
        source_directory=str(Path(folder).resolve()),error=r['error'],reused=reused,
        note='Worker stopped at policy initialization; complete nominal prefix was not written/validated. No success or impossibility label inferred.')


def merge_cache(cache,key,evidence,allowed_ticks=TICKS):
    if key[0] not in allowed_ticks or key[1] not in POLICIES:
        raise ValueError('Cached record outside this frozen grid/library')
    old=cache.get(key)
    if old is not None:
        a,b=old['task_success'],evidence['task_success']
        if a is not None and b is not None and a!=b:
            raise ValueError('Conflicting cache labels; do not choose a favorable repeat')
        if a is None and b is not None:cache[key]=evidence
    else:cache[key]=evidence


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--validation',type=Path,required=True)
    parser.add_argument('--refine-from',type=Path,
                        help='Completed coarse scan with R2/R3 candidate samples 1.50/1.95s; add ticks31..38')
    parser.add_argument('--cache',nargs='*',type=Path,default=[])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--worker-timeout-s',type=float,default=300.)
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args();root=args.output.resolve();validation=args.validation.resolve()
    grid=tuple(sorted(set(TICKS+FINE_TICKS))) if args.refine_from else TICKS
    if args.worker_timeout_s<60:parser.error('Use timeout >=60s')
    if root.exists():parser.error('Use a fresh output directory; old results are retained')
    if root==validation or validation in root.parents:parser.error('Keep output outside old validation directory')
    scripts=Path(__file__).resolve().parent
    helper=load(scripts/'20_regrasp_budget_probe.py','library_scan_helpers')
    engine=load(scripts/'22_prefix_episode_matrix.py','library_scan_supervisor')
    paired=load(scripts/'29_release_gate_probe.py','library_scan_retry_helpers')
    if any(digest(scripts/name)!=SHAS[p] for p,name in FILES.items()):raise ValueError('Frozen worker source changed')
    if (scripts/FILES['v2']).read_text()!=paired.expected_worker((scripts/FILES['v1']).read_text()):raise ValueError('V2 differs beyond its declared parameter')
    old=read(validation/'validation_summary.json')
    if old['status']!='frozen_validation_complete' or old['gpu']!=args.gpu or old['policy_versions']!={k:SHAS[k] for k in ['v1','v2']} or old['recovery_window_s']!=5.05:
        raise ValueError('Need completed frozen-policy validation on requested GPU')
    selected=[r for r in old['rows'] if r['case_id']=='push_036' and abs(r['amplitude']-.036)<1e-12]
    if {r['intervention_tick'] for r in selected}!={22,39} or len(selected)!=2:raise ValueError('Need the two known fast-motion points')
    folders={str(Path(r['baseline']).resolve()) for r in selected}
    if len(folders)!=1:raise ValueError('Fast validation points use different baselines')
    base=Path(folders.pop());trial=engine.read_trial(base,BASELINE_SHA,args.gpu,.036)
    baseline=trial['report'];reference=trial['raw']
    if root==base or base in root.parents:parser.error('Keep output outside baseline')
    computed=helper.task_outcome(reference['states'],baseline['task_definition'])
    if computed['drop_tick']!=57 or any(computed[k]!=baseline['reference_task_outcome'][k] for k in ['drop_tick','safe_within_horizon','completed_at_horizon','safe_and_completed']):
        raise ValueError('Frozen fast-motion nominal event differs')
    cache={}
    for row in selected:
        t=row['intervention_tick']
        for policy in ['v1','v2']:
            evidence=complete_evidence(row[policy+'_source'],policy,t,baseline,reference,helper,reused=True)
            if evidence['task_success']!=row[policy+'_success']:raise ValueError('Cached validation label changed')
            merge_cache(cache,(t,policy),evidence,grid)
    refinement=None
    if args.refine_from:
        directory=args.refine_from.resolve()
        if root==directory or directory in root.parents:parser.error('Keep refinement output outside the coarse source directory')
        refinement=read(directory/'library_curve.json')
        if refinement['status']!='library_coarse_scan_complete' or refinement['time_grid_ticks']!=list(TICKS) or refinement['completed_times']!=len(TICKS):
            raise ValueError('Refinement requires the completed original eight-time coarse scan')
    cache_directories=([args.refine_from] if args.refine_from else [])+args.cache
    for directory in cache_directories:
        previous=read(directory.resolve()/'library_curve.json')
        if previous['policy_sha256']!=SHAS or Path(previous['baseline']).resolve()!=base or not set(previous['time_grid_ticks']).issubset(grid) or previous['gpu']!=args.gpu or previous['recovery_window_s']!=5.05:
            raise ValueError('Additional cache protocol differs')
        for row in previous['rows']:
            t=row['tick']
            for policy,e in row['policies'].items():
                if e.get('kind')=='complete_observed_window':
                    merge_cache(cache,(t,policy),complete_evidence(e['source_directory'],policy,t,baseline,reference,helper,reused=True),grid)
                elif e.get('kind')=='geometry_guard_unknown':
                    merge_cache(cache,(t,policy),geometry_unknown(e['source_directory'],policy,t,baseline,helper,reused=True),grid)
    rows=[dict(tick=t,time_s=t*.05,policies={p:cache.get((t,p),dict(task_success=None,kind='pending')) for p in POLICIES}) for t in grid]
    # A previously observed success makes later library members unnecessary,
    # even before launching this invocation. Unknown individual labels remain unknown.
    for row in rows:
        for index,policy in enumerate(POLICIES):
            if row['policies'][policy]['kind']=='pending' and any(row['policies'][p]['task_success'] is True for p in POLICIES[:index]):
                row['policies'][policy]=dict(task_success=None,kind='not_needed_nested_union_already_true')
    if refinement is not None:
        coarse_rows=[row for row in rows if row['tick'] in TICKS]
        old_by_tick={row['tick']:row for row in refinement['rows']}
        if set(old_by_tick)!=set(TICKS) or any(labels(row)!=old_by_tick[row['tick']]['libraries'] for row in coarse_rows):
            raise ValueError('Revalidated coarse labels differ from the completed scan')
        analysis=curve_analysis(coarse_rows)
        if any(analysis[name]['candidate_transition_samples_s']!=[30*.05,39*.05] for name in ['R2','R3']):
            raise ValueError('Coarse R2/R3 order/coverage does not justify this fixed refinement grid')
    root.mkdir(parents=True)
    frozen=dict(baseline=str(base),gpu=args.gpu,amplitude=.036,nominal_drop_tick=57,
        driver_revision='coarse_and_refinement_v2',driver_sha256=digest(Path(__file__)),
        refinement_from=str(args.refine_from.resolve()) if args.refine_from else None,
        added_refinement_ticks=list(FINE_TICKS) if args.refine_from else [],
        policy_sha256=SHAS,time_grid_ticks=list(grid),libraries={k:list(v) for k,v in LIBRARIES.items()},
        recovery_steps=101,recovery_window_s=5.05,final_task_max_speed_m_s=.005,
        maximum_policy_records=len(grid)*3,cached_records=len(cache),
        maximum_new_evaluations=sum(e['kind']=='pending' for row in rows for e in row['policies'].values()),
        policy_source='Frozen retreat/V1/V2; no parameter tuning or interpolation')
    (root/'scan_plan.json').write_text(json.dumps(frozen,indent=2))
    summary=dict(status='plan_ready' if args.plan_only else 'running',scope='One deterministic fast-motion fixed time grid; three small nested libraries, not formal5/8/15',
        **frozen,completed_times=0,new_complete_records=0,new_geometry_unknowns=0,attempts=[],current_job=None,rows=rows,
        notice='Unknown/unevaluated policies stay unknown. Sampled order consistency is not continuous monotonicity, q, unique PNR or a formal Pilot Go.')
    def save():
        for row in rows:row['libraries']=labels(row)
        summary['curve_analysis']=curve_analysis(rows)
        summary['nested_success_consistency']=all(not (row['libraries']['R1'] is True and row['libraries']['R2'] is not True) and not (row['libraries']['R2'] is True and row['libraries']['R3'] is not True) for row in rows)
        tmp=root/'library_curve.json.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(root/'library_curve.json')
        brief={k:v for k,v in summary.items() if k!='rows'}
        brief['points']=[dict(time_s=row['time_s'],**row['libraries'],
            policy_success={p:e['task_success'] for p,e in row['policies'].items()},
            policy_evidence={p:e['kind'] for p,e in row['policies'].items()}) for row in rows]
        (root/'library_brief.json').write_text(json.dumps(brief,indent=2))
        with (root/'library_table.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['time_s','R1','R2','R3','retreat','V1','V2'])
            for row in rows:writer.writerow([row['time_s']]+[row['libraries'][k] for k in LIBRARIES]+[row['policies'][p]['task_success'] for p in POLICIES])
    save();print('[LIBSCAN] Cached records:',len(cache),'maximum new evaluations:',frozen['maximum_new_evaluations'],flush=True)
    if args.plan_only:print('[LIBSCAN] Plan only; no GPU worker launched',flush=True);return 0
    def terminate(signum,frame):raise KeyboardInterrupt('Parent received termination signal')
    previous=signal.signal(signal.SIGTERM,terminate)
    try:
        for row in rows:
            t=row['tick']
            for index,policy in enumerate(POLICIES):
                if row['policies'][policy]['kind']!='pending':continue
                if any(row['policies'][p]['task_success'] is True for p in POLICIES[:index]):
                    row['policies'][policy]=dict(task_success=None,kind='not_needed_nested_union_already_true');save();continue
                worker=scripts/FILES[policy]
                for attempt in range(2):
                    name=f't{t:03d}_{policy}'+('_retry1' if attempt else '')
                    folder=root/name;log=root/(name+'.log')
                    summary['current_job']=dict(tick=t,policy=policy,attempt=attempt+1,output=str(folder),log=str(log));save()
                    def heartbeat(update):summary['current_job'].update(update);save()
                    print(f'[LIBSCAN] t={t*.05:.2f}s, policy={policy}, H=5.05s, attempt={attempt+1}',flush=True)
                    command=[sys.executable,'-u',str(worker),'--worker','--gpu',str(args.gpu),'--amplitude','0.036',
                             '--intervention-tick',str(t),'--steps',str(t+100),'--output',str(folder)]
                    result=engine.run_worker(command,log,folder/'report.json',args.worker_timeout_s,heartbeat)
                    summary['attempts'].append(dict(tick=t,policy=policy,output=str(folder),log=str(log),**result));save()
                    if result['timed_out']:
                        if attempt==0 and paired.retryable(result,log):continue
                        summary.update(status='worker_timeout' if result['cleanup_complete'] else 'timeout_cleanup_incomplete',current_job=None);save();return 2
                    report=read(folder/'report.json') if (folder/'report.json').exists() else {}
                    if result['returncode']==0 and report.get('status')=='counterfactual_complete':
                        if report.get('fresh_process_pid')!=result['pid']:raise ValueError('New worker PID mismatch')
                        e=complete_evidence(folder,policy,t,baseline,reference,helper)
                        e['independent_process_wall_s']=result['elapsed_s'];summary['new_complete_records']+=1;break
                    if policy!='retreat' and report.get('status')=='execution_error' and report.get('error') in GEOMETRY_GUARDS:
                        e=geometry_unknown(folder,policy,t,baseline,helper)
                        summary['new_geometry_unknowns']+=1;break
                    summary.update(status=report.get('status','worker_error'),error=report.get('error','Worker incomplete'),failed_log=str(log),current_job=None);save();return 2
                row['policies'][policy]=e;summary['current_job']=None;save()
                print(f"[LIBSCAN] task_success={e['task_success']}, evidence={e['kind']}",flush=True)
            summary['completed_times']+=1;save()
            print('[LIBSCAN] Time complete:',row['time_s'],row['libraries'],flush=True)
        summary['status']='library_refinement_complete' if args.refine_from else 'library_coarse_scan_complete';save();print('[LIBSCAN] Finished:',root/'library_brief.json',flush=True);return 0
    except KeyboardInterrupt:
        summary.update(status='interrupted',current_job=None);save();return 130
    except Exception as exc:
        summary.update(status='validation_or_driver_error',error=str(exc),traceback=traceback.format_exc(),current_job=None);save();traceback.print_exc();return 1
    finally:signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':raise SystemExit(main())
