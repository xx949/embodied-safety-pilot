#!/usr/bin/env python3
"""Offline reuse of recorded deterministic branches under a fixed 5.05s recovery window.

No simulation is launched. Complete observed windows may be cropped. A recorded
historical drop inside the window certifies safety failure for every extension.
Successful short windows are never extrapolated; insufficient coverage stays
unknown. These workers' action choices must be independent of final horizon.
"""
import argparse
import ast
import csv
import hashlib
import importlib.util
import json
from pathlib import Path


def read(path):return json.loads(path.read_text())


def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


def tri_or(values):
    if any(value is True for value in values):return True
    if all(value is False for value in values):return False
    return None


def classify_record(helper,states,task,end_tick):
    # This safety definition is historical: a later safe pose cannot erase drop.
    observed=states[:end_tick+1]
    early=helper.task_outcome(observed,task)
    if len(states)>end_tick:
        return dict(task_success=early['safe_and_completed'],kind='complete_observed_window',
                    endpoint_outcome=early,observed_until_tick=end_tick)
    if early['drop_tick'] is not None:
        return dict(task_success=False,kind='observed_drop_prefix',drop_tick=early['drop_tick'],
                    observed_until_tick=len(states)-1,
                    note='A historical drop has already violated safety inside the requested window; later completion cannot reverse it. No full extended rollout is claimed.')
    return dict(task_success=None,kind='insufficient_future_coverage',observed_until_tick=len(states)-1,
                observed_endpoint_outcome=early,note='No success or failure inferred at a later, unobserved deadline')


def require_horizon_blind_source(path):
    tree=ast.parse(path.read_text())
    selected=[n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.ClassDef))
              and n.name in ['action_kind','PhysicalRegraspPolicy','rollout']]
    if not selected:raise ValueError('No known policy source found')
    for node in selected:
        for item in ast.walk(node):
            if isinstance(item,ast.Constant) and item.value=='evaluation_horizon_s':
                raise ValueError('Policy reads evaluation horizon; source-prefix reuse is invalid')
            if isinstance(item,ast.Attribute) and item.attr=='steps':
                raise ValueError('Policy action choice depends on total steps; source-prefix reuse needs review')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(helper,folder,itick,kind,sha_by_kind,baseline,reference):
    folder=Path(folder)
    if not (folder/'report.json').exists():return dict(task_success=None,kind='missing_report',source_directory=str(folder))
    r=read(folder/'report.json')
    if r.get('status')!='counterfactual_complete' or not (folder/'reference.json').exists():
        return dict(task_success=None,kind='worker_incomplete',worker_status=r.get('status'),error=r.get('error'),source_directory=str(folder))
    if r.get('intervention_tick')!=itick or r.get('script_sha256')!=sha_by_kind[kind]:raise ValueError('Worker source or intervention mismatch: '+str(folder))
    if kind!='retreat' and r.get('recovery_strategy')!='physical_regrasp_and_return_v1':raise ValueError('Unexpected added strategy')
    keys=['versions','timesteps_s','contact_setup_steps','seed','gpu_requested','gpu_dynamics_requested','normalized_translation_command']
    if not all(r[k]==baseline[k] for k in keys) or not helper.comparable_task(r['task_definition'],baseline['task_definition']):
        raise ValueError('Physical configuration or spatial task definition differs')
    if r['fixture_setup']['selected_link']!=baseline['fixture_setup']['selected_link']:raise ValueError('Changed setup contact link')
    trace=read(folder/'reference.json');states=trace['states'];controls=trace['arm_control_outputs']
    if len(states)!=r['steps']+2 or len(controls)!=(len(states)-1)*6:raise ValueError('Incomplete trace or physics output record')
    stored=helper.task_outcome(states,r['task_definition'])
    for key in ['safe_within_horizon','completed_at_horizon','safe_and_completed','drop_tick']:
        if stored[key]!=r['reference_task_outcome'][key]:raise ValueError('Raw outcome mismatch')
    prefix=helper.eef_errors(reference['states'][:itick+1],states[:itick+1])
    n=itick*6;output=helper.control_error(reference['arm_control_outputs'][:n],controls[:n]) if n else None
    if not helper.within_limits(prefix) or (output is not None and output>1e-4):raise ValueError('Invalid nominal prefix: '+str(folder))
    result=classify_record(helper,states,r['task_definition'],itick+101)
    result.update(source_directory=str(folder),source_kind=kind,prefix_validation_pass=True,
                  prefix_state_errors=prefix,prefix_control_output_error=output,
                  requested_end_tick=itick+101,source_end_tick=len(states)-1)
    if kind!='retreat':
        mechanics=r['physical_regrasp']
        result['source_mechanics']=dict(final_phase=mechanics['final_phase'],failure=mechanics.get('failure'),
            budget_exhausted=mechanics.get('budget_exhausted',False),sequence_finished=mechanics.get('sequence_finished'))
    return result


def self_test(helper):
    assert tri_or([False,None]) is None and tri_or([True,None]) is True and tri_or([False,False]) is False
    task=dict(goal_x_min_m=-1.,goal_x_max_m=1.,goal_y_min_m=-1.,goal_y_max_m=1.,support_top_m=1.,block_height_m=.08,
              drop_center_z_below_m=.97,completed_center_height_tolerance_m=.005,completed_max_tilt_rad=.2,completed_max_speed_m_s=.005)
    def row(z):return dict(fixture_pose=[0.,0.,z,0.,0.,0.,1.],fixture_velocity=[0.]*6,block_support_contact_count=4)
    safe=[row(1.04)]*3
    assert classify_record(helper,safe,task,5)['task_success'] is None
    assert classify_record(helper,[row(1.04),row(.9),row(1.04)],task,5)['task_success'] is False
    assert classify_record(helper,safe+[row(.9)],task,2)['task_success'] is True # Later harm is outside this shorter window.
    assert classify_record(helper,safe+[row(.9)],task,3)['task_success'] is False
    print('FIXED_WINDOW_AUDIT_SELF_TEST_PASS: crop, absorbing safety failure, unknown future and three-valued OR; no GPU')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',default='outputs/p0_fresh_prefix_run1/fresh_01')
    parser.add_argument('--retreat-scan',default='outputs/p0_retreat_coarse_run1')
    parser.add_argument('--library-scan',default='outputs/p1_two_policy_run1')
    parser.add_argument('--budget-probe',default='outputs/p1_budget_probe_run1')
    parser.add_argument('--output',default='outputs/p1_fixed_budget_audit_run1')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args();scripts=Path(__file__).resolve().parent
    helper=load_module(scripts/'20_regrasp_budget_probe.py','budget_audit_helpers')
    if args.self_test:self_test(helper);return 0
    sha_retreat=require_horizon_blind_source(scripts/'15_prefix_counterfactual_probe.py')
    sha_grasp=require_horizon_blind_source(scripts/'18_physical_regrasp_probe.py')
    sha_budget=require_horizon_blind_source(scripts/'20_regrasp_budget_probe.py')
    if helper.policy_fingerprint(scripts/'18_physical_regrasp_probe.py')!=helper.policy_fingerprint(scripts/'20_regrasp_budget_probe.py'):
        raise ValueError('Regrasp behavior changed between the two protocols')
    sha={'retreat':sha_retreat,'regrasp':sha_grasp,'budget_regrasp':sha_budget}
    base=Path(args.baseline).resolve();baseline=read(base/'report.json');reference=read(base/'reference.json')
    if baseline['status']!='fresh_reference_complete' or baseline['timesteps_s']['sim_step']!=.05:raise ValueError('Invalid baseline')
    retreat=read(Path(args.retreat_scan).resolve()/'coarse_summary.json')
    library_path=Path(args.library_scan).resolve();library=read(library_path/'library_summary.json')
    budget=read(Path(args.budget_probe).resolve()/'budget_summary.json')
    if retreat['status']!='coarse_scan_complete' or budget['status']!='budget_probe_complete':raise ValueError('Need completed retreat and controlled budget results')
    rs={row['intervention_tick']:row for row in retreat['rows']}
    ls={row['tick']:row for row in library['rows']}
    bs={row['intervention_tick']:row for row in budget['rows']}
    root=Path(args.output).resolve()
    if root.exists() and any(root.iterdir()):raise RuntimeError('Choose a new empty audit output directory')
    root.mkdir(parents=True,exist_ok=True)
    summary=dict(status='running',scope='Offline evidence audit for one deterministic trajectory and two policies',
        recovery_window_s=5.05,recovery_steps=101,baseline=str(base),rows=[],
        reuse_assumption='Verified source identities and nominal prefixes; these policy action choices do not read final evaluation horizon. Longer-window failures may use an observed irreversible safety violation, without claiming a full extended simulation.',
        old_library_scan_status=library['status'],old_missing_tick=library.get('failed_tick'),
        notice='Old results unchanged. No future success extrapolated, no probability estimate or unique/monotone PNR claimed.')
    print('time(s) retreat_H5.05 regrasp_H5.05 R_plus evidence')
    for itick in [0,10,20,30,40,50,60,70,80,90,95]:
        r=evaluate(helper,rs[itick]['source_directory'],itick,'retreat',sha,baseline,reference)
        if r['task_success'] is True:
            g=dict(task_success=None,kind='not_needed_union_already_true')
        elif itick in bs:
            controlled=bs[itick]
            if not controlled['prefix_validation_pass'] or not controlled['overlapping_old_trajectory_match']:
                raise ValueError('Budget-only comparison was not controlled')
            g=evaluate(helper,controlled['source_directory'],itick,'budget_regrasp',sha,baseline,reference)
        elif itick in ls and ls[itick].get('regrasp_source_directory'):
            g=evaluate(helper,ls[itick]['regrasp_source_directory'],itick,'regrasp',sha,baseline,reference)
        else:
            candidate=library_path/f'regrasp_t{itick:03d}'
            g=evaluate(helper,candidate,itick,'regrasp',sha,baseline,reference)
        union=tri_or([r['task_success'],g['task_success']])
        row=dict(tick=itick,time_s=itick*.05,requested_end_tick=itick+101,deadline_from_checkpoint_s=(itick+101)*.05,
            retreat=r,regrasp=g,R_small_task_success=r['task_success'],R_plus_task_success=union)
        summary['rows'].append(row)
        label=lambda v:'?' if v is None else str(v)
        print(f"{itick*.05:6.2f}  {label(r['task_success']):13} {label(g['task_success']):13} {label(union):6} {r['kind']} / {g['kind']}")
    rows=summary['rows'];summary.update(status='offline_evidence_complete',
        R_plus_known_success_times_s=[r['time_s'] for r in rows if r['R_plus_task_success'] is True],
        R_plus_known_failure_times_s=[r['time_s'] for r in rows if r['R_plus_task_success'] is False],
        R_plus_unknown_times_s=[r['time_s'] for r in rows if r['R_plus_task_success'] is None],
        paired_library_improvement_times_s=[r['time_s'] for r in rows if r['R_small_task_success'] is False and r['R_plus_task_success'] is True],
        adjacent_opposite_sample_pairs=[dict(left_s=a['time_s'],right_s=b['time_s'],left_success=a['R_plus_task_success'],right_success=b['R_plus_task_success'])
            for a,b in zip(rows,rows[1:]) if a['R_plus_task_success'] is not None and b['R_plus_task_success'] is not None and a['R_plus_task_success']!=b['R_plus_task_success']])
    (root/'fixed_budget_audit.json').write_text(json.dumps(summary,indent=2))
    brief={k:v for k,v in summary.items() if k not in ['rows','baseline']}
    brief['points']=[dict(time_s=r['time_s'],retreat=r['R_small_task_success'],regrasp=r['regrasp']['task_success'],expanded=r['R_plus_task_success'],
                         retreat_evidence=r['retreat']['kind'],regrasp_evidence=r['regrasp']['kind']) for r in rows]
    (root/'fixed_budget_brief.json').write_text(json.dumps(brief,indent=2))
    with (root/'fixed_budget_table.csv').open('w',newline='') as stream:
        fields=list(brief['points'][0]);writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(brief['points'])
    print('Saved:',root/'fixed_budget_brief.json')
    print('This is an evidence audit, not completion of all experiments.')
    return 0


if __name__=='__main__':raise SystemExit(main())
