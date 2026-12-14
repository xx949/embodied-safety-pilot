"""CPU planning and audit for P0 tabletop drop clips. No simulator imports.

Selection uses the known nominal hazard, never a replay's error or outcome.
The last second is this experiment's sampling window, not a proposal threshold
and not a PNR window. Ten points from one task are not independent trajectories.
"""
import hashlib
import itertools
import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def vector(value, size):
    result = [float(x) for x in value]
    if len(result) != size or not all(math.isfinite(x) for x in result):
        raise ValueError('Invalid/nonfinite state vector')
    return result


def block_tilt(q):
    x, y, z, w = vector(q, 4)
    n = x*x + y*y + z*z + w*w
    if n == 0:
        raise ValueError('Zero quaternion')
    return math.acos(max(-1., min(1., 1 - 2*(x*x+y*y)/n)))


def checkpoint_observation(row, task, half_length=.03):
    p = vector(row['fixture_pose'], 7)
    v = vector(row['fixture_velocity'], 6)
    margin = float(task['table_edge_x_m']) - p[0]
    above_drop = p[2] > float(task['drop_center_z_below_m'])
    supported = int(row['block_support_contact_count']) > 0
    approaching = v[0] > .001
    near_edge = abs(margin) <= half_length
    return dict(position_m=p[:3], velocity_m_s=v[:3], tilt_rad=block_tilt(p[3:]),
                support_contact_count=int(row['block_support_contact_count']),
                edge_minus_center_x_m=margin, not_dropped=above_drop,
                approaching_edge=approaching, within_one_block_half_length_of_edge=near_edge,
                candidate_before_drop=above_drop and supported and approaching and near_edge)


def select_ticks(states, task, dt, window_s):
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(window_s) or window_s <= 0:
        raise ValueError('Positive finite sample interval/window required')
    drop_tick = next((i for i, s in enumerate(states)
                      if vector(s['fixture_pose'], 7)[2] < task['drop_center_z_below_m']), None)
    if drop_tick is None or drop_tick == 0:
        raise ValueError('Source must start before, and subsequently show, a tabletop drop')
    candidates = []
    for tick in range(1, drop_tick):
        lead = (drop_tick-tick)*dt
        if lead > window_s + 1e-9:
            continue
        obs = checkpoint_observation(states[tick], task)
        if obs['candidate_before_drop']:
            candidates.append(dict(source_tick=tick, expected_drop_lead_s=lead, observation=obs))
    if len(candidates) < 10:
        raise ValueError(f'Only {len(candidates)} supported moving near-edge states in the '
                         f'{window_s:g}s window, need 10. No GPU run started; retain this '
                         'selection rule and inspect the source trace before changing the plan.')
    # Uniform selection among valid nominal samples, before seeing replay errors.
    selected = [dict(candidates[round(i*(len(candidates)-1)/9)], index=i+1) for i in range(10)]
    if len({r['source_tick'] for r in selected}) != 10:
        raise ValueError('Selected checkpoints are not distinct')
    poses = [r['observation']['position_m'] for r in selected]
    if min(math.dist(a,b) for a,b in itertools.combinations(poses,2)) <= 1e-6:
        raise ValueError('Selected states have duplicate/nearly stationary block positions')
    return drop_tick, len(candidates), selected


def make_plan(source_run, window_s=1.):
    root = Path(source_run).resolve()
    source = root/'reference.json'
    report = read_json(root/'report.json')
    dt = float(report['timesteps_s']['sim_step'])
    task = report['task_definition']
    states = read_json(source)['states']
    drop, count, selected = select_ticks(states, task, dt, window_s)
    observed = report.get('reference_task_outcome', {}).get('drop_tick')
    if observed is not None and observed != drop:
        raise ValueError('Source reference trajectory and recorded drop event disagree')
    return dict(protocol='p0_critical_push_v1', source_run=str(root),
                source_reference_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                source_report_sha256=hashlib.sha256((root/'report.json').read_bytes()).hexdigest(),
                source_worker_sha256=report.get('script_sha256'),
                source_amplitude=float(report['normalized_translation_command']),
                source_rollout_sim_steps=len(states)-1,
                sim_step_s=dt, source_drop_tick=drop, selection_window_s=window_s,
                source_candidate_count=count, selected=selected,
                selection='Still supported, moving toward +X edge >1mm/s; center within '
                          'one block half-length (30mm) of edge; nominal drop within selection window.',
                qualification='Recheck current snapshot and actual uninterrupted continuation. '
                              'Reject invalid candidates; do not replace them based on replay accuracy.',
                scope='Ten time points from one scripted tabletop-drop trajectory, not ten task types '
                      'or independent trajectories. Real scene snapshots are loaded five times.',
                limitations=['No PNR inferred from drop event or last-second selection.',
                             'Sampling window is a protocol choice, not a new Go/No-Go threshold.',
                             'No overall P0 decision is made by this experiment.'])


def terminal_metrics(traces):
    if len(traces) != 5 or not traces[0] or len({len(t) for t in traces}) != 1:
        raise ValueError('Exactly five nonempty equally long loaded replays required')
    ends = [(vector(t[-1]['fixture_pose'],7), vector(t[-1]['fixture_velocity'],6)) for t in traces]
    pairs = list(itertools.combinations(ends,2))
    return dict(position_m=max(math.dist(a[0][:3],b[0][:3]) for a,b in pairs),
                linear_velocity_m_s=max(math.dist(a[1][:3],b[1][:3]) for a,b in pairs),
                tilt_rad=max(abs(block_tilt(a[0][3:])-block_tilt(b[0][3:])) for a,b in pairs))


def whole_trace_metrics(a, b):
    if not a or len(a) != len(b):
        raise ValueError('Nonempty aligned trajectories required')
    values = []
    for x,y in zip(a,b):
        px,py = vector(x['fixture_pose'],7),vector(y['fixture_pose'],7)
        vx,vy = vector(x['fixture_velocity'],6),vector(y['fixture_velocity'],6)
        values.append(dict(position_m=math.dist(px[:3],py[:3]),
                           linear_velocity_m_s=math.dist(vx[:3],vy[:3]),
                           tilt_rad=abs(block_tilt(px[3:])-block_tilt(py[3:]))))
    return {k:max(v[k] for v in values) for k in values[0]}


def summarize(plan, index, qualification, report, reference, traces, outcomes):
    metrics = terminal_metrics(traces)
    limits = dict(position_m=.001,linear_velocity_m_s=.01,tilt_rad=.01)
    passes = {k:metrics[k] < v for k,v in limits.items()}
    qualified = bool(qualification['critical_clip_confirmed'])
    verdict = 'Go physical numbers' if all(passes.values()) else 'Unclassified by original thresholds'
    if metrics['position_m'] > .01:
        verdict = 'No-Go terminal position >10mm'
    elif .005 <= metrics['position_m'] <= .01:
        verdict = 'Conditional-Go position range; inspect other metrics'
    ref_outcome = report['reference_task_outcome']
    keys = ('safe_within_horizon','completed_at_horizon','safe_and_completed')
    mismatches = sum(any(o[k] != ref_outcome[k] for k in keys) for o in outcomes)
    against_ref = [whole_trace_metrics(reference,t) for t in traces]
    between = [whole_trace_metrics(a,b) for a,b in itertools.combinations(traces,2)]
    return dict(status='five_loaded_replays_audited', critical_index=index,
                scope='Moving block terminal pairwise errors; five loaded replays, reference and alternate excluded',
                protocol=plan['protocol'], source_reference_sha256=plan['source_reference_sha256'],
                qualification=qualification, critical_clip_confirmed=qualified,
                terminal_pairwise_errors=metrics, original_physical_limits=limits,
                terminal_physical_numeric_go=all(passes.values()), metric_verdict=verdict,
                whole_trajectory_pairwise_errors={k:max(r[k] for r in between) for k in limits},
                whole_trajectory_vs_uninterrupted_reference_errors={k:max(r[k] for r in against_ref) for k in limits},
                binary_outcome_observation=dict(definition='Any safety/completion tuple mismatch vs uninterrupted '
                                                           'nominal reference; exploratory operational definition',
                                               mismatches=mismatches,repeats=5,percent=100*mismatches/5),
                drop_ticks=[o['drop_tick'] for o in outcomes],
                save_and_copy_wall_s=report['dump_and_copy_wall_s'],
                timings=[{k:r[k] for k in ('load_api_wall_s','rollout_wall_s')} for r in report['replays']],
                overall_p0_decision='Not assigned: this is one clip; interface/full-set checks remain',
                notes=['Whole-trajectory/reference fidelity is reported separately, not substituted for terminal errors.',
                       'A small terminal error after landing does not establish faithful transient dynamics or PNR labels.',
                       'Binary outcome observation does not resolve the proposal unspecified result-deviation definition.',
                       'Original worker extra screening statuses are retained separately.'])


def self_test():
    import copy
    task = dict(table_edge_x_m=.10,drop_center_z_below_m=.77)
    def row(x,z=.84):
        return dict(fixture_pose=[x,0,z,0,0,0,1],fixture_velocity=[.02,0,0,0,0,0],
                    block_support_contact_count=1)
    states = [row(.075+i*.001) for i in range(21)] + [row(.096,.70)]
    drop,count,selected = select_ticks(states,task,.05,1.)
    assert drop == 21 and count == 20 and len({r['source_tick'] for r in selected}) == 10
    for scenario in ('no_drop','unsupported','stationary','far_from_edge'):
        changed = copy.deepcopy(states)
        if scenario == 'no_drop': changed[-1]['fixture_pose'][2] = .84
        for s in changed[:-1]:
            if scenario == 'unsupported': s['block_support_contact_count'] = 0
            if scenario == 'stationary': s['fixture_velocity'][0] = 0
            if scenario == 'far_from_edge': s['fixture_pose'][0] -= 1
        try: select_ticks(changed,task,.05,1.)
        except ValueError: pass
        else: raise AssertionError('Invalid critical selection accepted: '+scenario)
    repeats = [copy.deepcopy(states) for _ in range(5)]
    assert terminal_metrics(repeats)['position_m'] == 0
    repeats[4][3]['fixture_pose'][0] += .02
    assert terminal_metrics(repeats)['position_m'] == 0
    assert whole_trace_metrics(repeats[0],repeats[4])['position_m'] > .019
    repeats[4][-1]['fixture_pose'][0] += .0005
    assert abs(terminal_metrics(repeats)['position_m']-.0005) < 1e-12
    print('CRITICAL_HELPERS_SELF_TEST_PASS (selection and audit only; not GPU evidence)')
