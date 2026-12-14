#!/usr/bin/env python3
"""Read-only cost audit of script 22's full matrix; Python stdlib only."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def seconds(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value > 0 else None


def describe(values):
    values = [v for v in values if v is not None]
    return dict(n=len(values), sum_s=sum(values),
                mean_s=statistics.mean(values) if values else None,
                median_s=statistics.median(values) if values else None,
                min_s=min(values) if values else None,
                max_s=max(values) if values else None)


def audit(matrix):
    if matrix.get('status') != 'prefix_matrix_pass':
        raise ValueError('Expected completed passing matrix_summary.json')
    rows, seen = [], set()
    cases = matrix.get('cases', [])
    repeats = matrix['repeats_per_case']
    for case in cases:
        trials = case.get('trials', [])
        if not case.get('case_pass') or len(trials) != repeats:
            raise ValueError('Case failed or trials missing: use full matrix_summary.json, not matrix_brief.json')
        for t in trials:
            path = t['path']
            if path in seen:
                raise ValueError('Duplicate process path in final matrix: ' + path)
            seen.add(path)
            full = seconds(t.get('original_process_wall_s'))
            rollout = seconds(t.get('continuation_wall_s'))
            overhead = full-rollout if full is not None and rollout is not None else None
            if overhead is not None and overhead < -1e-6:
                raise ValueError('Rollout exceeds full process time: ' + path)
            rows.append(dict(case_id=case['case_id'], path=path,
                             reused=t['reused'], process_wall_s=full,
                             nominal_rollout_wall_s=rollout,
                             other_process_wall_s=overhead))
    if len(rows) != matrix['planned_process_records'] or len(cases) != matrix['completed_cases']:
        raise ValueError('Matrix record counts inconsistent')
    reused = sum(bool(r['reused']) for r in rows)
    if reused != matrix['reused_records'] or len(rows)-reused != matrix['new_process_count']:
        raise ValueError('Cache/new counts inconsistent')
    failures = matrix.get('worker_attempt_failures', [])
    failure_times = [seconds(f.get('elapsed_s')) for f in failures]
    new_times = [r['process_wall_s'] for r in rows if not r['reused']]
    new_total = seconds(matrix.get('new_process_wall_s_total'))
    known_new = all(v is not None for v in new_times + failure_times)
    reconciliation = (sum(new_times)+sum(failure_times)-new_total
                      if known_new and new_total is not None else None)
    full_stats = describe([r['process_wall_s'] for r in rows])
    rollout_stats = describe([r['nominal_rollout_wall_s'] for r in rows])
    result = dict(
        status='cost_audit_complete', scope='Existing nominal-prefix matrix only; no new simulation',
        valid_records=len(rows), conditions=len(cases), reused_records=reused,
        new_valid_records=len(rows)-reused,
        full_process_time=full_stats,
        missing_full_process_times=len(rows)-full_stats['n'],
        nominal_rollout_time=rollout_stats,
        paired_other_process_time=describe([r['other_process_wall_s'] for r in rows]),
        this_invocation=dict(attempted_process_count=matrix.get('attempted_process_count'),
                             failed_attempts=len(failures),
                             measured_attempt_wall_s_total=new_total,
                             failed_attempt_time=describe(failure_times),
                             timing_reconciliation_residual_s=reconciliation),
        failed_attempts=failures,
        skipped_cache_attempts=matrix.get('skipped_cache_attempts', []),
        interpretation=[
            'Full process includes initialization, setup, nominal rollout, serialization and shutdown.',
            'Other process time is full minus nominal rollout; it is not initialization alone.',
            'Missing cache timings remain unknown; measured sums are partial when coverage is incomplete.',
            'This invocation total excludes earlier cached work, old stalled processes and earlier debugging.',
            'Nominal rollout timings do not measure recovery-policy cost, VLA latency or GPU compute-seconds.',
            'No formal Pilot completion or runtime projection inferred from this audit.'])
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    src = args.input.resolve()
    if src.is_dir():
        src = src/'matrix_summary.json'
    out = args.output.resolve()
    if out == src.parent or src.parent in out.parents:
        parser.error('Use a separate output directory to preserve original results')
    result, rows = audit(json.loads(src.read_text()))
    result['source'] = str(src)
    out.mkdir(parents=True, exist_ok=True)
    targets = [out/'cost_brief.json', out/'cost_records.csv']
    if any(p.exists() for p in targets):
        parser.error('Output already exists; choose a new output directory')
    with targets[1].open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    targets[0].write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print('Saved:', targets[0])


if __name__ == '__main__':
    main()
