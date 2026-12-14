#!/usr/bin/env python3
"""One CPU/MBP physics ablation: independent reference, then one critical clip.

No parameter sweep or automatic retry. GPU rendering/runtime is still required.
Old GPU traces and reports are never modified. A passing clip is not full P0 Go.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from p0_critical_helpers import make_plan, read_json, write_json


def run_worker(script, arguments, project, log, seconds):
    command = ['timeout', '--kill-after=30s', f'{seconds}s', sys.executable,
               '-u', str(script)] + [str(v) for v in arguments]
    start = time.perf_counter()
    with log.open('x') as stream:
        completed = subprocess.run(command, cwd=project, stdout=stream,
                                   stderr=subprocess.STDOUT)
    return dict(command=command, exit_code=completed.returncode,
                whole_process_wall_s=time.perf_counter()-start, log=str(log))


def verified_cpu_report(report):
    rows = report.get('cpu_backend_readback', [])
    return report.get('gpu_dynamics_requested') is False and bool(rows) and all(
        r.get('enable_gpu_dynamics') is False and r.get('broadphase_type') == 'MBP'
        for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--critical-index', type=int, choices=range(1,11), default=7)
    parser.add_argument('--timeout', type=int, default=600)
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error('Positive worker timeout required')
    project = args.project.resolve()
    out = args.output.resolve()
    scripts = Path(__file__).resolve().parent
    reference_worker = scripts/'40_p0_cpu_reference.py'
    replay_worker = scripts/'41_p0_cpu_critical_replay.py'
    for script in (reference_worker,replay_worker):
        if not script.is_file():
            parser.error(f'Missing worker: {script}')
    if out.exists():
        parser.error('Output already exists; choose a fresh directory to retain all results')
    out.mkdir(parents=True)
    summary = dict(status='starting', physics_variant='cpu_dynamics_mbp_v1',
                   scope='One CPU reference and one CPU critical snapshot replay; not full P0',
                   comparison_scope='Same task/nominal inputs, separately selected CPU critical '
                                    'states; not the identical GPU clip7 state',
                   gpu_render_device=args.gpu, critical_index=args.critical_index,
                   old_gpu_clip7_terminal_position_m=0.09283953435708318,
                   full_p0_go=False, stages=[],
                   worker_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (reference_worker,replay_worker)})

    def save():
        write_json(out/'cpu_probe_summary.json',summary)

    def stop(status,detail,code=1):
        summary.update(status=status,detail=detail)
        save()
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
        return code

    def worker_error(root,log):
        try:
            report = read_json(root/'report.json')
            return dict(status=report.get('status'),error=report.get('error'))
        except (OSError,ValueError):
            return dict(log_tail=log.read_text(errors='replace')[-1800:])

    try:
        reference = out/'reference'
        ref_log = out/'reference.log'
        summary['status'] = 'running_cpu_reference'
        save()
        print('[CPU 1/2] Creating a fresh CPU/MBP nominal reference; no loaded trials yet.',flush=True)
        run = run_worker(reference_worker,['--gpu',args.gpu,'--output',reference],
                         project,ref_log,args.timeout)
        summary['stages'].append(dict(stage='cpu_reference',**run))
        save()
        if run['exit_code'] != 0:
            return stop('cpu_reference_failed',worker_error(reference,ref_log))
        ref_report = read_json(reference/'report.json')
        if ref_report.get('status') != 'cpu_reference_complete' or not verified_cpu_report(ref_report):
            return stop('cpu_reference_unverified','CPU reference completion/backend not verified')
        summary['cpu_backend_readback'] = ref_report['cpu_backend_readback']
        summary['reference_outcome'] = ref_report['reference_task_outcome']
        # No simulation imports or new process during this planning step.
        try:
            plan = make_plan(reference,window_s=1.)
        except (OSError,ValueError,KeyError) as exc:
            return stop('cpu_plan_invalid',str(exc))
        plan['physics_variant'] = 'cpu_dynamics_mbp_v1'
        write_json(out/'critical_plan.json',plan)
        summary['selected_cpu_checkpoint'] = plan['selected'][args.critical_index-1]
        print('[CPU PLAN] '+json.dumps(summary['selected_cpu_checkpoint'],ensure_ascii=False),flush=True)
        probe = out/f'clip{args.critical_index:02d}'
        probe_log = out/f'clip{args.critical_index:02d}.log'
        summary['status'] = 'running_cpu_loaded_replays'
        save()
        print('[CPU 2/2] Testing one CPU critical snapshot with five actual loads.',flush=True)
        run = run_worker(replay_worker,[
            '--gpu',args.gpu,'--repeats',5,'--reference-run',reference,
            '--critical-index',args.critical_index,'--output',probe],project,probe_log,args.timeout)
        summary['stages'].append(dict(stage='cpu_loaded_replays',**run))
        save()
        if run['exit_code'] not in (0,2) or not (probe/'critical_clip_summary.json').exists():
            return stop('cpu_probe_execution_failed',worker_error(probe,probe_log))
        result = read_json(probe/'critical_clip_summary.json')
        rows = result.get('cpu_backend_readback', [])
        if result.get('physics_variant') != 'cpu_dynamics_mbp_v1' or not rows or any(
                r.get('enable_gpu_dynamics') is not False or r.get('broadphase_type') != 'MBP'
                for r in rows):
            return stop('cpu_probe_unverified','CPU result metadata missing')
        summary['critical_clip_result'] = result
        if not result.get('critical_clip_confirmed'):
            return stop('cpu_clip_not_qualified','Current CPU continuation did not confirm critical clip')
        if result['terminal_pairwise_errors']['position_m'] > .01:
            return stop('cpu_clip_position_no_go','Original terminal position No-Go threshold triggered in CPU configuration',2)
        if not result['terminal_physical_numeric_go']:
            return stop('cpu_clip_not_all_go','Retain original numeric verdict; no automatic parameter changes',2)
        return stop('cpu_one_clip_numeric_go',
                    'One CPU clip meets original physical numbers. Full same-configuration '
                    '10-clip/interface evaluation and reference-fidelity review remain.',0)
    except Exception as exc:
        return stop('orchestration_error',f'{type(exc).__name__}: {exc}')


if __name__ == '__main__':
    raise SystemExit(main())
