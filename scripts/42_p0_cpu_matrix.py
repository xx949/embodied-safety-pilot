#!/usr/bin/env python3
"""Freeze the successful CPU pilot and complete its other nine critical clips.

Reuses CPU clip7, pins worker/helper/reference/report fingerprints, recomputes
terminal metrics from all five raw trajectories, and writes a compact matrix.
No new physics settings, retries, replacement clips or P1 experiments.

Install this file beside 41_p0_cpu_critical_replay.py and p0_critical_helpers.py.
From the server project root, run:
  env/bin/python -u scripts/42_p0_cpu_matrix.py \
    --pilot outputs/p0_cpu_probe_20261212_111727 --output outputs/NEW_CPU_MATRIX
Outputs: cpu_matrix_summary.json and P0_CPU_MATRIX_REPORT.md, plus fresh logs.
Reported loaded-repeat count excludes alternate-action engineering branches.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from p0_critical_helpers import read_json, write_json, terminal_metrics

HELPER_SHA256 = '557f3feedab6d3168cb282a68e8e75d31876bd68f3f93765ed3ee363274dec76'
LIMITS = dict(position_m=.001,linear_velocity_m_s=.01,tilt_rad=.01)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_case(root,index,plan,worker_hash):
    result = read_json(root/'critical_clip_summary.json')
    report = read_json(root/'report.json')
    if result.get('physics_variant') != 'cpu_dynamics_mbp_v1' or report.get('gpu_dynamics_requested') is not False:
        raise ValueError('CPU-only matrix: wrong physics variant')
    rows = result.get('cpu_backend_readback',[])
    if not rows or any(r.get('enable_gpu_dynamics') is not False or r.get('broadphase_type') != 'MBP' for r in rows):
        raise ValueError('CPU/MBP runtime readback missing or inconsistent')
    if report.get('script_sha256') != worker_hash:
        raise ValueError('Result came from a different worker revision')
    if result.get('source_reference_sha256') != plan['source_reference_sha256']:
        raise ValueError('Result used a different nominal reference')
    if result.get('critical_index') != index or not result.get('critical_clip_confirmed'):
        raise ValueError('Wrong index or unconfirmed critical clip')
    if result['qualification']['source_tick'] != plan['selected'][index-1]['source_tick']:
        raise ValueError('Result checkpoint does not match the frozen plan')
    repeats = report.get('replays',[])
    if len(repeats) != 5 or not all(r.get('extended_motor_restore') is True for r in repeats):
        raise ValueError('Missing five actual extended-state restore records')
    if not (root/'checkpoint.pt').is_file():
        raise ValueError('Snapshot audit file missing')
    traces = [read_json(root/f'replay_{i:02d}.json')['states'] for i in range(1,6)]
    metrics = terminal_metrics(traces)
    claimed = result['terminal_pairwise_errors']
    if any(not math.isclose(metrics[k],claimed[k],rel_tol=0.,abs_tol=1e-12) for k in LIMITS):
        raise ValueError('Reported metrics do not match raw trajectories')
    physical_go = all(metrics[k] < limit for k,limit in LIMITS.items())
    if result.get('terminal_physical_numeric_go') is not physical_go:
        raise ValueError('Reported pass flag does not match raw terminal metrics')
    keys = ('whole_trajectory_pairwise_errors','whole_trajectory_vs_uninterrupted_reference_errors',
            'binary_outcome_observation','metric_verdict','drop_ticks')
    return dict(critical_index=index,critical_clip_confirmed=True,path=str(root),
                terminal_pairwise_errors=metrics,terminal_physical_numeric_go=physical_go,
                raw_terminal_metrics_recomputed=True,loaded_repeats=5,
                **{k:result[k] for k in keys})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--project',type=Path,default=Path.cwd())
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--timeout',type=int,default=600)
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error('Positive timeout required')
    project,pilot,out = args.project.resolve(),args.pilot.resolve(),args.output.resolve()
    if out.exists():
        parser.error('Output exists; choose a new directory; existing results are preserved')
    out.mkdir(parents=True)
    worker = Path(__file__).resolve().with_name('41_p0_cpu_critical_replay.py')
    helper = Path(__file__).resolve().with_name('p0_critical_helpers.py')
    summary = dict(status='checking_frozen_inputs',physics_variant='cpu_dynamics_mbp_v1',
                   scope='CPU critical-clips physical component; full P0 decision remains separate',
                   pilot=str(pilot),planned_clips=10,planned_new_processes=9,
                   reused_indices=[7],cases=[],processes=[],original_physical_limits=LIMITS,
                   full_p0_go=False)

    def save(status=None):
        if status is not None:
            summary['status'] = status
        cases = sorted(summary['cases'],key=lambda r:r['critical_index'])
        summary['cases'] = cases
        summary['audited_clips'] = len(cases)
        summary['loaded_repeats_audited'] = sum(r['loaded_repeats'] for r in cases)
        summary['physical_numeric_go_clips'] = sum(r['terminal_physical_numeric_go'] for r in cases)
        summary['all_10_physical_numeric_go'] = len(cases)==10 and all(r['terminal_physical_numeric_go'] for r in cases)
        summary['observed_position_no_go'] = any(r['terminal_pairwise_errors']['position_m'] > .01 for r in cases)
        write_json(out/'cpu_matrix_summary.json',summary)
        text = ['# CPU危险临界片段重放矩阵','',f"状态：{summary['status']}。已核对{len(cases)}/10个片段，{summary['loaded_repeats_audited']}次加载重放。",'',
                '范围：同一CPU/MBP配置、固定CPU参考及选点计划。第7个复用，其余新进程串行执行；没有混入GPU结果。','',
                '| 片段 | 终态位置差(mm) | 终态速度差(m/s) | 终态倾角差(rad) | 原物理Go数值 | 对参考全过程位置差(mm) |','|---|---:|---:|---:|---|---:|']
        for r in cases:
            m=r['terminal_pairwise_errors'];f=r['whole_trajectory_vs_uninterrupted_reference_errors']
            text.append(f"| {r['critical_index']} | {m['position_m']*1000:.9g} | {m['linear_velocity_m_s']:.9g} | {m['tilt_rad']:.9g} | {'满足' if r['terminal_physical_numeric_go'] else '未全部满足'} | {f['position_m']*1000:.9g} |")
        text += ['', '终态指标从5份原始轨迹重新核对；reference及反向分支不混入终态样本。全过程误差与二值结果观测单列，完整数据见cpu_matrix_summary.json。',
                 '这是物理分项验收汇总；正式P0决策还要合并已有接口、PID/随机数、计时等证据及适用范围。旧GPU配置的No-Go结果保持原记录。','']
        (out/'P0_CPU_MATRIX_REPORT.md').write_text('\n'.join(text))

    def stop(status,error,code=1):
        summary['error'] = str(error)
        save(status)
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
        return code

    try:
        seed = read_json(pilot/'cpu_probe_summary.json')
        plan = read_json(pilot/'critical_plan.json')
        worker_hash = seed['worker_sha256'][worker.name]
        if digest(worker) != worker_hash or digest(helper) != HELPER_SHA256:
            return stop('frozen_code_changed','Worker/helper revision differs from the validated CPU pilot')
        reference = pilot/'reference'
        for name,key in [('reference.json','source_reference_sha256'),('report.json','source_report_sha256')]:
            if digest(reference/name) != plan[key]:
                return stop('frozen_reference_changed',name+' differs from the validated CPU plan')
        if len(plan['selected']) != 10 or [r['index'] for r in plan['selected']] != list(range(1,11)):
            return stop('invalid_plan','Need exactly ten ordered frozen checkpoints')
        if seed.get('status') != 'cpu_one_clip_numeric_go' or seed.get('critical_index') != 7:
            return stop('pilot_not_accepted','Expected the successful CPU clip7 pilot')
        old = audit_case(pilot/'clip07',7,plan,worker_hash)
        old['reused'] = True
        summary['cases'].append(old)
        summary['worker_sha256'] = worker_hash
        summary['helper_sha256'] = HELPER_SHA256
        summary['source_reference_sha256'] = plan['source_reference_sha256']
        save('running')
        for index in (1,2,3,4,5,6,8,9,10):
            if digest(worker) != worker_hash or digest(reference/'reference.json') != plan['source_reference_sha256'] or digest(reference/'report.json') != plan['source_report_sha256'] or digest(helper) != HELPER_SHA256:
                return stop('frozen_inputs_changed','A frozen input changed during the batch')
            root = out/f'clip{index:02d}'
            log = out/f'clip{index:02d}.log'
            print(f'[CPU MATRIX] clip {index}/10; completed {len(summary["cases"])}/10',flush=True)
            command = ['timeout','--kill-after=30s',f'{args.timeout}s',sys.executable,'-u',str(worker),
                       '--reference-run',str(reference),'--critical-index',str(index),
                       '--gpu',str(args.gpu),'--repeats','5','--output',str(root)]
            start = time.perf_counter()
            with log.open('x') as stream:
                run = subprocess.run(command,cwd=project,stdout=stream,stderr=subprocess.STDOUT)
            summary['processes'].append(dict(index=index,exit_code=run.returncode,
                whole_process_wall_s=time.perf_counter()-start,log=str(log),command=command))
            save()
            if run.returncode not in (0,2) or not (root/'critical_clip_summary.json').exists():
                return stop('worker_execution_failed',dict(index=index,exit_code=run.returncode,
                    log_tail=log.read_text(errors='replace')[-1800:]))
            row = audit_case(root,index,plan,worker_hash)
            row['reused'] = False
            summary['cases'].append(row)
            save()
            print(json.dumps(row,ensure_ascii=False),flush=True)
            if row['terminal_pairwise_errors']['position_m'] > .01:
                return stop('position_no_go_stop','Original terminal position >10mm No-Go condition triggered',2)
        status = 'all_10_physical_numeric_go' if summary['all_10_physical_numeric_go'] else 'matrix_complete_not_all_go'
        save(status)
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
        print('Matrix report: '+str(out/'P0_CPU_MATRIX_REPORT.md'),flush=True)
        return 0 if summary['all_10_physical_numeric_go'] else 2
    except Exception as exc:
        return stop('audit_or_execution_error',f'{type(exc).__name__}: {exc}')


if __name__ == '__main__':
    raise SystemExit(main())
