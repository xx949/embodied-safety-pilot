#!/usr/bin/env python3
"""Read existing P0 snapshots only. No simulator imports, new runs or changed gates.

Five loaded replays are the declared sample set; reference and alternate branches
are excluded from terminal pairwise errors. This convention is printed, not hidden.
"""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path

LIMITS = dict(position_m=0.001, linear_velocity_m_s=0.01, tilt_rad=0.01)
CASES = [f"fall_cp{i:02d}" for i in (1, 2, 4, 6, 7)] + [
    f"contact_slide_cp{i:02d}" for i in range(1, 6)]


def finite(values, size):
    v = [float(x) for x in values]
    if len(v) != size or not all(math.isfinite(x) for x in v):
        raise ValueError("Invalid vector size or nonfinite state")
    return v


def tilt(q):
    x, y, z, w = finite(q, 4)
    n = x*x + y*y + z*z + w*w
    if n == 0:
        raise ValueError("Zero quaternion")
    return math.acos(max(-1.0, min(1.0, 1 - 2*(x*x + y*y)/n)))


def distance(a, b):
    return math.sqrt(sum((x-y)**2 for x, y in zip(a, b)))


def endpoint(path):
    if path.suffix == ".csv":
        with path.open() as f:
            rows = list(csv.DictReader(f))
        last = rows[-1]
        return dict(body="rigid_body", position=finite([last[k] for k in ("x", "y", "z")], 3),
                    velocity=finite([last[k] for k in ("vx", "vy", "vz")], 3),
                    tilt=tilt([last[k] for k in ("qx", "qy", "qz", "qw")]),
                    samples=len(rows), final_tick=int(last["relative_tick"]))
    rows = json.loads(path.read_text())["states"]
    last = rows[-1]
    if "fixture_velocity" in last:
        p = finite(last["fixture_pose"], 7)
        v = finite(last["fixture_velocity"], 6)
        body = "moving_block"
    else:
        e = finite(last["eef"], 13)
        p, v, body = e[:7], e[7:], "robot_end_effector"
    return dict(body=body, position=p[:3], velocity=v[:3], tilt=tilt(p[3:]),
                samples=len(rows), final_tick=len(rows)-1)


def pairwise(states):
    if len(states) != 5:
        raise ValueError("Exactly five terminal states required")
    if len({(s["body"], s["samples"], s["final_tick"]) for s in states}) != 1:
        raise ValueError("Replays do not have matching body and terminal ticks")
    pairs = list(itertools.combinations(states, 2))
    return dict(position_m=max(distance(a["position"], b["position"]) for a,b in pairs),
                linear_velocity_m_s=max(distance(a["velocity"], b["velocity"]) for a,b in pairs),
                tilt_rad=max(abs(a["tilt"]-b["tilt"]) for a,b in pairs))


def metric_verdict(m):
    if m["position_m"] > 0.01:
        return "No-Go：终态位置误差 > 10mm"
    if all(m[k] < v for k,v in LIMITS.items()):
        return "达到Go物理数值门槛"
    if 0.005 <= m["position_m"] <= 0.01:
        return "位置落在条件Go区间；其余指标另列"
    return "未达到全部Go门槛；原文未为此组合规定类别"


def audit_case(root):
    item = dict(path=str(root), case=root.name)
    try:
        report = json.loads((root / "report.json").read_text())
        item["old_script_status_not_a_gate"] = report.get("status")
        # Fresh-prefix records are not state-load experiments.
        if not isinstance(report.get("replays"), list) or len(report["replays"]) != 5:
            raise ValueError("Missing five snapshot replay report entries")
        files = []
        for i in range(1, 6):
            options = [root / f"replay_{i:02d}{suffix}" for suffix in (".csv", ".json")]
            found = [p for p in options if p.exists()]
            if len(found) != 1:
                raise ValueError(f"Need exactly one raw replay_{i:02d} CSV/JSON")
            files.append(found[0])
        states = [endpoint(p) for p in files]
        m = pairwise(states)
        item.update(status="computed", measurement_body=states[0]["body"],
                    sample_files=[str(p) for p in files], terminal_states=states,
                    errors=m, passes={k: m[k] < v for k,v in LIMITS.items()},
                    physical_numeric_verdict=metric_verdict(m))
        times = [{k:r.get(k) for k in ("load_api_wall_s", "rollout_wall_s")}
                 for r in report["replays"]]
        item["timing_evidence"] = dict(
            save_and_copy_wall_s=report.get("dump_and_copy_wall_s"), replay_times=times,
            note="Use recorded operation scopes: dump includes copying; some load timings include actuator restore. Rollout is advancement time, not whole process time.")
        # Task outcomes are observations, not a fabricated definition of % deviation.
        summary_path = root / "dynamic_push_summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else report
        outcomes = summary.get("replay_outcomes")
        reference = summary.get("reference_outcome", report.get("reference_task_outcome"))
        if isinstance(outcomes, list) and len(outcomes) == 5 and reference:
            keys = ("safe_within_horizon", "completed_at_horizon", "safe_and_completed")
            if all(all(k in o for k in keys) for o in outcomes + [reference]):
                mismatches = sum(any(o[k] != reference[k] for k in keys) for o in outcomes)
                item["binary_task_outcome_observation"] = dict(
                    reference={k:reference[k] for k in keys}, mismatches=mismatches,
                    repeats=5, mismatch_percent=100*mismatches/5,
                    note="Observed safety/completion labels only; proposal does not define its result-deviation statistic.")
        return item
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        item.update(status="unverified", error=str(exc))
        return item


def self_test():
    s = dict(body="test", position=[0.,0.,0.], velocity=[0.,0.,0.],
             tilt=0., samples=3, final_tick=2)
    assert pairwise([s.copy() for _ in range(5)])["position_m"] == 0
    states = [s.copy() for _ in range(5)]
    states[-1] = dict(s, position=[.0006,.0008,0.], velocity=[.003,.004,0.], tilt=.002)
    m = pairwise(states)
    assert abs(m["position_m"]-.001) < 1e-12
    assert abs(m["linear_velocity_m_s"]-.005) < 1e-12
    assert m["tilt_rad"] == .002
    assert "达到Go" not in metric_verdict(m)  # Strict <, not <=.
    assert abs(tilt([0,0,1,0])) < 1e-12  # Yaw is not tilt.
    assert abs(tilt([1,0,0,0])-math.pi) < 1e-12
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)/"replay_01.csv"
        p.write_text("relative_tick,relative_time_s,x,y,z,qx,qy,qz,qw,vx,vy,vz,wx,wy,wz\n"
                     "0,0,99,0,0,0,0,0,1,0,0,0,0,0,0\n"
                     "1,.05,0,0,0,0,0,0,1,0,0,0,0,0,0\n")
        assert endpoint(p)["position"] == [0.,0.,0.]  # Terminal only.
        p = Path(d)/"replay_01.json"
        p.write_text(json.dumps(dict(states=[dict(fixture_pose=[1,2,3,0,0,0,1],
                                                   fixture_velocity=[.1,.2,.3,0,0,0])])) )
        assert endpoint(p)["velocity"] == [.1,.2,.3]
    print("SELF_TEST_PASS: terminal states, pairwise distances, tilt, strict thresholds, CSV/JSON")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("/data/chloe/embodied-pilot"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    project = args.project.resolve()
    out = args.output or project/"outputs/p0_proposal_only_audit_run1"
    if out.exists():
        raise SystemExit("Output exists; choose a new --output. Previous results will not be overwritten.")
    matrix = project/"outputs/p0_matrix_run1"
    cases = [audit_case(matrix/name) for name in CASES]
    extra = audit_case(project/"outputs/p0_dynamic_push_run5")
    evidence = {}
    for name in ("p0_fetch_motorfix_run1", "p0_fetch_contact_clearance_run1"):
        try:
            r = json.loads((project/"outputs"/name/"report.json").read_text())
            evidence[name] = {k:r.get(k) for k in (
                "controller_memory_pass", "action_branch_pass", "actuator_state_restore_pass")}
        except (OSError, ValueError):
            evidence[name] = "记录未读取到"
    rows = cases + [extra]
    known = [r for r in rows if r["status"] == "computed"]
    no_go = any(r["errors"]["position_m"] > .01 for r in known)
    all_matrix_go = all(r.get("passes") and all(r["passes"].values()) for r in cases)
    result = dict(
        scope="Original proposal P0 endpoint audit; no new simulation, no added engineering gates",
        sample_definition="Five saved-state loaded replays; exclude uninterrupted reference/alternate branch. All five must end at the same relative tick.",
        physical_limits=LIMITS, required_matrix_clips=10,
        matrix_clips_with_raw_endpoints=sum(r["status"] == "computed" for r in cases),
        ten_clip_physical_numeric_go=all_matrix_go,
        observed_original_position_no_go=no_go, cases=cases, additional_dynamic_clip=extra,
        task3_interface_observations=evidence,
        result_deviation_gate="未判定：proposal未定义结果偏差统计方式。观测到的二值结果不一致率单列，不能自动代替完整指标。",
        outstanding_original_items=[
            "确认现有10个检查点对应原文10个临界片段；原文未要求10种不同任务",
            "核实原文全部接口，包含自定义安全/恢复判据与状态访问",
            "控制器记忆恢复有IK历史证据；PID积分项/历史误差未直接验证",
            "相同种子产生相同噪声/扰动的专项记录尚未提供",
            "save/load/重放耗时按已有记录列出，缺项保持未验证，不加延迟门槛"],
        overall_original_p0=("No-Go：已观测到原文终态位置>10mm；其余缺项仍单列" if no_go else
            "尚不能完整定级：按原文逐项补齐证据；不是已确认No-Go"))
    out.mkdir(parents=True)
    (out/"proposal_only_summary.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
    lines = ["# P0：仅按proposal原指标复核", "", result["sample_definition"], "",
             "| 片段 | 终态位置差(mm) | 终态速度差(m/s) | 终态倾角差(rad) | 原文物理数值 |",
             "|---|---:|---:|---:|---|"]
    for r in rows:
        if r["status"] == "computed":
            m = r["errors"]
            lines.append(f'| {r["case"]} | {m["position_m"]*1000:.9g} | {m["linear_velocity_m_s"]:.9g} | {m["tilt_rad"]:.9g} | {r["physical_numeric_verdict"]} |')
        else:
            lines.append(f'| {r["case"]} | 未验证 | 未验证 | 未验证 | {r["error"]} |')
    lines += ["", f"10个矩阵片段的物理Go数值：{all_matrix_go}", "", result["overall_original_p0"], "",
              result["result_deviation_gate"], "", "原文其他任务：", ""]
    lines += ["- "+s for s in result["outstanding_original_items"]]
    lines += ["", "75.29mm的全轨迹参考误差、第一步力输出阈值等不进入本次判定；历史原始结果不改写。",
              "完整终态、耗时和接口证据见同目录JSON。"]
    (out/"P0_PROPOSAL_ONLY_REPORT.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
