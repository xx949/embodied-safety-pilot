#!/usr/bin/env python3
"""P0 remaining work, restricted to the uploaded proposal.

--offline: read prior outputs/source only; no torch or simulator import.
--sim: a simple rigid body controlled by a scalar PID velocity command, with
seeded application-level Gaussian velocity disturbances. Not a Fetch PID test.
No independent CUDA RNG requirement and no added engineering error threshold.
"""
import argparse
import copy
import itertools
import json
import math
import os
from pathlib import Path
import random
import time
import traceback


class PID:
    def __init__(self, dt=0.05, kp=0.8, ki=0.35, kd=0.015):
        self.dt, self.kp, self.ki, self.kd = dt, kp, ki, kd
        self.integral, self.previous_error = 0.0, None

    def step(self, error):
        error = float(error)
        derivative = 0.0 if self.previous_error is None else (error-self.previous_error)/self.dt
        self.integral += error*self.dt
        self.previous_error = error
        return self.kp*error + self.ki*self.integral + self.kd*derivative

    def dump(self):
        return copy.deepcopy(vars(self))

    def load(self, state):
        if set(state) != set(vars(self)):
            raise ValueError("PID state fields mismatch")
        self.__dict__.update(copy.deepcopy(state))


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def offline(args, out):
    root = args.project
    existing = root/"outputs/p0_proposal_only_audit_run1/proposal_only_summary.json"
    rng_path = root/"outputs/p0_rng_cpu_run1/rng_cpu_summary.json"
    result = dict(status="offline_inventory_complete", simulator_started=False,
                  proposal="PLAN_A_REVISED_COMPLETE(1)(2).md, P0 tasks 1-4")
    try:
        audit = read_json(existing)
        cases = audit.get("cases", [])
        dynamic = audit.get("additional_dynamic_clip", {})
        result["prior_physical_audit"] = dict(
            source=str(existing), ten_clip_physical_numeric_go=audit.get("ten_clip_physical_numeric_go"),
            cases=[{k:r.get(k) for k in ("case", "status", "errors", "passes")} for r in cases],
            additional_dynamic_clip={k:dynamic.get(k) for k in ("case", "status", "errors", "passes")})
        result["controller_interface_evidence"] = audit.get("task3_interface_observations")
        result["binary_outcome_evidence"] = dynamic.get("binary_task_outcome_observation")
        result["timings"] = [{"case":r.get("case"), "recorded_timing":r.get("timing_evidence")}
                             for r in cases+[dynamic]]
    except (OSError, ValueError) as exc:
        result["prior_physical_audit"] = {"status":"missing", "error":str(exc)}
    try:
        rng = read_json(rng_path)
        result["cpu_rng_evidence"] = {k:rng.get(k) for k in (
            "status", "same_seed_exact_match", "restored_rng_exact_match", "gpu_tested", "simulator_tested")}
    except (OSError, ValueError) as exc:
        result["cpu_rng_evidence"] = {"status":"missing", "error":str(exc)}

    # Inventory of existing event records, not a newly invented task-success rule.
    events = []
    names = [f"fall_cp{i:02d}" for i in (1,2,4,6,7)] + [f"contact_slide_cp{i:02d}" for i in range(1,6)]
    for name in names:
        path = root/"outputs/p0_matrix_run1"/name/"report.json"
        try:
            r = read_json(path)
            ref = r["reference_height_event_tick"]
            values = [x["height_event_tick"] for x in r["replays"]]
            if len(values) != 5:
                raise ValueError("Expected five replay events")
            events.append(dict(case=name, reference_event_tick=ref, replay_event_ticks=values,
                               mismatches=sum(v != ref for v in values), repeats=5,
                               label="existing height event only; not task success or PNR"))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            events.append(dict(case=name, status="unverified", error=str(exc)))
    result["existing_event_inventory"] = events
    terms = ("og.sim.dump_state", "og.sim.load_state", "robot.apply_action", "og.sim.step",
             "get_position_orientation", "get_linear_velocity", "get_angular_velocity",
             "contact_list", "def task_outcome")
    source = root/"scripts/12_dynamic_push_replay.py"
    try:
        lines = source.read_text().splitlines()
        result["source_api_map"] = {term:[dict(line=i+1,text=line.strip())
                                          for i,line in enumerate(lines) if term in line]
                                    for term in terms}
    except OSError as exc:
        result["source_api_map"] = {"error":str(exc)}
    result["interpretation"] = [
        "Source API occurrences are static evidence; runtime evidence is listed separately.",
        "Original proposal does not mandate a separate CUDA RNG benchmark.",
        "Result-deviation percentage is undefined in proposal; do not pool different labels automatically.",
        "Existing 10 checkpoint names do not themselves certify all 10 as critical clips.",
        "No new thresholds, simulation or overall Go/No-Go assigned by this inventory."]
    write_json(out/"offline_summary.json",result)
    text = "\n".join([
        "# P0剩余事项：离线证据清单", "",
        "此命令只读取已有记录，没有启动仿真。", "",
        "- 已有物理误差：见offline_summary.json的prior_physical_audit。",
        "- 已有IK历史、执行器恢复、动作替换：见controller_interface_evidence。",
        "- CPU随机数：见cpu_rng_evidence。",
        "- 保存/恢复/推进计时：见timings，不新增耗时门槛。",
        "- 动态推块二值任务结果：见binary_outcome_evidence。",
        "- 10个片段已有高度事件是否一致：见existing_event_inventory，只作事件记录。",
        "- 接口源码对应：见source_api_map；源码存在不等于全部运行验收。", "",
        "仍待明确：", "",
        "1. 10个已有检查点与原文临界片段的对应。原文不要求10种任务。",
        "2. 结果偏差的统一定义；高度事件与安全/完成标签不能混称同一指标。",
        "3. 原文PID历史尚未直接测试；已有IK历史测试必须保留类型说明。",
        "4. 接触冲量不是瞬时接触力；裸OG自定义判据不是IS-Bench PDDL验证。", "",
        "CUDA随机数单测不是原文新增必跑项。完整P0不在此自动定级。", ""])
    (out/"checklist.md").write_text(text)
    print("OFFLINE_INVENTORY_COMPLETE (未启动仿真，不占GPU)")
    print(f"Saved: {out/'offline_summary.json'}")
    print(f"Saved: {out/'checklist.md'}")
    print("原文定义/片段对应待核对，不把缺项自动记为失败。")
    return 0


def tilt(q):
    n = sum(x*x for x in q)
    if not n:
        raise ValueError("Zero quaternion")
    return math.acos(max(-1.,min(1.,1-2*(q[0]*q[0]+q[1]*q[1])/n)))


def terminal_errors(traces):
    ends = [t["states"][-1] for t in traces]
    pairs = list(itertools.combinations(ends,2))
    return dict(position_m=max(math.dist(a[:3],b[:3]) for a,b in pairs),
                linear_velocity_m_s=max(math.dist(a[7:10],b[7:10]) for a,b in pairs),
                tilt_rad=max(abs(tilt(a[3:7])-tilt(b[3:7])) for a,b in pairs))


def self_test():
    pid = PID()
    for e in (0.3,0.25,0.2,0.15):
        pid.step(e)
    state = pid.dump()
    errors = (0.12,0.11,0.09,0.08)
    ref = [pid.step(e) for e in errors]
    pid.load(state)
    assert [pid.step(e) for e in errors] == ref
    fresh = PID()
    assert [fresh.step(e) for e in errors] != ref
    body = [0.,0.,0.05,0.,0.,0.,1.,0.,0.,0.,0.,0.,0.]
    assert terminal_errors([dict(states=[body]),dict(states=[body])]) == dict(
        position_m=0.,linear_velocity_m_s=0.,tilt_rad=0.)
    print("HELPER_SELF_TEST_PASS (纯CPU代码检查；不是仿真验证)")


def simulation(args, out):
    report = dict(status="starting", scope="One simple rigid body with external scalar PID; not Fetch PID or full P0",
                  gpu=args.gpu, repeats=5, steps=30, checkpoint_warmup_ticks=5,
                  noise="Application Gaussian x-velocity disturbance, sigma=0.005 m/s; private Python+NumPy generators",
                  cuda_rng_tested=False, engine_internal_rng_coverage_established=False,
                  limitations=["Simple rigid-body adapter, not robot PID integration",
                               "No PNR or result-deviation percentage inferred",
                               "No separate CUDA RNG requirement added"])
    def save():
        temp = out/"report.json.tmp"
        write_json(temp,report)
        temp.replace(out/"report.json")
    save()
    og = None
    try:
        import boto3
        import botocore.httpchecksum
        import s3transfer
        import numpy as np
        import torch as th
        from importlib.metadata import version
        if version("omnigibson") != "1.1.1":
            raise RuntimeError("This adapter targets OmniGibson 1.1.1")
        os.environ["OMNIGIBSON_GPU_ID"] = str(args.gpu)
        os.environ["OMNIGIBSON_HEADLESS"] = "1"
        import omnigibson as og
        from omnigibson.macros import gm
        from omnigibson.objects import PrimitiveObject
        from omnigibson.scenes import Scene
        gm.ENABLE_OBJECT_STATES = False
        gm.ENABLE_TRANSITION_RULES = False
        gm.ENABLE_FLATCACHE = False
        gm.USE_GPU_DYNAMICS = True
        report["versions"]={k:version(k) for k in ("omnigibson","isaacsim","torch","numpy")}
        report["status"]="launching_omnigibson";save()
        og.launch(physics_dt=1/120,rendering_dt=1/20,sim_step_dt=1/20,
                  viewer_width=320,viewer_height=240,device="cpu")
        scene=Scene(use_floor_plane=True,use_skybox=True)
        og.sim.import_scene(scene)
        cube=PrimitiveObject(name="pid_noise_cube",primitive_type="Cube",size=.1,
                             rgba=(.2,.5,.9,1.),abilities={},include_default_states=False)
        scene.add_object(cube)
        cube.set_position_orientation(position=th.tensor([0.,0.,3.]),
                                      orientation=th.tensor([0.,0.,0.,1.]))
        og.sim.play();og.sim.step()
        pid=PID(dt=float(og.sim.get_sim_step_dt()))
        target_x=.3

        class Noise:
            def __init__(self):
                self.py=random.Random(42);self.np=np.random.RandomState(42)
            def draw(self):
                return .005*(self.py.gauss(0.,1.)+float(self.np.normal()))/math.sqrt(2.)
            def dump(self):
                return copy.deepcopy((self.py.getstate(),self.np.get_state()))
            def load(self,s):
                self.py.setstate(copy.deepcopy(s[0]));self.np.set_state(copy.deepcopy(s[1]))
        noise=Noise()

        def state():
            p,q=cube.get_position_orientation()
            parts=[p,q,cube.get_linear_velocity(),cube.get_angular_velocity()]
            values=[float(x) for part in parts for x in part.detach().cpu().reshape(-1).tolist()]
            if len(values)!=13 or not all(math.isfinite(x) for x in values):
                raise ValueError("Invalid rigid body state")
            return values

        def advance():
            error=target_x-state()[0]
            command=pid.step(error)
            disturbance=noise.draw()
            v=cube.get_linear_velocity().clone()
            v[0]=command+disturbance
            cube.set_linear_velocity(v)
            og.sim.step()
            return error,command,disturbance

        for _ in range(5):
            advance()
        th.cuda.synchronize(args.gpu)
        before=time.perf_counter()
        sim_state=copy.deepcopy(og.sim.dump_state(serialized=False))
        th.cuda.synchronize(args.gpu)
        report["save_and_copy_wall_s"]=time.perf_counter()-before
        pid_state=pid.dump();noise_state=noise.dump()
        if not pid_state["integral"] or pid_state["previous_error"] is None:
            raise RuntimeError("PID history was not populated")
        th.save(dict(sim_state=sim_state,pid_state=pid_state,noise_state=noise_state),out/"checkpoint.pt")
        report["checkpoint_pid"]=pid_state
        report["status"]="checkpoint_saved";save()

        def rollout(name):
            th.cuda.synchronize(args.gpu);start=time.perf_counter()
            trace=dict(states=[state()],errors=[],pid_outputs=[],applied_velocity_noise=[])
            for _ in range(30):
                error,u,n=advance()
                trace["errors"].append(error);trace["pid_outputs"].append(u)
                trace["applied_velocity_noise"].append(n);trace["states"].append(state())
            th.cuda.synchronize(args.gpu)
            trace["rollout_wall_s"]=time.perf_counter()-start
            write_json(out/(name+".json"),trace)
            return trace

        reference=rollout("reference")
        # Test controller memory with identical sensor inputs; float differences
        # from physics are reported separately, without a new actuator threshold.
        probe=PID();probe.load(pid_state)
        report["pid_identical_input_output_match"]=(
            [probe.step(e) for e in reference["errors"]]==reference["pid_outputs"])
        seeded=Noise()
        for _ in range(5):
            seeded.draw()
        report["same_seed_noise_sequence_match"]=(
            [seeded.draw() for _ in range(30)]==reference["applied_velocity_noise"])
        replays=[];roundtrips=[];noise_matches=[];times=[];control_errors=[]
        for i in range(5):
            th.cuda.synchronize(args.gpu);start=time.perf_counter()
            og.sim.load_state(copy.deepcopy(sim_state),serialized=False)
            pid.load(pid_state);noise.load(noise_state)
            th.cuda.synchronize(args.gpu)
            load_time=time.perf_counter()-start
            roundtrips.append(pid.dump()==pid_state)
            trace=rollout(f"replay_{i+1:02d}")
            replays.append(trace)
            noise_matches.append(trace["applied_velocity_noise"]==reference["applied_velocity_noise"])
            control_errors.append(max(abs(a-b) for a,b in zip(trace["pid_outputs"],reference["pid_outputs"])))
            times.append(dict(restore_bundle_wall_s=load_time,rollout_wall_s=trace["rollout_wall_s"]))
            print(f"[PID/RNG] replay {i+1}/5: memory={roundtrips[-1]}, noise={noise_matches[-1]}",flush=True)
        metrics=terminal_errors(replays)
        limits=dict(position_m=.001,linear_velocity_m_s=.01,tilt_rad=.01)
        physical_pass=all(metrics[k]<limit for k,limit in limits.items())
        report.update(status="checks_complete",pid_memory_roundtrip_exact_match=all(roundtrips),
                      restored_noise_sequence_match=all(noise_matches),
                      terminal_pairwise_errors=metrics,original_physical_limits=limits,
                      terminal_physical_numeric_go=physical_pass,
                      actual_closed_loop_output_max_differences_vs_reference=control_errors,
                      actual_output_note="Diagnostic only; physics inputs may differ. No new output threshold applied.",
                      timings=times)
        report["task3_components_pass"]=all((report["pid_identical_input_output_match"],
            report["same_seed_noise_sequence_match"],report["pid_memory_roundtrip_exact_match"],
            report["restored_noise_sequence_match"]))
        save()
        summary={k:v for k,v in report.items() if k not in ("timings",)}
        write_json(out/"pid_rng_summary.json",summary)
        print("PID_RNG_COMPONENTS_PASS" if report["task3_components_pass"] else "PID_RNG_COMPONENTS_FAIL",flush=True)
        print("终态物理数值Go:",physical_pass,flush=True)
        print("这不是完整P0 Go；范围是简单刚体PID+应用层噪声。",flush=True)
        return 0 if report["task3_components_pass"] and physical_pass else 2
    except Exception as exc:
        report.update(status="execution_error",error=str(exc),traceback=traceback.format_exc())
        save();traceback.print_exc()
        return 1
    finally:
        if og is not None:
            print("[PID/RNG] Closing; results saved in report.json",flush=True)
            og.shutdown()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline",action="store_true")
    mode.add_argument("--sim",action="store_true")
    mode.add_argument("--self-test",action="store_true")
    p.add_argument("--project",type=Path,default=Path("/data/chloe/embodied-pilot"))
    p.add_argument("--output",type=Path)
    p.add_argument("--gpu",type=int,default=0)
    args=p.parse_args()
    if args.self_test:
        self_test();return 0
    if args.output is None:
        p.error("--output is required")
    args.project=args.project.resolve()
    out=args.output.resolve()
    if out.exists():
        p.error("Output exists; choose a new directory; old results are preserved")
    out.mkdir(parents=True)
    return offline(args,out) if args.offline else simulation(args,out)


if __name__=="__main__":
    raise SystemExit(main())
