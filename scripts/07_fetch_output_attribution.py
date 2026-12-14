#!/usr/bin/env python3
"""Offline effort decomposition for the outputs of 06_fetch_replay_diagnostic.py.

Standard library only: no simulator, torch, GPU use, or change to prior verdicts.
Terms are an ordered algebraic decomposition, not unique causal attribution.
Double precision reconstruction may differ from the float32 controller output;
clipping and any unrecorded behavior also appear in the reconstruction residual.
"""
import argparse
import json
import math
from pathlib import Path


def sub(a, b):
    if len(a) != len(b):
        raise ValueError("Vector dimensions differ")
    return [x-y for x, y in zip(a, b)]


def vmax(a):
    if not a or not all(math.isfinite(x) for x in a):
        raise ValueError("Empty or nonfinite vector")
    return max(abs(x) for x in a)


def mv(m, v):
    if len(m) != len(v) or any(len(row) != len(v) for row in m):
        raise ValueError("Mass-matrix dimensions differ")
    return [sum(x*y for x, y in zip(row, v)) for row in m]


def add_vectors(vectors):
    vectors = list(vectors)
    n = len(vectors[0])
    if any(len(v) != n for v in vectors):
        raise ValueError("Vector dimensions differ")
    return [sum(v[i] for v in vectors) for i in range(n)]


def extract(record, dofs, settings):
    inputs = record["inputs"]
    # Match JointController's meshgrid(dof_idx, dof_idx, indexing="xy"):
    # its effective [row, col] entry is source_mass[dof_col, dof_row].
    source_mass = inputs["mass_matrix"]
    matrix = [[source_mass[j][i] for j in dofs] for i in dofs]
    q = [inputs["joint_position"][i] for i in dofs]
    v = [inputs["joint_velocity"][i] for i in dofs]
    target = record["filter"]["filtered_joint_target"]
    if len(target) != len(dofs):
        raise ValueError("Filtered joint target dimensions differ")
    kp, kd = settings["kp"], settings["kd"]
    if not isinstance(kp, (int, float)) or not isinstance(kd, (int, float)):
        raise ValueError("This adapter expects scalar gains, as in the audited run")
    a = [kp*(t-p)-kd*w for t, p, w in zip(target, q, v)]
    def compensation(key, enabled):
        return [inputs[key][i] for i in dofs] if enabled else [0.]*len(dofs)
    cc = compensation("cc_force", settings["use_cc_compensation"])
    gravity = compensation("gravity_force", settings["use_gravity_compensation"])
    predicted = add_vectors([mv(matrix, a), cc, gravity])
    return dict(matrix=matrix, q=q, v=v, target=target, a=a, cc=cc,
                gravity=gravity, predicted=predicted, actual=record["output"])


def decompose(reference, replay, dofs, settings):
    r = extract(reference, dofs, settings)
    b = extract(replay, dofs, settings)
    kp, kd = settings["kp"], settings["kd"]
    dm = [sub(y, x) for x, y in zip(r["matrix"], b["matrix"])]
    terms = dict(
        target=mv(r["matrix"], [kp*x for x in sub(b["target"], r["target"])]),
        position=mv(r["matrix"], [-kp*x for x in sub(b["q"], r["q"])]),
        velocity=mv(r["matrix"], [-kd*x for x in sub(b["v"], r["v"])]),
        mass_matrix=mv(dm, b["a"]),
        coriolis=sub(b["cc"], r["cc"]),
        gravity=sub(b["gravity"], r["gravity"]))
    actual_delta = sub(b["actual"], r["actual"])
    predicted_delta = add_vectors(terms.values())
    residual = sub(actual_delta, predicted_delta)
    closure = sub(predicted_delta, sub(b["predicted"], r["predicted"]))
    result = dict(
        output_units="N for prismatic DOFs; N*m for revolute DOFs",
        interpretation="Signed terms, ordered decomposition using reference mass for q/velocity/target changes; not unique causal attribution",
        reference_reconstruction_max_abs_residual=vmax(sub(r["predicted"], r["actual"])),
        replay_reconstruction_max_abs_residual=vmax(sub(b["predicted"], b["actual"])),
        decomposition_algebra_max_abs_residual=vmax(closure),
        actual_output_delta_max_abs=vmax(actual_delta),
        output_delta_reconstruction_max_abs_residual=vmax(residual),
        term_max_abs={k: vmax(v) for k, v in terms.items()},
        controlled_dof_velocity_difference_max_abs=vmax(sub(b["v"], r["v"])),
        per_dof=[])
    for j, dof in enumerate(dofs):
        result["per_dof"].append(dict(
            dof=dof, actual_output_delta=actual_delta[j],
            predicted_delta=predicted_delta[j], residual=residual[j],
            **{key: value[j] for key, value in terms.items()}))
    return result


def self_test():
    settings=dict(kp=50., kd=14., use_cc_compensation=True, use_gravity_compensation=False)
    # Nonsymmetric matrix deliberately checks the audited xy indexing convention.
    def record(m, q, v, target, cc):
        result=dict(inputs=dict(mass_matrix=m, joint_position=q, joint_velocity=v, cc_force=cc),
                    filter=dict(filtered_joint_target=target), output=[0., 0.])
        result["output"] = extract(result, [0, 1], settings)["predicted"]
        return result
    r=record([[2., .3], [.4, 3.]], [.1,.2], [.01,.02], [.11,.21], [.001,.002])
    b=record([[2.1,.31],[.41,3.1]], [.101,.201], [.011,.023], [.112,.213], [.002,.004])
    result=decompose(r,b,[0,1],settings)
    assert result["output_delta_reconstruction_max_abs_residual"] < 1e-12
    assert result["decomposition_algebra_max_abs_residual"] < 1e-12
    assert extract(r,[0,1],settings)["matrix"]==[[2.,.4],[.3,3.]]
    # One-coordinate velocity change has exactly the damping contribution.
    b=record([[2.,.3],[.4,3.]], [.1,.2], [.011,.02], [.11,.21], [.001,.002])
    result=decompose(r,b,[0,1],settings)
    assert vmax([result["term_max_abs"][k] for k in ["target","position","mass_matrix","coriolis","gravity"]])==0
    assert abs(result["term_max_abs"]["velocity"]-.028)<1e-12
    print("OFFLINE_ATTRIBUTION_SELF_TEST_PASS (algebra only; no simulator)")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="outputs/p0_fetch_diag_run1")
    parser.add_argument("--output", default=None)
    parser.add_argument("--self-test", action="store_true")
    args=parser.parse_args()
    if args.self_test:
        self_test(); return
    root=Path(args.input)
    def read(name):
        return json.loads((root/name).read_text())
    report=read("report.json")
    settings=report["diagnostic_scope"]
    dofs=report["controller_output_dof_indices"]
    if not report["controller_output_metadata"]["use_impedances"]:
        raise ValueError("Expected the recorded impedance controller")
    ref=read("reference_diagnostic.json")
    ref_trace=read("reference.json")
    result=dict(original_screening_status=report["status"],
                scope="Offline decomposition; does not modify any prior verdict or simulator state",
                note="Residuals may include float32 rounding, clipping, or behavior not captured by this algebra. Interpret terms only if reconstruction is sufficiently close.",
                comparisons=[])
    for item in report["replays"]:
        name=f"replay_{item['replay']:02d}"
        replay=read(name+"_diagnostic.json")
        trace=read(name+".json")
        first=decompose(ref[0],replay[0],dofs,settings)
        first["branch"]=name
        first["velocity_alignment"]=dict(
            initial_state_all_joint_difference=vmax(sub(trace["states"][0]["joint_vel"],ref_trace["states"][0]["joint_vel"])),
            initial_state_controlled_joint_difference=vmax([trace["states"][0]["joint_vel"][i]-ref_trace["states"][0]["joint_vel"][i] for i in dofs]),
            reference_first_callback_vs_initial_state=vmax(sub(ref[0]["inputs"]["joint_velocity"],ref_trace["states"][0]["joint_vel"])),
            replay_first_callback_vs_initial_state=vmax(sub(replay[0]["inputs"]["joint_velocity"],trace["states"][0]["joint_vel"])))
        first["first_12_steps"]=[dict(tick=i+1, **{k:d[k] for k in ["actual_output_delta_max_abs", "output_delta_reconstruction_max_abs_residual", "term_max_abs"]})
            for i,(x,y) in enumerate(zip(ref,replay)) for d in [decompose(x,y,dofs,settings)]]
        result["comparisons"].append(first)
    output=Path(args.output) if args.output else root/"force_attribution.json"
    # Do not overwrite existing reports, raw data, or an earlier decomposition.
    with output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    compact={k:v for k,v in result.items() if k!="comparisons"}
    compact["comparisons"]=[{k:v for k,v in item.items() if k not in ["per_dof","first_12_steps"]} for item in result["comparisons"]]
    print(json.dumps(compact,indent=2,allow_nan=False))
    print(f"\nFull output saved to {output}")


if __name__=="__main__":
    main()
