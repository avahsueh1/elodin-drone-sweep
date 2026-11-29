"""Fixed-duration paired yaw amplitude/dwell/motor-strength experiment."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import gc

import experiment as ex
import jax
import numpy as np
import params
from followup import trace_runner, write_csv
from mixer_diagnostics import allocation, decode_pwm
from run import source_hashes

AMPLITUDES = [0.1, 0.2, 0.4, 0.8]
DWELLS = [1, 2, 4, 8]
STRENGTHS = [0.65, 0.8, 1.0, 1.2, 1.6]
SEED = 20261130
TRIALS = 16
SECONDS = 18


def plan_for(amplitude, dwell):
    plan = np.zeros((SECONDS, 3))
    rp = np.array([[0.2, 0.1], [-0.2, 0.1], [0.2, -0.1], [-0.2, -0.1]])
    for second in range(16):
        plan[1 + second, :2] = rp[second % 4]
        plan[1 + second, 2] = amplitude * (-1) ** (second // dwell)
    return plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/yaw-envelope"))
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    strength, trial = np.meshgrid(STRENGTHS, np.arange(TRIALS), indexing="ij")
    strength, trial = strength.ravel(), trial.ravel()
    inputs = ex.trial_inputs(np.ones(len(trial)), strength, trial, SEED)
    np.savez(
        out / "paired_inputs.npz",
        **dict(
            zip(
                [
                    "parameters",
                    "noise_seed",
                    "euler",
                    "body_rate",
                    "velocity",
                    "height",
                ],
                inputs,
            )
        ),
    )
    matrix = ex.configure().frame.motor_matrix
    tick = np.arange(SECONDS * 300)
    active = (tick >= 300) & (tick < 17 * 300)
    rows = []
    max_discrepancy = 0.0
    for amplitude in AMPLITUDES:
        for dwell in DWELLS:
            plan = plan_for(amplitude, dwell)
            ex.PROFILES["envelope_probe"] = plan
            target = plan[tick // 300]
            tail = active & (((tick - 300) % (dwell * 300)) >= 0.75 * dwell * 300)
            for variant in ["before", "after"]:
                print(
                    f"A={amplitude}, dwell={dwell}s, {variant}: {len(trial)} flights",
                    flush=True,
                )
                final, trace = trace_runner(
                    ex.build(variant, "envelope_probe"), len(tick)
                )(*inputs)
                metrics, env, pos, vel = map(np.asarray, final)
                trace = np.asarray(trace)
                assert all(
                    np.isfinite(x).all() for x in [metrics, env, pos, vel, trace]
                )
                assert not env[:, 3].any()
                command = trace[:, :, 3:7]
                linear = decode_pwm(
                    trace[:, :, 7:11], params.MOT_PWM_THST_MIN, params.MOT_PWM_THST_MAX
                )
                predicted, allowed, clipped, scale = allocation(
                    command, variant == "after", matrix
                )
                max_discrepancy = max(
                    max_discrepancy, float(np.max(abs(linear - predicted)))
                )
                np.testing.assert_allclose(linear, predicted, atol=1e-11, rtol=1e-11)
                error = trace[:, :, :3] - target
                for i in range(len(trial)):
                    mask = active & (trace[i, :, 17] == 0)
                    late = tail & mask
                    assert mask.any(), "No pre-ground active samples"
                    yaw = np.sqrt(np.mean(error[i, mask, 2] ** 2))
                    rp = np.sqrt(np.mean(np.sum(error[i, mask, :2] ** 2, axis=-1)))
                    rms = np.sqrt(metrics[i, 0] / metrics[i, 3])
                    ground = bool(env[i, 2])
                    tilt = bool(env[i, 1] > np.deg2rad(75))
                    rows.append(
                        dict(
                            amplitude=amplitude,
                            dwell=dwell,
                            strength=strength[i],
                            mixer=variant,
                            trial=int(trial[i]),
                            noise_seed=int(inputs[1][i]),
                            failed=bool(ground or tilt or rms > 0.25),
                            ground=ground,
                            tilt=tilt,
                            tracking=bool(rms > 0.25),
                            rate_rms=rms,
                            active_yaw_rms=yaw,
                            active_rp_rms=rp,
                            normalized_yaw_rms=yaw / amplitude,
                            tail_yaw_rms=float(np.sqrt(np.mean(error[i, late, 2] ** 2)))
                            if late.any()
                            else None,
                            active_samples=int(mask.sum()),
                            scored_samples=int(metrics[i, 3]),
                            mean_rpy_scale=np.mean(scale[i, mask]),
                            rpy_scaled_fraction=np.mean(scale[i, mask] < 1 - 1e-12),
                            min_z=env[i, 0],
                            peak_tilt_deg=np.rad2deg(env[i, 1]),
                        )
                    )
                write_csv(out / "trials.csv", rows)
                del (
                    final,
                    trace,
                    metrics,
                    env,
                    pos,
                    vel,
                    command,
                    linear,
                    predicted,
                    allowed,
                    clipped,
                    scale,
                    error,
                )
                jax.clear_caches()
                gc.collect()
    import importlib.metadata

    meta = dict(
        amplitudes=AMPLITUDES,
        dwells=DWELLS,
        strengths=STRENGTHS,
        trials_per_cell=TRIALS,
        total_flights=len(rows),
        seconds=SECONDS,
        active_seconds=16,
        seed=SEED,
        control_hz=300,
        physics_hz=900,
        execution="Elodin World.to_jax + JAX CPU; original source mixers",
        code_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        source_sha256=source_hashes(),
        dependencies={
            p: importlib.metadata.version(p)
            for p in ["elodin", "jax", "jaxlib", "numpy", "matplotlib"]
        },
        paired_inputs_sha256=hashlib.sha256(
            b"".join(a.tobytes() for a in inputs)
        ).hexdigest(),
        max_diagnostic_discrepancy=max_discrepancy,
        nominal_yaw_acceleration_bound=0.41332141725746246,
        failure_criteria=dict(rate_rms=0.25, tilt_deg=75, ground_z=0),
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    from yaw_envelope_report import report

    report(out)


if __name__ == "__main__":
    main()
