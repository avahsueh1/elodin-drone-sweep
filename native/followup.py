"""Predefined mixer diagnosis: python native/followup.py --out results/mixer-followup."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import experiment as ex
import bootstrap
import elodin as el
import jax
import jax.numpy as jnp
import numpy as np
import motors
import params
from mixer_diagnostics import allocation, decode_pwm

SEED = 20261129
TRIALS = 32


def profiles():
    original = ex.PROFILES["yaw_stress"].copy()
    small = original.copy()
    small[:, 2] /= 4
    held = original.copy()
    held[1:, 2] = 0.8
    yaw_only = original.copy()
    yaw_only[:, :2] = 0
    rp_only = original.copy()
    rp_only[:, 2] = 0
    return dict(
        original=original,
        small_yaw=small,
        held_yaw=held,
        yaw_only=yaw_only,
        roll_pitch_only=rp_only,
    )


def trace_runner(sim, ticks):
    def one(*args):
        state = ex.initial_state(sim, *args)

        def step(state, _):
            state = sim.step_fn(state)
            row = jnp.concatenate(
                [
                    sim.get(state, "body_ang_vel", "drone"),
                    sim.get(state, "motor_input", "drone"),
                    sim.get(state, "motor_pwm", "drone"),
                    sim.get(state, "torque", "drone"),
                    sim.get(state, "envelope", "drone"),
                    sim.get(state, "world_pos", "drone")[-1:],
                ]
            )
            return state, row

        state, trace = jax.lax.scan(step, state, None, length=ticks)
        final = tuple(
            sim.get(state, name, "drone")
            for name in ["metrics", "envelope", "world_pos", "world_vel"]
        )
        return final, trace

    return jax.jit(jax.vmap(one))


def static_runner(fixed):
    @el.map
    def hold_input(value: motors.MotorInput) -> motors.MotorInput:
        return value

    world = el.World()
    world.spawn(motors.Motors(), name="motors")
    mixer = bootstrap.fixed_mixer() if fixed else motors.motor_input_to_pwm
    # The released JaxSim assumes tuple outputs in step_fn. A sole output is
    # returned as an array; preserve the input as a second output to retain
    # the component/entity axes without changing the source mixer.
    sim = world.to_jax(mixer | hold_input, simulation_rate=300)

    def one(x):
        state = sim.set(sim.state, "motor_input", "motors", x)
        return sim.get(sim.step_fn(state), "motor_pwm", "motors")

    return jax.jit(jax.vmap(one))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/mixer-followup"))
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = ex.configure()
    matrix = cfg.frame.motor_matrix
    input_grid = np.array(
        [
            [r, p, y, t]
            for t in [0.2, 0.4, 0.6]
            for r, p in [(0.2, 0.1), (-0.2, 0.1), (0.0, 0.0)]
            for y in np.linspace(-1.2, 1.2, 49)
        ]
    )
    static_rows = []
    max_discrepancy = 0.0
    for variant in ["before", "after"]:
        pwm = np.asarray(static_runner(variant == "after")(input_grid))
        linear = decode_pwm(pwm, params.MOT_PWM_THST_MIN, params.MOT_PWM_THST_MAX)
        predicted, allowed, clipped, scale = allocation(
            input_grid, variant == "after", matrix
        )
        np.testing.assert_allclose(linear, predicted, atol=1e-12, rtol=1e-12)
        achieved = linear @ np.linalg.pinv(matrix)
        for i, x in enumerate(input_grid):
            static_rows.append(
                dict(
                    mixer=variant,
                    roll=x[0],
                    pitch=x[1],
                    yaw=x[2],
                    throttle=x[3],
                    allocated_roll=achieved[i, 0],
                    allocated_pitch=achieved[i, 1],
                    allocated_yaw=achieved[i, 2],
                    collective=achieved[i, 3],
                    yaw_allowed=allowed[i],
                    yaw_clipped=clipped[i],
                    rpy_scale=scale[i],
                )
            )
    write_csv(out / "static_mixer.csv", static_rows)
    trial = np.arange(TRIALS)
    inputs = ex.trial_inputs(np.ones(TRIALS), np.ones(TRIALS), trial, SEED)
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
    rows, traces = [], {}
    ticks = 1800
    clock = np.arange(ticks) / 300
    window = clock >= 1
    late = window & ((np.arange(ticks) % 300) >= 225)
    for profile, plan in profiles().items():
        ex.PROFILES[profile] = plan
        target = plan[np.arange(ticks) // 300]
        for variant in ["before", "after"]:
            print(f"Tracing {profile}/{variant}: {TRIALS} flights", flush=True)
            final, trace = trace_runner(ex.build(variant, profile), ticks)(*inputs)
            metrics, env, pos, vel = map(np.asarray, final)
            trace = np.asarray(trace)
            assert all(np.isfinite(x).all() for x in [metrics, env, pos, vel, trace])
            assert not env[:, 3].any()
            rates, command, pwm = trace[:, :, :3], trace[:, :, 3:7], trace[:, :, 7:11]
            linear = decode_pwm(pwm, params.MOT_PWM_THST_MIN, params.MOT_PWM_THST_MAX)
            predicted, allowed, clipped, scale = allocation(
                command, variant == "after", matrix
            )
            discrepancy = float(np.max(abs(predicted - linear)))
            max_discrepancy = max(max_discrepancy, discrepancy)
            np.testing.assert_allclose(linear, predicted, atol=1e-11, rtol=1e-11)
            error = rates - target
            for i in range(TRIALS):
                mask = window & (trace[i, :, 17] == 0)
                late_mask = late & mask
                final_mask = (clock >= 5) & mask
                rms = np.sqrt(np.mean(error[i, mask] ** 2, axis=0))
                # Independent check that tracing uses exactly the original scoring window.
                np.testing.assert_allclose(
                    np.sum(rms**2), metrics[i, 0] / metrics[i, 3], rtol=1e-11
                )
                rows.append(
                    dict(
                        profile=profile,
                        mixer=variant,
                        trial=i,
                        noise_seed=int(inputs[1][i]),
                        ground=bool(env[i, 2]),
                        tilt=bool(env[i, 1] > np.deg2rad(75)),
                        failed=bool(
                            env[i, 2]
                            or env[i, 1] > np.deg2rad(75)
                            or np.linalg.norm(rms) > 0.25
                        ),
                        roll_rms=rms[0],
                        pitch_rms=rms[1],
                        yaw_rms=rms[2],
                        rp_rms=np.linalg.norm(rms[:2]),
                        rate_rms=np.linalg.norm(rms),
                        late_yaw_rms=np.sqrt(np.mean(error[i, late_mask, 2] ** 2)),
                        final_second_yaw_rms=np.sqrt(
                            np.mean(error[i, final_mask, 2] ** 2)
                        ),
                        yaw_clipped_fraction=np.mean(
                            abs(command[i, mask, 2]) > allowed[i, mask] + 1e-12
                        ),
                        rpy_scaled_fraction=np.mean(scale[i, mask] < 1 - 1e-12),
                        mean_rpy_scale=np.mean(scale[i, mask]),
                        mean_abs_yaw_torque=np.mean(
                            abs(trace[i, mask, 11:15].sum(axis=-1))
                        ),
                        samples=int(mask.sum()),
                    )
                )
            traces[f"{profile}__{variant}"] = trace[0]
    write_csv(out / "flights.csv", rows)
    np.savez_compressed(out / "seed_zero_traces.npz", **traces)
    pwm_ref, thrust_ref, torque_ref, rpm_ref = cfg.thrust_curve()
    kq = np.linalg.lstsq(rpm_ref[:, None] ** 2, torque_ref, rcond=None)[0][0]
    rpm_lo, rpm_hi = np.interp(
        [params.MOT_PWM_THST_MIN, params.MOT_PWM_THST_MAX], pwm_ref, rpm_ref
    )
    torque_bound = kq * (rpm_hi**2 - rpm_lo**2) * matrix[2][matrix[2] > 0].sum()
    accel_bound = torque_bound / cfg.inertia_diagonal[2]
    meta = dict(
        seed=SEED,
        trials_per_profile_variant=TRIALS,
        total_flights=len(rows),
        profiles={k: v.tolist() for k, v in profiles().items()},
        execution="Elodin World.to_jax, JAX CPU, scan observer",
        code_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        paired_inputs_sha256=hashlib.sha256(
            b"".join(a.tobytes() for a in inputs)
        ).hexdigest(),
        trace_columns=[
            "roll_rate",
            "pitch_rate",
            "yaw_rate",
            "roll_input",
            "pitch_input",
            "yaw_input",
            "throttle",
            "pwm1",
            "pwm2",
            "pwm3",
            "pwm4",
            "torque1",
            "torque2",
            "torque3",
            "torque4",
            "min_z",
            "peak_tilt",
            "ground",
            "nonfinite",
            "z",
        ],
        trace_time="Row k: command at k/300 seconds; state after integration to (k+1)/300 seconds",
        max_diagnostic_linear_thrust_discrepancy=max_discrepancy,
        torque_coefficient=float(kq),
        rpm_bounds=[float(rpm_lo), float(rpm_hi)],
        optimistic_yaw_torque_bound_Nm=float(torque_bound),
        optimistic_yaw_acceleration_bound_rad_s2=float(accel_bound),
        minimum_1_6_rad_s_reversal_seconds=float(1.6 / accel_bound),
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    from followup_report import report

    report(out)


if __name__ == "__main__":
    main()
