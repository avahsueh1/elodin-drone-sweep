"""Fixed, torque-capacity-limited reference experiment; original-command scoring."""

from dataclasses import dataclass, field
import argparse
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import typing as ty
import experiment as ex
import elodin as el
import jax
import jax.numpy as jnp
import numpy as np
import config
import control
import motors
import params
import telemetry
import sim as drone
from run import source_hashes
from yaw_envelope import plan_for
from yaw_tuning import STRENGTHS, PROFILES
from yaw_tuning_analysis import write_csv, report

STRATEGIES = {"baseline": 0.0, "torque_limit": 1.0, "half_limit": 0.5}
SEED = 20261204
Fraction = ty.Annotated[jax.Array, el.Component("shape_fraction", el.ComponentType.F64)]
Reference = ty.Annotated[jax.Array, el.Component("yaw_reference", el.ComponentType.F64)]
Slope = ty.Annotated[jax.Array, el.Component("reference_slope", el.ComponentType.F64)]
Stats = ty.Annotated[
    jax.Array,
    el.Component("shape_stats", el.ComponentType(el.PrimitiveType.F64, (15,))),
]


@dataclass
class Shaping(el.Archetype):
    shape_fraction: Fraction = field(default_factory=lambda: jnp.float64(0))
    yaw_reference: Reference = field(default_factory=lambda: jnp.float64(0))
    reference_slope: Slope = field(default_factory=lambda: jnp.float64(0))
    shape_stats: Stats = field(default_factory=lambda: jnp.zeros(15))


def torque_bound():
    cfg = ex.configure()
    pwm, _, torque, rpm = cfg.thrust_curve()
    coefficient = np.linalg.lstsq(rpm[:, None] ** 2, torque, rcond=None)[0][0]
    low, high = np.interp([params.MOT_PWM_THST_MIN, params.MOT_PWM_THST_MAX], pwm, rpm)
    factors = np.asarray(cfg.frame.motor_matrix)[2]
    maximum = coefficient * (high**2 - low**2) * factors[factors > 0].sum()
    return dict(
        torque_coefficient=float(coefficient),
        rpm_low=float(low),
        rpm_high=float(high),
        nominal_torque=float(maximum),
        nominal_acceleration=float(maximum / cfg.inertia_diagonal[2]),
    )


def slew(old, requested, limit):
    return old + jnp.clip(
        requested - old, -limit / ex.CONTROL_HZ, limit / ex.CONTROL_HZ
    )


def build_shaped(variant, profile, dwell):
    acceleration = torque_bound()["nominal_acceleration"]
    plan = jnp.asarray(ex.PROFILES[profile])

    def request(clock):
        return plan[
            jnp.minimum(jnp.floor(clock + 1e-9).astype(jnp.int32), len(plan) - 1)
        ]

    @el.map
    def target(
        clock: ex.Clock, trial: ex.TrialParams, fraction: Fraction, old: Reference
    ) -> tuple[control.AngVelSetpoint, Reference, Slope]:
        raw = request(clock)
        ref = jnp.where(
            fraction > 0, slew(old, raw[2], acceleration * trial[1] * fraction), raw[2]
        )
        return raw.at[2].set(ref), ref, (ref - old) * ex.CONTROL_HZ

    @el.map
    def raw_score(
        clock: ex.Clock,
        rates: telemetry.BodyAngVel,
        pwm: motors.MotorPwm,
        env: ex.Envelope,
        old: ex.Metrics,
    ) -> ex.Metrics:
        error = rates - request(clock)
        count = (clock >= 1 - 1e-9) & (env[2] == 0) & (env[3] == 0)
        se = jnp.where(count, error**2, jnp.zeros(3))
        saturated = (pwm <= params.MOT_PWM_THST_MIN + 1) | (
            pwm >= params.MOT_PWM_THST_MAX - 1
        )
        return old + jnp.array(
            [
                se.sum(),
                se[:2].sum(),
                se[2],
                count,
                jnp.where(count, saturated.astype(jnp.float64).mean(), 0),
                count,
            ]
        )

    @el.map
    def observe(
        clock: ex.Clock,
        target: control.AngVelSetpoint,
        rates: telemetry.BodyAngVel,
        pwm: motors.MotorPwm,
        command: motors.MotorInput,
        env: ex.Envelope,
        slope: Slope,
        torque: drone.Torque,
        old: Stats,
    ) -> Stats:
        tick = jnp.rint(clock * 300).astype(jnp.int32) - 1
        raw = request(tick / 300)
        full = (tick >= 300) & (env[2] == 0) & (env[3] == 0)
        active = full & (tick < 5100)
        tail = active & (((tick - 300) % (dwell * 300)) >= 0.75 * dwell * 300)
        err = rates - raw
        actuator = (pwm - params.MOT_PWM_THST_MIN) / (
            params.MOT_PWM_THST_MAX - params.MOT_PWM_THST_MIN
        )
        linear = 0.65 * actuator**2 + 0.35 * actuator
        allocated = linear @ jnp.asarray(config.Config.GLOBAL.frame.motor_matrix)[:2].T
        requested = jnp.linalg.norm(command[:2])
        scale = jnp.where(
            requested > 1e-12,
            jnp.clip(jnp.linalg.norm(allocated) / jnp.maximum(requested, 1e-12), 0, 1),
            1.0,
        )
        delta = jnp.array(
            [
                jnp.where(active, err[2] ** 2, 0),
                jnp.where(active, jnp.sum(err[:2] ** 2), 0),
                active,
                jnp.where(tail, err[2] ** 2, 0),
                tail,
                jnp.where(active, (rates[2] - target[2]) ** 2, 0),
                jnp.where(active, (target[2] - raw[2]) ** 2, 0),
                jnp.where(active, rates[2] * raw[2], 0),
                jnp.where(active, raw[2] ** 2, 0),
                jnp.where(active, scale, 0),
                active & (jnp.abs(target[2] - raw[2]) > 1e-9),
                jnp.where(full, jnp.sum((rates - target) ** 2), 0),
                full,
                0,
                0,
            ]
        )
        return (
            (old + delta)
            .at[13]
            .set(jnp.maximum(old[13], jnp.abs(slope)))
            .at[14]
            .set(jnp.maximum(old[14], jnp.abs(torque.sum())))
        )

    return ex.build(
        variant,
        profile,
        extra_archetypes=[Shaping()],
        target_system=target,
        score_system=raw_score,
        observer=observe,
    )


def make_runner(sim, ticks=5400, with_trace=False):
    def one(*args):
        state = ex.initial_state(sim, *args[:-1])
        state = sim.set(state, "shape_fraction", "drone", args[-1])

        def step(s, _):
            s = sim.step_fn(s)
            return s, jnp.concatenate(
                [
                    sim.get(s, "body_ang_vel", "drone"),
                    jnp.reshape(sim.get(s, "yaw_reference", "drone"), (1,)),
                ]
            )

        if with_trace:
            state, trace = jax.lax.scan(step, state, None, length=ticks)
        else:
            state = jax.lax.fori_loop(0, ticks, lambda _, s: sim.step_fn(s), state)
        final = tuple(
            sim.get(state, n, "drone")
            for n in ["metrics", "envelope", "world_pos", "world_vel", "shape_stats"]
        )
        return (final, trace) if with_trace else final

    return jax.jit(jax.vmap(one))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/yaw-shaping"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    records = [
        dict(strength=s, candidate=i, strategy=name, trial=t, p=2.5, i=0.02, d=0.01)
        for s in STRENGTHS
        for i, name in enumerate(STRATEGIES)
        for t in range(64)
    ]
    inputs = ex.trial_inputs(
        np.ones(len(records)),
        np.array([r["strength"] for r in records]),
        np.array([r["trial"] for r in records]),
        SEED,
    )
    fractions = np.array([STRATEGIES[r["strategy"]] for r in records])
    np.savez(
        out / "evaluation_inputs.npz",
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
        shape_fraction=fractions,
    )
    rows, traces = [], {}
    bound = torque_bound()
    for amplitude, dwell in PROFILES:
        ex.PROFILES["shaping"] = plan_for(amplitude, dwell)
        for variant in ["before", "after"]:
            print(
                f"{amplitude=} {dwell=} {variant}: {len(records)} flights", flush=True
            )
            capture = amplitude == 0.8 and dwell == 1
            result = make_runner(
                build_shaped(variant, "shaping", dwell), with_trace=capture
            )(*inputs, fractions)
            if capture:
                result, trace = result
                for j, r in enumerate(records):
                    if r["strength"] == 1 and r["trial"] == 0:
                        traces[f"{variant}_{r['strategy']}"] = np.asarray(trace[j])
                del trace
            metrics, env, pos, vel, stats = map(np.asarray, result)
            assert (
                all(np.isfinite(x).all() for x in [metrics, env, pos, vel, stats])
                and not env[:, 3].any()
            )
            for j, r in enumerate(records):
                v = stats[j]
                assert v[2] > 0 and v[4] > 0 and v[12] > 0
                rms = float(np.sqrt(metrics[j, 0] / metrics[j, 3]))
                yaw = float(np.sqrt(v[0] / v[2]))
                shaped = float(np.sqrt(v[11] / v[12]))
                ground, tilt = bool(env[j, 2]), bool(env[j, 1] > np.deg2rad(75))
                limit = bound["nominal_acceleration"] * r["strength"] * fractions[j]
                if fractions[j] > 0:
                    assert v[13] <= limit + 1e-10
                rows.append(
                    dict(
                        **r,
                        amplitude=amplitude,
                        dwell=dwell,
                        mixer=variant,
                        noise_seed=int(inputs[1][j]),
                        failed=bool(ground or tilt or rms > 0.25),
                        ground=ground,
                        tilt=tilt,
                        tracking=bool(rms > 0.25),
                        rate_rms=rms,
                        yaw_rms=yaw,
                        rp_rms=float(np.sqrt(v[1] / v[2])),
                        normalized_yaw_rms=yaw / amplitude,
                        tail_yaw_rms=float(np.sqrt(v[3] / v[4])),
                        mean_rpy_scale=float(v[9] / v[2]),
                        in_phase_response=float(v[7] / v[8]),
                        active_samples=int(v[2]),
                        min_z=float(env[j, 0]),
                        peak_tilt_deg=float(np.rad2deg(env[j, 1])),
                        shaped_yaw_rms=float(np.sqrt(v[5] / v[2])),
                        reference_deviation_rms=float(np.sqrt(v[6] / v[2])),
                        reference_modified_fraction=float(v[10] / v[2]),
                        shaped_rate_rms=shaped,
                        shaped_failed=bool(ground or tilt or shaped > 0.25),
                        peak_reference_acceleration=float(v[13]),
                        acceleration_limit=float(limit),
                        peak_observed_yaw_torque=float(v[14]),
                    )
                )
            write_csv(out / "evaluation.csv", rows)
            del result, metrics, env, pos, vel, stats
            jax.clear_caches()
            gc.collect()
    np.savez_compressed(out / "representative_traces.npz", **traces)
    metadata = dict(
        evaluation_flights=len(rows),
        evaluation_trials_per_cell=64,
        seed=SEED,
        strategies=list(STRATEGIES),
        fractions=STRATEGIES,
        torque_bound=bound,
        evaluation_inputs_sha256=hashlib.sha256(
            b"".join(a.tobytes() for a in (*inputs, fractions))
        ).hexdigest(),
        code_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        source_sha256=source_hashes(),
        dependencies={
            p: importlib.metadata.version(p)
            for p in ["elodin", "jax", "jaxlib", "numpy", "matplotlib"]
        },
        execution="Elodin World.to_jax / JAX CPU; 18 s; control 300 Hz, physics 900 Hz",
        report_subtitle="Original gains; all main metrics use the ORIGINAL requested command",
        trace_case=dict(strength=1, amplitude=0.8, dwell=1, trial=0),
        failure_criteria=dict(rate_rms=0.25, tilt_deg=75, ground_z=0),
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    report(out)


if __name__ == "__main__":
    main()
