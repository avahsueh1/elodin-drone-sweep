"""Train yaw-only PID gains, freeze selection, evaluate on fresh seeds."""

from dataclasses import dataclass, field
import argparse
import gc
import hashlib
import itertools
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
from run import source_hashes
from yaw_envelope import plan_for
from yaw_tuning_analysis import write_csv, select_candidates, report

BASE = np.array([2.5, 0.02, 0.01])
STRENGTHS = [0.8, 1.0, 1.2, 1.6]
PROFILES = list(itertools.product([0.2, 0.4, 0.8], [1, 2]))
SEEDS = {"training": 20261201, "evaluation": 20261202}
YawGains = ty.Annotated[
    jax.Array,
    el.Component("tuned_yaw_gains", el.ComponentType(el.PrimitiveType.F64, (3,))),
]
TuneStats = ty.Annotated[
    jax.Array, el.Component("tune_stats", el.ComponentType(el.PrimitiveType.F64, (8,)))
]


@dataclass
class Tuning(el.Archetype):
    tuned_yaw_gains: YawGains = field(default_factory=lambda: jnp.asarray(BASE))
    tune_stats: TuneStats = field(default_factory=lambda: jnp.zeros(8))


@el.map
def yaw_controller(
    state: control.RatePIDState, trial: ex.TrialParams, yaw_gains: YawGains
) -> motors.MotorInput:
    gains = (
        jnp.asarray(config.Config.GLOBAL.control.rate_pid_gains).at[:, 2].set(yaw_gains)
    )
    mv = trial[0] * jnp.sum(state * gains, axis=0)
    return jnp.concatenate([mv, trial[2:3]])


def build_tuned(variant, profile, dwell):
    @el.map
    def observe(
        clock: ex.Clock,
        target: control.AngVelSetpoint,
        rates: telemetry.BodyAngVel,
        pwm: motors.MotorPwm,
        command: motors.MotorInput,
        env: ex.Envelope,
        old: TuneStats,
    ) -> TuneStats:
        # Observer follows advance; recover the index of the interval just simulated.
        tick = jnp.rint(clock * 300).astype(jnp.int32) - 1
        active = (tick >= 300) & (tick < 5100) & (env[2] == 0) & (env[3] == 0)
        tail = active & (((tick - 300) % (dwell * 300)) >= 0.75 * dwell * 300)
        err = rates - target
        actuator = (pwm - params.MOT_PWM_THST_MIN) / (
            params.MOT_PWM_THST_MAX - params.MOT_PWM_THST_MIN
        )
        linear = 0.65 * actuator**2 + 0.35 * actuator
        matrix = jnp.asarray(config.Config.GLOBAL.frame.motor_matrix)
        allocated_rp = linear @ matrix[:2].T  # both rows are orthonormal
        requested = jnp.linalg.norm(command[:2])
        scale = jnp.where(
            requested > 1e-12,
            jnp.clip(
                jnp.linalg.norm(allocated_rp) / jnp.maximum(requested, 1e-12), 0, 1
            ),
            1.0,
        )
        return old + jnp.array(
            [
                jnp.where(active, err[2] ** 2, 0),
                jnp.where(active, jnp.sum(err[:2] ** 2), 0),
                active,
                jnp.where(tail, err[2] ** 2, 0),
                tail,
                jnp.where(active, scale, 0),
                jnp.where(active, rates[2] * target[2], 0),
                jnp.where(active, target[2] ** 2, 0),
            ]
        )

    return ex.build(
        variant,
        profile,
        rate_controller=yaw_controller,
        extra_archetypes=[Tuning()],
        observer=observe,
    )


def make_runner(sim, ticks=5400):
    def one(*args):
        state = ex.initial_state(sim, *args[:-1])
        state = sim.set(state, "tuned_yaw_gains", "drone", args[-1])
        state = jax.lax.fori_loop(0, ticks, lambda _, s: sim.step_fn(s), state)
        return tuple(
            sim.get(state, n, "drone")
            for n in ["metrics", "envelope", "world_pos", "world_vel", "tune_stats"]
        )

    return jax.jit(jax.vmap(one))


def candidates(strength):
    grid = list(
        itertools.product(
            [0.25, 0.5, 1.0, 2.5, 5.0, 10.0], [0.0, 0.02, 0.1], [0.0, 0.01, 0.1]
        )
    )
    return (
        [BASE.copy()]
        + [np.array(g) for g in grid if tuple(g) != tuple(BASE)]
        + [BASE / strength]
    )


def batch(stage, selected=None):
    records = []
    for strength in STRENGTHS:
        choices = (
            [(i, "candidate", g) for i, g in enumerate(candidates(strength))]
            if stage == "training"
            else [
                (0, "baseline", BASE),
                (54, "inverse", BASE / strength),
                (
                    selected[str(strength)]["candidate"],
                    "tuned",
                    np.array([selected[str(strength)][k] for k in ["p", "i", "d"]]),
                ),
            ]
        )
        for candidate, strategy, gains in choices:
            for trial in range(4 if stage == "training" else 32):
                records.append(
                    dict(
                        strength=strength,
                        candidate=candidate,
                        strategy=strategy,
                        trial=trial,
                        p=float(gains[0]),
                        i=float(gains[1]),
                        d=float(gains[2]),
                    )
                )
    inputs = ex.trial_inputs(
        np.ones(len(records)),
        np.array([r["strength"] for r in records]),
        np.array([r["trial"] for r in records]),
        SEEDS[stage],
    )
    gains = np.array([[r[k] for k in ["p", "i", "d"]] for r in records])
    return records, inputs, gains


def run_stage(stage, out, selected=None, prepared=None):
    records, inputs, gains = batch(stage, selected) if prepared is None else prepared
    np.savez(
        out / f"{stage}_inputs.npz",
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
        yaw_gains=gains,
    )
    digest = hashlib.sha256(b"".join(a.tobytes() for a in (*inputs, gains))).hexdigest()
    rows = []
    for amplitude, dwell in PROFILES:
        ex.PROFILES["yaw_tuning"] = plan_for(amplitude, dwell)
        for variant in ["before", "after"]:
            print(
                f"{stage}: amplitude={amplitude}, dwell={dwell}, {variant}, {len(records)} flights",
                flush=True,
            )
            metrics, env, pos, vel, stats = map(
                np.asarray,
                make_runner(build_tuned(variant, "yaw_tuning", dwell))(*inputs, gains),
            )
            assert (
                all(np.isfinite(x).all() for x in [metrics, env, pos, vel, stats])
                and not env[:, 3].any()
            )
            for j, r in enumerate(records):
                assert stats[j, 2] > 0 and stats[j, 4] > 0
                rms = float(np.sqrt(metrics[j, 0] / metrics[j, 3]))
                yaw = float(np.sqrt(stats[j, 0] / stats[j, 2]))
                rp = float(np.sqrt(stats[j, 1] / stats[j, 2]))
                ground = bool(env[j, 2])
                tilt = bool(env[j, 1] > np.deg2rad(75))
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
                        rp_rms=rp,
                        normalized_yaw_rms=yaw / amplitude,
                        tail_yaw_rms=float(np.sqrt(stats[j, 3] / stats[j, 4])),
                        mean_rpy_scale=float(stats[j, 5] / stats[j, 2]),
                        in_phase_response=float(stats[j, 6] / stats[j, 7]),
                        active_samples=int(stats[j, 2]),
                        min_z=float(env[j, 0]),
                        peak_tilt_deg=float(np.rad2deg(env[j, 1])),
                    )
                )
            write_csv(out / f"{stage}.csv", rows)
            del metrics, env, pos, vel, stats
            jax.clear_caches()
            gc.collect()
    return rows, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/yaw-tuning"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    training, train_hash = run_stage("training", out)
    scores, selected = select_candidates(training)
    write_csv(out / "candidate_scores.csv", scores)
    (out / "selected.json").write_text(json.dumps(selected, indent=2) + "\n")
    print("Frozen selection: " + json.dumps(selected), flush=True)
    selection_hash = hashlib.sha256((out / "selected.json").read_bytes()).hexdigest()
    evaluation, eval_hash = run_stage("evaluation", out, selected)
    assert (
        hashlib.sha256((out / "selected.json").read_bytes()).hexdigest()
        == selection_hash
    )
    import importlib.metadata

    metadata = dict(
        training_flights=len(training),
        evaluation_flights=len(evaluation),
        seeds=SEEDS,
        training_inputs_sha256=train_hash,
        evaluation_inputs_sha256=eval_hash,
        selected_sha256=selection_hash,
        code_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        source_sha256=source_hashes(),
        dependencies={
            p: importlib.metadata.version(p)
            for p in ["elodin", "jax", "jaxlib", "numpy", "matplotlib"]
        },
        execution="Elodin World.to_jax / JAX CPU; streaming observer, 18 s, control 300 Hz, physics 900 Hz",
        failure_criteria=dict(rate_rms=0.25, tilt_deg=75, ground_z=0),
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    report(out)


if __name__ == "__main__":
    main()
