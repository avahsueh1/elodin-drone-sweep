"""Run a deterministic turn-and-return demo in the actual Elodin SDK."""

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
import control
import motors
import telemetry
import util
from maneuver_plan import make_plan, trajectory, score
from yaw_shaping import torque_bound
from run import source_hashes

Sample = ty.Annotated[
    jax.Array,
    el.Component("maneuver_sample", el.ComponentType(el.PrimitiveType.F64, (16,))),
]


@dataclass
class FlightLog(el.Archetype):
    maneuver_sample: Sample = field(default_factory=lambda: jnp.zeros(16))


@el.map
def observe(
    clock: ex.Clock,
    pos: el.WorldPos,
    rates: telemetry.BodyAngVel,
    pwm: motors.MotorPwm,
    env: ex.Envelope,
) -> Sample:
    return jnp.concatenate(
        [
            jnp.reshape(clock, (1,)),
            util.quat_to_euler(pos.angular()),
            rates,
            pos.linear()[2:3],
            pwm,
            env,
        ]
    )


def build(
    plan,
    mixer,
    abrupt=False,
    rate_controller=None,
    extra_archetypes=(),
    sensor_noise=False,
    yaw_lead=0.0,
    as_world=False,
    corrected_torque=False,
):
    ticks = round(plan.end * plan.hz)
    references = jnp.asarray(trajectory(plan, np.arange(ticks) / plan.hz, abrupt))

    @el.map
    def target(clock: ex.Clock, pos: el.WorldPos) -> control.AngVelSetpoint:
        tick = jnp.minimum(jnp.rint(clock * plan.hz).astype(jnp.int32), ticks - 1)
        heading, yaw_rate, yaw_acceleration = references[tick]
        roll, pitch, yaw = util.quat_to_euler(pos.angular())
        error = jnp.arctan2(jnp.sin(heading - yaw), jnp.cos(heading - yaw))
        euler_rates = jnp.array(
            [
                -2 * roll,
                -2 * pitch,
                jnp.clip(
                    yaw_rate + yaw_lead * yaw_acceleration + 0.6 * error, -0.6, 0.6
                ),
            ]
        )
        return util.euler_to_angular_rate(pos.angular(), euler_rates)

    return ex.build(
        mixer,
        "pitch",
        sensor_noise=sensor_noise,
        target_system=target,
        rate_controller=rate_controller,
        extra_archetypes=[FlightLog(), *extra_archetypes],
        observer=observe,
        as_world=as_world,
        corrected_torque=corrected_torque,
    )


def run_flight(plan, mixer, abrupt):
    sim = build(plan, mixer, abrupt)
    args = (
        jnp.array([1.0, 1.0, 0.4]),
        jnp.uint64(0),
        jnp.zeros(3),
        jnp.zeros(3),
        jnp.zeros(3),
        jnp.float64(10),
    )
    state = ex.initial_state(sim, *args)

    def step(state, _):
        state = sim.step_fn(state)
        return state, sim.get(state, "maneuver_sample", "drone")

    run = jax.jit(
        lambda s: jax.lax.scan(step, s, None, length=round(plan.end * plan.hz))
    )
    _, trace = run(state)
    trace = np.asarray(trace)
    assert np.isfinite(trace).all() and not trace[:, -1].any()
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/maneuver-milestone"))
    parser.add_argument("--angle-deg", type=float, default=90.0)
    parser.add_argument("--requested-duration", type=float, default=2.0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bound = torque_bound()
    acceleration = 0.25 * bound["nominal_acceleration"]
    rows, traces, plans = [], {}, {}
    for sign in [1, -1]:
        plan = make_plan(
            sign * abs(args.angle_deg),
            args.requested_duration,
            max_acceleration=acceleration,
        )
        plans[str(sign)] = plan.metadata()
        for mixer in ["before", "after"]:
            for strategy in ["planned", "abrupt"]:
                name = f"{sign}_{mixer}_{strategy}"
                print(
                    f"{name}: {plan.duration:.3f} s per leg; {plan.end:.3f} s mission",
                    flush=True,
                )
                trace = run_flight(plan, mixer, strategy == "abrupt")
                traces[name] = trace
                rows.append(
                    dict(
                        case=name,
                        sign=sign,
                        mixer=mixer,
                        strategy=strategy,
                        **score(plan, trace),
                    )
                )
                jax.clear_caches()
                gc.collect()
    np.savez_compressed(args.out / "traces.npz", **traces)
    (args.out / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    metadata = dict(
        plans=plans,
        torque_bound=bound,
        code_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        source_sha256=source_hashes(),
        dependencies={
            p: importlib.metadata.version(p) for p in ["elodin", "jax", "numpy"]
        },
        simulation="Elodin World.to_jax, JAX CPU, control 300 Hz / physics 900 Hz",
        initial_state=dict(
            euler=[0, 0, 0],
            body_rate=[0, 0, 0],
            velocity=[0, 0, 0],
            height=10,
            motor_strength=1,
            throttle=0.4,
            sensor_noise=False,
        ),
        controller=dict(heading_gain=0.6, leveling_gain=2, yaw_command_limit=0.6),
        trace_columns=[
            "time",
            "roll",
            "pitch",
            "yaw",
            "p",
            "q",
            "r",
            "height",
            "pwm1",
            "pwm2",
            "pwm3",
            "pwm4",
            "min_z",
            "peak_tilt",
            "ground",
            "nonfinite",
        ],
        trace_sha256=hashlib.sha256((args.out / "traces.npz").read_bytes()).hexdigest(),
    )
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    from maneuver_report import report

    report(args.out)
    assert all(r["passed"] for r in rows if r["strategy"] == "planned"), (
        "Planned maneuver acceptance failed; inspect saved results"
    )


if __name__ == "__main__":
    main()
