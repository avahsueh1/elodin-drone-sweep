"""Altitude hold for the deterministic yaw maneuver demonstration."""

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
from altitude_control import feedback, throttle_for_force
from maneuver import build
from maneuver_plan import make_plan, score
from yaw_shaping import torque_bound
from run import source_hashes
from rpm_feedback import measured_rpm

Integral = ty.Annotated[
    jax.Array, el.Component("height_integral", el.ComponentType.F64)
]
Diagnostics = ty.Annotated[
    jax.Array,
    el.Component("height_control", el.ComponentType(el.PrimitiveType.F64, (3,))),
]


@dataclass
class Altitude(el.Archetype):
    height_integral: Integral = field(default_factory=lambda: jnp.float64(0))
    height_control: Diagnostics = field(default_factory=lambda: jnp.zeros(3))


def altitude_measurement_noise(seed, clock):
    # Separate streams from the upstream gyro and from the fixed sensor bias.
    key = jax.random.key(seed.astype(jnp.uint32))
    tick = jnp.rint(clock * 300).astype(jnp.uint32)
    white = jax.random.normal(
        jax.random.fold_in(jax.random.fold_in(key, 0xA17E), tick),
        (2,),
        dtype=jnp.float64,
    )
    bias = jax.random.normal(jax.random.fold_in(key, 0xB1A5), (2,), dtype=jnp.float64)
    return white * jnp.array([0.03, 0.05]) + bias * jnp.array([0.02, 0.03])


def controller(measurement_noise=False, startup_gain=0.0, rpm_noise="exact"):
    cfg = ex.configure()
    pwm, thrust, _, rpm = cfg.thrust_curve()
    k = float(np.linalg.lstsq(rpm[:, None] ** 2, thrust, rcond=None)[0][0])
    mass = cfg.mass
    exponent = cfg.control.motor_thrust_exponent

    @el.map
    def regulate(
        state: control.RatePIDState,
        pos: el.WorldPos,
        vel: el.WorldVel,
        old: Integral,
        clock: ex.Clock,
        seed: ex.TrialSeed,
        motor_rpm: motors.MotorRpm,
    ) -> tuple[motors.MotorInput, Integral, Diagnostics]:
        height, vertical_speed = pos.linear()[2], vel.linear()[2]
        if measurement_noise:
            perturbation = altitude_measurement_noise(seed, clock)
            height += perturbation[0]
            vertical_speed += perturbation[1]
        acceleration, integral = feedback(height, vertical_speed, old, 1 / 300, jnp)
        vertical = (pos.angular() @ jnp.array([0.0, 0.0, 1.0]))[2]
        force = mass * (9.81 + acceleration) / jnp.maximum(vertical, 0.3)
        if startup_gain:
            # Compensate rotor spin-up lag, fading out from 0.5 to 1 second.
            weight = jnp.clip((1.0 - clock) / 0.5, 0.0, 1.0)
            desired_rpm = jnp.sqrt(force / (4 * k))
            observed_rpm = measured_rpm(motor_rpm, seed, clock, rpm_noise)
            actual_rpm = jnp.sqrt(jnp.mean(observed_rpm**2))
            requested_rpm = jnp.maximum(
                0.0, desired_rpm + startup_gain * weight * (desired_rpm - actual_rpm)
            )
            force = 4 * k * requested_rpm**2
        throttle = throttle_for_force(
            force,
            k,
            pwm,
            rpm,
            params.MOT_PWM_THST_MIN,
            params.MOT_PWM_THST_MAX,
            exponent,
            jnp,
        )
        mv = jnp.sum(state * config.Config.GLOBAL.control.rate_pid_gains, axis=0)
        return (
            jnp.concatenate([mv, jnp.reshape(throttle, (1,))]),
            integral,
            jnp.array([throttle, force, integral]),
        )

    return regulate, k


def run(plan, mixer):
    regulator, k = controller()
    sim = build(plan, mixer, rate_controller=regulator, extra_archetypes=[Altitude()])
    state = ex.initial_state(
        sim,
        jnp.array([1.0, 1.0, 0.4]),
        jnp.uint64(0),
        jnp.zeros(3),
        jnp.zeros(3),
        jnp.zeros(3),
        jnp.float64(10),
    )

    def step(s, _):
        s = sim.step_fn(s)
        return s, jnp.concatenate(
            [
                sim.get(s, "maneuver_sample", "drone"),
                sim.get(s, "world_vel", "drone")[-1:],
                sim.get(s, "height_control", "drone"),
            ]
        )

    _, trace = jax.jit(
        lambda s: jax.lax.scan(step, s, None, length=round(plan.end * 300))
    )(state)
    trace = np.asarray(trace)
    assert np.isfinite(trace).all() and not trace[:, 15].any()
    return trace, k


def altitude_score(trace):
    height = trace[:, 7]
    vz = trace[:, 16]
    low = float(trace[-1, 12])
    high = float(max(10.0, height.max()))
    final_error = float(abs(height[-1] - 10))
    tail_error = float(abs(height[-300:] - 10).max())
    tail_speed = float(abs(vz[-300:]).max())
    passed = low >= 9.5 and high <= 10.5 and tail_error <= 0.1 and tail_speed <= 0.1
    return dict(
        altitude_passed=bool(passed),
        min_height=low,
        max_height=high,
        peak_height_error=max(10 - low, high - 10),
        height_rms_error=float(np.sqrt(np.mean((height - 10) ** 2))),
        final_height=float(height[-1]),
        final_height_error=final_error,
        final_vertical_speed=float(vz[-1]),
        final_second_max_height_error=tail_error,
        final_second_max_vertical_speed=tail_speed,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/altitude-hold"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    traces = {}
    plans = {}
    bound = torque_bound()
    for sign in [1, -1]:
        plan = make_plan(
            sign * 90, max_acceleration=0.25 * bound["nominal_acceleration"]
        )
        plans[str(sign)] = plan.metadata()
        for mixer in ["before", "after"]:
            name = f"{sign}_{mixer}_planned"
            print(name, flush=True)
            trace, k = run(plan, mixer)
            traces[name] = trace
            yaw = score(plan, trace[:, :16])
            alt = altitude_score(trace)
            rows.append(
                dict(
                    case=name,
                    sign=sign,
                    mixer=mixer,
                    strategy="planned",
                    yaw_passed=yaw["passed"],
                    **{key: value for key, value in yaw.items() if key != "passed"},
                    **{key: value for key, value in alt.items() if key not in yaw},
                    altitude=alt,
                    passed=bool(yaw["passed"] and alt["altitude_passed"]),
                )
            )
            jax.clear_caches()
            gc.collect()
    np.savez_compressed(out / "traces.npz", **traces)
    (out / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    metadata = dict(
        plans=plans,
        code_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        source_sha256=source_hashes(),
        trace_sha256=hashlib.sha256((out / "traces.npz").read_bytes()).hexdigest(),
        dependencies={
            p: importlib.metadata.version(p) for p in ["elodin", "jax", "numpy"]
        },
        thrust_coefficient=k,
        controller=dict(
            target_height=10,
            kp=2,
            kd=2.8,
            ki=0.4,
            integral_limit=2,
            acceleration_limit=4,
        ),
        initial_state="Nominal strength, level, zero velocity/rates, 10 m, stopped motors, no sensor noise",
        trace_extra_columns=[
            "vertical_speed",
            "collective_command",
            "desired_total_thrust",
            "height_integral",
        ],
        trace_base_columns="Same first 16 columns as maneuver milestone; physics-substep min height and tilt; other traces at 300 Hz",
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    from altitude_report import report

    report(out)
    assert all(r["passed"] for r in rows), (
        "Saved altitude/yaw acceptance failure; inspect results"
    )


if __name__ == "__main__":
    main()
