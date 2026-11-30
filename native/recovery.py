"""Develop startup/lead settings, freeze them, then evaluate fresh noisy starts."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import subprocess
from pathlib import Path

import experiment as ex
import jax
import jax.numpy as jnp
import numpy as np
import params
from altitude import Altitude, altitude_score, controller
from altitude_control import throttle_for_force
from altitude_robustness import inputs
from maneuver import build
from maneuver_plan import make_plan, score
from run import source_hashes
from yaw_shaping import torque_bound
from yaw_tuning_analysis import write_csv

DEVELOPMENT_SEED = 20261206
EVALUATION_SEED = 20261207


def motor_constants():
    cfg = ex.configure()
    pwm, thrust, torque, rpm = cfg.thrust_curve()
    k = float(np.linalg.lstsq(rpm[:, None] ** 2, thrust, rcond=None)[0][0])
    kq = float(np.linalg.lstsq(rpm[:, None] ** 2, torque, rcond=None)[0][0])
    return cfg, pwm, rpm, k, kq


def initialize_hover(
    sim, state, euler, constants, strength=1.0, corrected_torque=False
):
    cfg, pwm, rpm, k, kq = constants
    k, kq = k * strength, kq * strength
    vertical = jnp.cos(euler[0]) * jnp.cos(euler[1])
    force = cfg.mass * 9.81 / jnp.maximum(vertical, 0.3)
    rotor = jnp.sqrt(force / (4 * k))
    collective = throttle_for_force(
        force, k, pwm, rpm, params.MOT_PWM_THST_MIN, params.MOT_PWM_THST_MAX, 0.65, jnp
    )
    actuator = (-0.35 + jnp.sqrt(0.35**2 + 4 * 0.65 * collective)) / (2 * 0.65)
    motor_pwm = params.MOT_PWM_THST_MIN + actuator * (
        params.MOT_PWM_THST_MAX - params.MOT_PWM_THST_MIN
    )
    for name, value in [
        ("motor_rpm", jnp.full(4, rotor)),
        ("motor_pwm", jnp.full(4, motor_pwm)),
        ("thrust", jnp.full(4, rotor**2 * k)),
        (
            "torque",
            rotor**2
            * kq
            * (
                jnp.sign(jnp.asarray(cfg.frame.motor_matrix)[2])
                if corrected_torque
                else jnp.asarray(cfg.frame.motor_matrix)[2]
            ),
        ),
    ]:
        state = sim.set(state, name, "drone", value)
    return state


def runner(
    plan,
    mixer,
    startup_gain,
    yaw_lead,
    motor_start,
    ticks=None,
    strength=1.0,
    rpm_noise="exact",
    adaptive=False,
    diagnostics=False,
    corrected_torque=False,
    startup_braking=0.0,
    rpm_transport=None,
    rpm_age_policy="baseline",
):
    constants = motor_constants()
    regulator, _ = controller(
        measurement_noise=True, startup_gain=startup_gain, rpm_noise=rpm_noise
    )
    extra = [Altitude()]
    if adaptive:
        from adaptive_altitude import (
            StrengthObserver,
        )
        from adaptive_altitude import (
            controller as adaptive_controller,
        )

        assert startup_gain == 4.0
        regulator = adaptive_controller(
            rpm_noise,
            startup_braking=startup_braking,
            rpm_transport=rpm_transport,
            rpm_age_policy=rpm_age_policy,
        )
        extra.append(StrengthObserver())
    sim = build(
        plan,
        mixer,
        rate_controller=regulator,
        extra_archetypes=extra,
        sensor_noise=True,
        yaw_lead=yaw_lead,
        corrected_torque=corrected_torque,
    )

    def one(seed, euler, rates, velocity, height):
        state = ex.initial_state(
            sim, jnp.array([1.0, strength, 0.4]), seed, euler, rates, velocity, height
        )
        if motor_start == "hover":
            state = initialize_hover(
                sim, state, euler, constants, strength, corrected_torque
            )

        def step(s, _):
            s = sim.step_fn(s)
            return s, jnp.concatenate(
                [
                    sim.get(s, "maneuver_sample", "drone"),
                    sim.get(s, "world_vel", "drone")[-1:],
                    sim.get(s, "height_control", "drone"),
                    sim.get(s, "motor_rpm", "drone"),
                    *(
                        [sim.get(s, "motor_strength_observer", "drone")]
                        if adaptive
                        else []
                    ),
                    *(
                        [sim.get(s, "rpm_transport", "drone")[31:].reshape(-1)]
                        if rpm_transport is not None
                        else []
                    ),
                    *(
                        [sim.get(s, "rpm_prediction", "drone")[91]]
                        if rpm_age_policy != "baseline"
                        else []
                    ),
                    *(
                        [
                            sim.get(s, "motor_input", "drone"),
                            sim.get(s, "rate_pid_state", "drone").reshape(-1),
                            sim.get(s, "thrust", "drone"),
                        ]
                        if diagnostics
                        else []
                    ),
                ]
            )

        return jax.lax.scan(
            step, state, None, length=round(plan.end * 300) if ticks is None else ticks
        )[1]

    return jax.jit(jax.vmap(one))


def metrics(plan, trace):
    yaw = score(plan, trace[:, :16])
    alt = altitude_score(trace[:, :20])
    sign = np.sign(plan.angle_deg)
    heading = sign * np.degrees(np.unwrap(trace[:, 3]))
    t = trace[:, 0]
    outbound = heading[(t >= plan.start) & (t <= plan.return_start)]
    returning = heading[t >= plan.return_start]
    overshoot = max(
        0.0, float(outbound.max() - abs(plan.angle_deg)), float(-returning.min())
    )
    ground = bool(trace[-1, 14])
    return dict(
        passed=bool(yaw["passed"] and alt["altitude_passed"] and not ground),
        yaw_passed=bool(yaw["passed"] and not ground),
        altitude_passed=bool(alt["altitude_passed"] and not ground),
        ground=ground,
        min_height=alt["min_height"],
        max_height=alt["max_height"],
        peak_height_error=alt["peak_height_error"],
        final_height_error=alt["final_height_error"],
        final_second_height_error=alt["final_second_max_height_error"],
        final_second_vertical_speed=alt["final_second_max_vertical_speed"],
        outbound_error_deg=yaw["outbound"]["final_error_deg"],
        return_error_deg=yaw["returned"]["final_error_deg"],
        overshoot_deg=overshoot,
        heading_rms_deg=yaw["planned_heading_rms_deg"],
        peak_yaw_rate=yaw["peak_yaw_rate"],
        peak_tilt_deg=yaw["peak_tilt_deg"],
    )


def run_setting(data, startup_gain, yaw_lead, strategy, stage, keep=None):
    rows = []
    args = [data[k] for k in ["noise_seed", "euler", "body_rate", "velocity", "height"]]
    for sign in [1, -1]:
        plan = make_plan(
            sign * 90, max_acceleration=0.25 * torque_bound()["nominal_acceleration"]
        )
        for motor_start in ["stopped", "hover"]:
            for mixer in ["before", "after"]:
                print(
                    stage, strategy, sign, motor_start, mixer, len(args[0]), flush=True
                )
                batch = np.asarray(
                    runner(plan, mixer, startup_gain, yaw_lead, motor_start)(*args)
                )
                assert np.isfinite(batch).all() and not batch[:, :, 15].any()
                lowest = int(np.argmin(batch[:, -1, 12]))
                for trial, a in enumerate(batch):
                    name = f"{stage}_{strategy}_{sign}_{motor_start}_{mixer}_{trial}"
                    rows.append(
                        dict(
                            case=name,
                            strategy=strategy,
                            sign=sign,
                            motor_start=motor_start,
                            mixer=mixer,
                            trial=trial,
                            noise_seed=int(args[0][trial]),
                            startup_gain=startup_gain,
                            yaw_lead=yaw_lead,
                            **metrics(plan, a),
                        )
                    )
                    if keep is not None and trial in {0, lowest}:
                        keep[name] = a.copy()
                del batch
                jax.clear_caches()
                gc.collect()
    return rows


def select(rows, baseline, kind):
    def key(r):
        return (r["sign"], r["motor_start"], r["mixer"], r["trial"])

    reference = {key(r): r for r in baseline}
    candidates = []
    for strategy in sorted({r["strategy"] for r in rows}):
        data = [r for r in rows if r["strategy"] == strategy]
        assert len(data) == len(reference)
        eligible = not any(
            reference[key(r)]["passed"] and not r["passed"] for r in data
        )
        item = dict(
            strategy=strategy,
            startup_gain=data[0]["startup_gain"],
            yaw_lead=data[0]["yaw_lead"],
            eligible=eligible,
            failures=sum(not r["passed"] for r in data),
            worst_height_error=max(r["peak_height_error"] for r in data),
            worst_overshoot=max(r["overshoot_deg"] for r in data),
            mean_heading_rms=float(np.mean([r["heading_rms_deg"] for r in data])),
        )
        candidates.append(item)
    rank = (
        (lambda r: (r["failures"], r["worst_height_error"], r["startup_gain"]))
        if kind == "startup"
        else (lambda r: (r["worst_overshoot"], r["mean_heading_rms"], r["yaw_lead"]))
    )
    return min((r for r in candidates if r["eligible"]), key=rank), candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/recovery"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    dev = inputs(DEVELOPMENT_SEED, 8)
    evaluation = inputs(EVALUATION_SEED, 64)
    np.savez(out / "development_inputs.npz", **dev)
    np.savez(out / "evaluation_inputs.npz", **evaluation)
    development = []
    for gain in [0.0, 1.0, 2.0, 4.0]:
        development += run_setting(dev, gain, 0.0, f"startup_{gain:g}", "development")
        write_csv(out / "development.csv", development)
    baseline = [r for r in development if r["strategy"] == "startup_0"]
    startup, startup_scores = select(development, baseline, "startup")
    recovery = [r for r in development if r["strategy"] == startup["strategy"]]
    yaw_rows = [dict(r, strategy="lead_0") for r in recovery]
    for lead in [0.4, 0.8, 1.2]:
        extra = run_setting(
            dev, startup["startup_gain"], lead, f"lead_{lead:g}", "development"
        )
        development += extra
        yaw_rows += extra
        write_csv(out / "development.csv", development)
    combined, lead_scores = select(yaw_rows, recovery, "lead")
    selected = dict(
        startup=startup,
        combined=combined,
        startup_scores=startup_scores,
        lead_scores=lead_scores,
    )
    selected_path = out / "selected.json"
    selected_path.write_text(json.dumps(selected, indent=2) + "\n")
    selected_hash = hashlib.sha256(selected_path.read_bytes()).hexdigest()
    print("FROZEN SELECTION", json.dumps(selected), flush=True)
    rows = []
    kept = {}
    for strategy, gain, lead in [
        ("baseline", 0.0, 0.0),
        ("recovery", startup["startup_gain"], 0.0),
        ("combined", combined["startup_gain"], combined["yaw_lead"]),
    ]:
        rows += run_setting(
            evaluation,
            gain,
            lead,
            strategy,
            "evaluation",
            kept if strategy == "combined" else None,
        )
        write_csv(out / "evaluation.csv", rows)
    assert hashlib.sha256(selected_path.read_bytes()).hexdigest() == selected_hash
    np.savez_compressed(out / "selected_traces.npz", **kept)
    metadata = dict(
        development_seed=DEVELOPMENT_SEED,
        evaluation_seed=EVALUATION_SEED,
        development_flights=len(development),
        evaluation_flights=len(rows),
        selected_sha256=selected_hash,
        input_hashes={
            s: hashlib.sha256((out / f"{s}_inputs.npz").read_bytes()).hexdigest()
            for s in ["development", "evaluation"]
        },
        trace_sha256=hashlib.sha256(
            (out / "selected_traces.npz").read_bytes()
        ).hexdigest(),
        code_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        source_sha256=source_hashes(),
        dependencies={
            p: importlib.metadata.version(p) for p in ["elodin", "jax", "numpy"]
        },
        trace_selection="Combined strategy only: seed zero and minimum-height case per sign/start/mixer; latter selected after execution for diagnosis.",
        trace_columns="First 20 columns as altitude robustness; columns 20:24 are actual rotor RPM.",
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    from recovery_report import report

    report(out)


if __name__ == "__main__":
    main()
