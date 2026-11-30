"""Evaluate frozen altitude/yaw control with paired disturbances and sensor noise."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import experiment as ex
import jax
import jax.numpy as jnp
import numpy as np
from altitude import Altitude, controller, altitude_score
from maneuver import build
from maneuver_plan import make_plan, score
from yaw_shaping import torque_bound
from yaw_tuning_analysis import write_csv
from run import source_hashes

SEED = 20261205
CONDITIONS = {
    "nominal_quiet": (False, False),
    "nominal_noisy": (False, True),
    "disturbed_quiet": (True, False),
    "disturbed_noisy": (True, True),
}


def inputs(seed=SEED, n=32):
    rng = np.random.default_rng(seed)
    euler = np.column_stack(
        [
            np.clip(
                rng.normal(0, np.radians(3), (n, 2)), -np.radians(8), np.radians(8)
            ),
            np.zeros(n),
        ]
    )
    rates = np.clip(rng.normal(0, 0.1, (n, 3)), -0.3, 0.3)
    velocity = np.clip(rng.normal(0, 0.15, (n, 3)), -0.4, 0.4)
    height = rng.uniform(9.9, 10.1, n)
    seeds = rng.integers(0, 2**32, n, dtype=np.uint64)
    return dict(
        euler=euler, body_rate=rates, velocity=velocity, height=height, noise_seed=seeds
    )


def runner(plan, mixer, noisy, ticks=None):
    regulator, _ = controller(measurement_noise=noisy)
    sim = build(
        plan,
        mixer,
        rate_controller=regulator,
        extra_archetypes=[Altitude()],
        sensor_noise=noisy,
    )

    def one(seed, euler, rates, velocity, height):
        state = ex.initial_state(
            sim, jnp.array([1.0, 1.0, 0.4]), seed, euler, rates, velocity, height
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

        return jax.lax.scan(
            step, state, None, length=round(plan.end * 300) if ticks is None else ticks
        )[1]

    return jax.jit(jax.vmap(one))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/altitude-robustness"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    data = inputs()
    np.savez(out / "inputs.npz", **data)
    rows = []
    traces = {}
    plans = {}
    selection = {}
    for sign in [1, -1]:
        plan = make_plan(
            sign * 90, max_acceleration=0.25 * torque_bound()["nominal_acceleration"]
        )
        plans[str(sign)] = plan.metadata()
        for condition, (disturbed, noisy) in CONDITIONS.items():
            n = 1 if condition == "nominal_quiet" else 32
            args = [
                data["noise_seed"][:n],
                data["euler"][:n] if disturbed else np.zeros((n, 3)),
                data["body_rate"][:n] if disturbed else np.zeros((n, 3)),
                data["velocity"][:n] if disturbed else np.zeros((n, 3)),
                data["height"][:n] if disturbed else np.full(n, 10.0),
            ]
            for mixer in ["before", "after"]:
                print(f"{sign=} {condition} {mixer}: {n} flights", flush=True)
                batch = np.asarray(runner(plan, mixer, noisy)(*args))
                assert np.isfinite(batch).all() and not batch[:, :, 15].any()
                lowest = int(np.argmin(batch[:, -1, 12]))
                for trial, a in enumerate(batch):
                    yaw = score(plan, a[:, :16])
                    alt = altitude_score(a)
                    # Initial height is within [9.9,10.1], but include it in maximum explicitly.
                    alt["max_height"] = max(alt["max_height"], float(args[-1][trial]))
                    alt["peak_height_error"] = max(
                        10 - alt["min_height"], alt["max_height"] - 10
                    )
                    ground = bool(a[-1, 14])
                    yaw_ok = yaw["passed"] and not ground
                    altitude_ok = alt["altitude_passed"] and not ground
                    name = f"{sign}_{condition}_{mixer}_{trial}"
                    rows.append(
                        dict(
                            case=name,
                            sign=sign,
                            condition=condition,
                            mixer=mixer,
                            trial=trial,
                            noise_seed=int(args[0][trial]),
                            passed=bool(yaw_ok and altitude_ok),
                            yaw_passed=bool(yaw_ok),
                            altitude_passed=bool(altitude_ok),
                            ground=ground,
                            tilt_failed=bool(a[-1, 13] > np.radians(15)),
                            height_band_failed=bool(
                                alt["min_height"] < 9.5 or alt["max_height"] > 10.5
                            ),
                            height_tail_failed=bool(
                                alt["final_second_max_height_error"] > 0.1
                                or alt["final_second_max_vertical_speed"] > 0.1
                            ),
                            outbound_failed=not yaw["outbound"]["passed"],
                            return_failed=not yaw["returned"]["passed"],
                            yaw_rate_failed=bool(yaw["peak_yaw_rate"] > 0.8),
                            outbound_error_deg=yaw["outbound"]["final_error_deg"],
                            return_error_deg=yaw["returned"]["final_error_deg"],
                            peak_tilt_deg=yaw["peak_tilt_deg"],
                            peak_yaw_rate=yaw["peak_yaw_rate"],
                            **{k: v for k, v in alt.items() if k != "altitude_passed"},
                        )
                    )
                    if trial in {0, lowest}:
                        traces[name] = a
                        selection[name] = [
                            reason
                            for reason, keep in [
                                ("seed_zero", trial == 0),
                                ("lowest_height", trial == lowest),
                            ]
                            if keep
                        ]
                write_csv(out / "flights.csv", rows)
                del batch
                jax.clear_caches()
                gc.collect()
    np.savez_compressed(out / "selected_traces.npz", **traces)
    metadata = dict(
        seed=SEED,
        plans=plans,
        conditions=CONDITIONS,
        flights=len(rows),
        code_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        source_sha256=source_hashes(),
        inputs_sha256=hashlib.sha256((out / "inputs.npz").read_bytes()).hexdigest(),
        traces_sha256=hashlib.sha256(
            (out / "selected_traces.npz").read_bytes()
        ).hexdigest(),
        trace_selection=selection,
        dependencies={
            p: importlib.metadata.version(p) for p in ["elodin", "jax", "numpy"]
        },
        sensor_scope="Seeded upstream gyro; height/vertical-speed white noise and fixed biases. True attitude; no estimator.",
        controller_source="Unchanged gains and limits from altitude-hold milestone; measurement perturbations only",
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    from altitude_robustness_report import report

    report(out)


if __name__ == "__main__":
    main()
