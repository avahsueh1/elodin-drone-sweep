"""Frozen recovery controller under RPM observation noise and plant mismatch."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess

import jax
import numpy as np
from altitude_robustness import inputs
from maneuver_plan import make_plan
from recovery import runner, metrics
from rpm_feedback import LEVELS
from run import source_hashes
from yaw_tuning_analysis import write_csv

SEED = 20261208
STRENGTHS = [0.8, 1.0, 1.2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strength", type=float, choices=STRENGTHS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    data = inputs(SEED, 64)
    np.savez(out / "inputs.npz", **data)
    flight_args = [
        data[k] for k in ["noise_seed", "euler", "body_rate", "velocity", "height"]
    ]
    rows, traces = [], {}
    for noise in LEVELS:
        for start in ["stopped", "hover"]:
            for sign in [1, -1]:
                plan = make_plan(sign * 90, max_acceleration=0.25 * 0.41332141725746246)
                for mixer in ["before", "after"]:
                    print(args.strength, noise, start, sign, mixer, flush=True)
                    batch = np.asarray(
                        runner(
                            plan,
                            mixer,
                            4.0,
                            1.2,
                            start,
                            strength=args.strength,
                            rpm_noise=noise,
                        )(*flight_args)
                    )
                    assert np.isfinite(batch).all() and not batch[:, :, 15].any()
                    lowest = int(np.argmin(batch[:, -1, 12]))
                    for trial, trace in enumerate(batch):
                        case = (
                            f"s{args.strength:g}_{noise}_{start}_{sign}_{mixer}_{trial}"
                        )
                        rows.append(
                            dict(
                                case=case,
                                strength=args.strength,
                                rpm_noise=noise,
                                motor_start=start,
                                sign=sign,
                                mixer=mixer,
                                trial=trial,
                                noise_seed=int(data["noise_seed"][trial]),
                                **metrics(plan, trace),
                            )
                        )
                        if trial == lowest:
                            ix = np.unique(
                                np.r_[np.arange(0, len(trace), 10), len(trace) - 1]
                            )
                            traces[case] = trace[ix].copy()
                    write_csv(out / "flights.csv", rows)
                    del batch
                    jax.clear_caches()
                    gc.collect()
    np.savez_compressed(out / "traces.npz", **traces)
    metadata = dict(
        code_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        source_sha256=source_hashes(),
        seed=SEED,
        seed_indices=64,
        flights=len(rows),
        strength=args.strength,
        startup_gain=4.0,
        yaw_lead=1.2,
        rpm_levels=LEVELS,
        dependencies={
            p: importlib.metadata.version(p) for p in ["elodin", "jax", "numpy"]
        },
        hashes={
            p: hashlib.sha256((out / p).read_bytes()).hexdigest()
            for p in ["inputs.npz", "flights.csv", "traces.npz"]
        },
        trace_selection="Lowest height per noise/start/sign/mixer, selected after execution; 30 Hz plus final sample, 24 columns as recovery. Metrics computed before downsampling.",
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    from rpm_strength_report import audit_part

    audit_part(out)
    print("PART AUDIT PASSED", flush=True)


if __name__ == "__main__":
    main()
