"""Develop/check and then evaluate one frozen adaptive altitude controller."""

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
from run import source_hashes
from yaw_tuning_analysis import write_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strength", type=float, choices=[0.8, 1.0, 1.2], required=True
    )
    parser.add_argument("--stage", choices=["development", "evaluation"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    n, seed = (8, 20261209) if args.stage == "development" else (64, 20261210)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    data = inputs(seed, n)
    np.savez(out / "inputs.npz", **data)
    flight_args = [
        data[k] for k in ["noise_seed", "euler", "body_rate", "velocity", "height"]
    ]
    rows, traces = [], {}
    for strategy in ["baseline", "adaptive"]:
        for noise in ["exact", "moderate", "stress"]:
            for start in ["stopped", "hover"]:
                for sign in [1, -1]:
                    plan = make_plan(
                        sign * 90, max_acceleration=0.25 * 0.41332141725746246
                    )
                    for mixer in ["before", "after"]:
                        print(
                            args.stage,
                            args.strength,
                            strategy,
                            noise,
                            start,
                            sign,
                            mixer,
                            flush=True,
                        )
                        batch = np.asarray(
                            runner(
                                plan,
                                mixer,
                                4.0,
                                1.2,
                                start,
                                strength=args.strength,
                                rpm_noise=noise,
                                adaptive=strategy == "adaptive",
                            )(*flight_args)
                        )
                        assert np.isfinite(batch).all() and not batch[:, :, 15].any()
                        lowest = int(np.argmin(batch[:, -1, 12]))
                        for trial, trace in enumerate(batch):
                            case = f"{args.stage}_{args.strength:g}_{strategy}_{noise}_{start}_{sign}_{mixer}_{trial}"
                            extra = {}
                            if strategy == "adaptive":
                                extra = dict(
                                    final_estimate=float(trace[-1, 24]),
                                    min_estimate=float(trace[:, 24].min()),
                                    max_estimate=float(trace[:, 24].max()),
                                )
                            rows.append(
                                dict(
                                    case=case,
                                    stage=args.stage,
                                    strength=args.strength,
                                    strategy=strategy,
                                    rpm_noise=noise,
                                    motor_start=start,
                                    sign=sign,
                                    mixer=mixer,
                                    trial=trial,
                                    noise_seed=int(data["noise_seed"][trial]),
                                    **metrics(plan, trace),
                                    **extra,
                                )
                            )
                            if args.stage == "evaluation" and trial == lowest:
                                ix = np.unique(
                                    np.r_[np.arange(0, len(trace), 10), len(trace) - 1]
                                )
                                traces[case] = trace[ix].copy()
                        (out / "flights.json").write_text(
                            json.dumps(rows, indent=2) + "\n"
                        )
                        del batch
                        jax.clear_caches()
                        gc.collect()
    np.savez_compressed(out / "traces.npz", **traces)
    # Optional observer fields appear on both CSV strategies for a stable schema.
    write_csv(
        out / "flights.csv",
        [
            dict(final_estimate="", min_estimate="", max_estimate="", **r)
            if "final_estimate" not in r
            else r
            for r in rows
        ],
    )
    meta = dict(
        stage=args.stage,
        strength=args.strength,
        seed=seed,
        seed_indices=n,
        flights=len(rows),
        code_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        source_sha256=source_hashes(),
        dependencies={
            p: importlib.metadata.version(p) for p in ["elodin", "jax", "numpy"]
        },
        hashes={
            p: hashlib.sha256((out / p).read_bytes()).hexdigest()
            for p in ["inputs.npz", "flights.json", "flights.csv", "traces.npz"]
        },
        settings=dict(
            startup_gain=4.0,
            yaw_lead=1.2,
            observer_window_ticks=75,
            observer_blend=0.5,
            observer_bounds=[0.6, 1.4],
        ),
        trace_selection="Evaluation only, lowest height per strategy/noise/start/sign/mixer; 30 Hz plus final sample. First 24 columns as recovery; adaptive adds five observer state columns.",
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    from strength_compensation_report import audit_part, comparisons

    audited, _ = audit_part(out)
    stats = comparisons(audited, "controller")
    print("PART AUDIT PASSED", json.dumps(stats), flush=True)
    if args.stage == "development":
        assert stats["harmed"] == 0, "New development failures: do not start evaluation"
        assert args.strength == 1.0 or stats["saved"] > 0, (
            "No development improvement at mismatched strength"
        )


if __name__ == "__main__":
    main()
