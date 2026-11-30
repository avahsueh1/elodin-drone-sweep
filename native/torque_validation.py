"""Fresh paired validation of torque physics with frozen adaptive controls."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import jax
import numpy as np
from altitude_robustness import inputs
from maneuver_plan import make_plan
from recovery import runner, metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--strength", type=float, required=True)
    args = p.parse_args()
    out = Path(f"results/torque-validation/strength-{args.strength:g}")
    out.mkdir(parents=True, exist_ok=True)
    data = inputs(20261211, 64)
    for old in Path("results").glob("**/inputs.npz"):
        if "torque-validation" not in str(old):
            previous = np.load(old)
            if "noise_seed" in previous:
                assert not set(data["noise_seed"]).intersection(previous["noise_seed"])
    np.savez(out / "inputs.npz", **data)
    rows = []
    traces = {}
    for corrected in [False, True]:
        for noise in ["exact", "moderate", "stress"]:
            for start in ["stopped", "hover"]:
                for sign in [-1, 1]:
                    plan = make_plan(
                        sign * 90, max_acceleration=0.25 * 0.41332141725746246
                    )
                    for mixer in ["before", "after"]:
                        print(
                            args.strength,
                            corrected,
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
                                adaptive=True,
                                corrected_torque=corrected,
                            )(
                                *[
                                    data[k]
                                    for k in [
                                        "noise_seed",
                                        "euler",
                                        "body_rate",
                                        "velocity",
                                        "height",
                                    ]
                                ]
                            )
                        )
                        assert np.isfinite(batch).all() and not batch[:, :, 15].any()
                        low = int(np.argmin(batch[:, -1, 12]))
                        high = int(np.argmax(batch[:, :, 7].max(axis=1)))
                        for trial, t in enumerate(batch):
                            case = f"{corrected}_{noise}_{start}_{sign}_{mixer}_{trial}"
                            rows.append(
                                dict(
                                    case=case,
                                    strength=args.strength,
                                    corrected_torque=corrected,
                                    rpm_noise=noise,
                                    motor_start=start,
                                    sign=sign,
                                    mixer=mixer,
                                    trial=trial,
                                    noise_seed=int(data["noise_seed"][trial]),
                                    **metrics(plan, t),
                                )
                            )
                            if trial in {low, high}:
                                ix = np.unique(
                                    np.r_[
                                        np.arange(0, len(t), 10),
                                        len(t) - 1,
                                        np.argmax(t[:, 7]),
                                        np.argmin(t[:, 7]),
                                    ]
                                )
                                traces[case] = t[ix]
                        (out / "flights.json").write_text(
                            json.dumps(rows, indent=2) + "\n", newline="\n"
                        )
                        del batch
                        jax.clear_caches()
                        gc.collect()
    assert len(rows) == 3072 and len({r["case"] for r in rows}) == 3072
    lookup = {r["case"]: r for r in rows}
    paired = [
        (lookup[r["case"].replace("True_", "False_", 1)], r)
        for r in rows
        if r["corrected_torque"]
    ]
    summary = dict(
        flights=len(rows),
        pairs=len(paired),
        saved=sum(not b["passed"] and a["passed"] for b, a in paired),
        harmed=sum(b["passed"] and not a["passed"] for b, a in paired),
        passed_before=sum(b["passed"] for b, a in paired),
        passed_corrected=sum(a["passed"] for b, a in paired),
        lowest_corrected=min(a["min_height"] for b, a in paired),
        highest_corrected=max(a["max_height"] for b, a in paired),
    )
    np.savez_compressed(out / "traces.npz", **traces)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", newline="\n"
    )
    (out / "metadata.json").write_text(
        json.dumps(
            dict(
                seed=20261211,
                seed_indices=64,
                code_commit=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                hashes={
                    n: hashlib.sha256((out / n).read_bytes()).hexdigest()
                    for n in [
                        "flights.json",
                        "inputs.npz",
                        "traces.npz",
                        "summary.json",
                    ]
                },
                selection="Lowest and highest altitude cases per cell, 30Hz plus extrema and final sample; selected after execution.",
            ),
            indent=2,
        )
        + "\n",
        newline="\n",
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
