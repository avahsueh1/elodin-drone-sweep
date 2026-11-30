"""Evaluate frozen startup recovery with delayed and missing noisy RPM packets."""

import argparse
import gc
import hashlib
import json
import subprocess
from pathlib import Path

import jax
import numpy as np
from altitude_robustness import inputs
from maneuver_plan import make_plan
from recovery import metrics, runner
from rpm_age import POLICIES
from rpm_transport import PROFILES


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=list(PROFILES), required=True)
    p.add_argument("--strength", type=float, choices=[0.8, 1.0, 1.2], required=True)
    p.add_argument("--stage", choices=["development", "evaluation"], required=True)
    p.add_argument("--selection", type=Path)
    a = p.parse_args()
    n, seed = (12, 20261215) if a.stage == "development" else (64, 20261216)
    policies = (
        list(POLICIES)
        if a.stage == "development"
        else ["baseline", json.loads(a.selection.read_text())["policy"]]
    )
    selection_hash = (
        None
        if a.selection is None
        else hashlib.sha256(a.selection.read_bytes()).hexdigest()
    )
    out = Path(f"results/rpm-age/{a.stage}/{a.profile}/strength-{a.strength:g}")
    out.mkdir(parents=True, exist_ok=True)
    data = inputs(seed, n)
    for old in Path("results").glob("**/*inputs.npz"):
        if "rpm-age" not in str(old):
            previous = np.load(old)
            if "noise_seed" in previous:
                assert not set(data["noise_seed"]).intersection(
                    previous["noise_seed"].ravel()
                )
    np.savez(out / "inputs.npz", **data)
    rows = []
    traces = {}
    for policy in policies:
        for noise in ["stress"]:
            for start in ["stopped", "hover"]:
                for sign in [-1, 1]:
                    plan = make_plan(
                        sign * 90, max_acceleration=0.25 * 0.41332141725746246
                    )
                    for mixer in ["before", "after"]:
                        print(
                            a.profile,
                            a.strength,
                            policy,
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
                                strength=a.strength,
                                rpm_noise=noise,
                                adaptive=True,
                                corrected_torque=True,
                                startup_braking=8.0,
                                rpm_age_policy=policy,
                                rpm_transport=a.profile,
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
                            case = f"{policy}_{noise}_{start}_{sign}_{mixer}_{trial}"
                            rows.append(
                                dict(
                                    case=case,
                                    strength=a.strength,
                                    profile=a.profile,
                                    max_rpm_age=float(t[:, 33].max()),
                                    lost_packets=int(t[-1, 34]),
                                    total_packets=int(t[-1, 36]),
                                    policy=policy,
                                    stage=a.stage,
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
    assert len(rows) == len(policies) * 8 * n
    np.savez_compressed(out / "traces.npz", **traces)
    (out / "metadata.json").write_text(
        json.dumps(
            dict(
                profile=a.profile,
                strength=a.strength,
                seed=seed,
                n=n,
                policies=policies,
                stage=a.stage,
                selection_sha256=selection_hash,
                rpm_noise="stress",
                transport_parameters=PROFILES[a.profile],
                code_commit=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                hashes={
                    name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                    for name in ["flights.json", "inputs.npz", "traces.npz"]
                },
            ),
            indent=2,
        )
        + "\n",
        newline="\n",
    )
    for policy in policies:
        g = [r for r in rows if r["policy"] == policy]
        print(
            policy,
            sum(r["passed"] for r in g),
            len(g),
            min(r["min_height"] for r in g),
            max(r["max_height"] for r in g),
            flush=True,
        )


if __name__ == "__main__":
    main()
