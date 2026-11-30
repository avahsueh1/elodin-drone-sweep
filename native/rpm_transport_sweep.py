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
from rpm_transport import PROFILES


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=list(PROFILES), required=True)
    p.add_argument("--strength", type=float, choices=[0.8, 1.0, 1.2], required=True)
    a = p.parse_args()
    n, seed = 64, 20261214
    gains = [8.0]
    out = Path(f"results/rpm-transport/{a.profile}/strength-{a.strength:g}")
    out.mkdir(parents=True, exist_ok=True)
    data = inputs(seed, n)
    for old in Path("results").glob("**/*inputs.npz"):
        if "rpm-transport" not in str(old):
            previous = np.load(old)
            if "noise_seed" in previous:
                assert not set(data["noise_seed"]).intersection(
                    previous["noise_seed"].ravel()
                )
    np.savez(out / "inputs.npz", **data)
    rows = []
    traces = {}
    for gain in gains:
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
                            gain,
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
                                startup_braking=gain,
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
                            case = f"{gain:g}_{noise}_{start}_{sign}_{mixer}_{trial}"
                            rows.append(
                                dict(
                                    case=case,
                                    strength=a.strength,
                                    profile=a.profile,
                                    max_rpm_age=float(t[:, 33].max()),
                                    lost_packets=int(t[-1, 34]),
                                    total_packets=int(t[-1, 36]),
                                    gain=gain,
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
    assert len(rows) == len(gains) * 8 * n
    np.savez_compressed(out / "traces.npz", **traces)
    (out / "metadata.json").write_text(
        json.dumps(
            dict(
                profile=a.profile,
                strength=a.strength,
                seed=seed,
                n=n,
                gains=gains,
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
    for gain in gains:
        g = [r for r in rows if r["gain"] == gain]
        print(
            gain,
            sum(r["passed"] for r in g),
            len(g),
            min(r["min_height"] for r in g),
            max(r["max_height"] for r in g),
            flush=True,
        )


if __name__ == "__main__":
    main()
