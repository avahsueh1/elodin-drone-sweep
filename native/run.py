"""Run paired native Elodin campaigns: python native/run.py [--quick]."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import time

import experiment as ex
import numpy as np


def source_hashes():
    return {
        str(p).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path("native").rglob("*"))
        if p.suffix in {".py", ".csv", ".json", ".in", ".txt"}
        and "__pycache__" not in str(p)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--substeps", type=int, default=3, choices=[3, 6])
    args = parser.parse_args()
    mode = "smoke" if args.smoke else "quick" if args.quick else "full"
    out = args.out or Path("results") / (
        "native" if mode == "full" else f"native-{mode}"
    )
    out.mkdir(parents=True, exist_ok=True)
    gains = [1.0] if args.smoke else [0.2, 1.0, 3.0] if args.quick else ex.GAIN_VALUES
    strengths = (
        [1.0] if args.smoke else [0.5, 1.0, 1.6] if args.quick else ex.STRENGTH_VALUES
    )
    trials = 2 if args.smoke else 4 if args.quick else 16
    seconds = 0.1 if args.smoke else ex.DURATION
    g, s, t = np.meshgrid(gains, strengths, np.arange(trials), indexing="ij")
    g, s, t = g.ravel(), s.ravel(), t.ravel()
    inputs = ex.trial_inputs(g, s, t, args.seed)
    input_hash = hashlib.sha256(b"".join(a.tobytes() for a in inputs)).hexdigest()
    np.savez(
        out / "paired_inputs.npz",
        parameters=inputs[0],
        noise_seed=inputs[1],
        euler=inputs[2],
        body_rate=inputs[3],
        velocity=inputs[4],
        height=inputs[5],
        trial=t,
    )
    rows = []
    timings = {}
    for profile in ex.PROFILES:
        for variant in ["before", "after"]:
            print(
                f"Running {profile}/{variant}: {len(g)} flights, {seconds}s", flush=True
            )
            started = time.perf_counter()
            sim = ex.build(variant, profile, args.substeps)
            run = ex.make_runner(sim, round(seconds * ex.CONTROL_HZ))
            metrics, envelope, positions, velocities = map(np.asarray, run(*inputs))
            timings[f"{profile}/{variant}"] = round(time.perf_counter() - started, 3)
            if (
                not all(
                    np.isfinite(x).all()
                    for x in [metrics, envelope, positions, velocities]
                )
                or envelope[:, 3].any()
            ):
                raise RuntimeError(
                    "Nonfinite native trial: refusing to publish a failure map"
                )
            for i in range(len(g)):
                count = metrics[i, 3]
                rms, rp, yaw = np.sqrt(metrics[i, :3] / max(count, 1))
                # Smoke mode has no post-transient samples; it is not an experiment result.
                tracking = bool(count > 0 and rms > 0.25)
                ground = bool(envelope[i, 2])
                tilt = bool(envelope[i, 1] > np.deg2rad(75))
                rows.append(
                    dict(
                        profile=profile,
                        mixer=variant,
                        gain_scale=g[i],
                        thrust_scale=s[i],
                        trial=int(t[i]),
                        noise_seed=int(inputs[1][i]),
                        failed=tracking or ground or tilt,
                        ground=ground,
                        tilt=tilt,
                        tracking=tracking,
                        rate_rms=float(rms),
                        rp_rms=float(rp),
                        yaw_rms=float(yaw),
                        samples=int(count),
                        min_z=envelope[i, 0],
                        peak_tilt_deg=np.rad2deg(envelope[i, 1]),
                        motor_saturation_fraction=metrics[i, 4] / max(metrics[i, 5], 1),
                        final_z=positions[i, -1],
                    )
                )
            print(f"Finished in {timings[f'{profile}/{variant}']}s", flush=True)
    with (out / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(
        mode=mode,
        execution="Elodin World.to_jax + jax.jit/vmap/fori_loop, CPU",
        native_cli=False,
        upstream_commit="7776840bfb930104bbc4139759ef13c2d985e718",
        seed=args.seed,
        trials_per_cell=trials,
        total_flights=len(rows),
        gains=gains,
        strengths=strengths,
        seconds=seconds,
        control_hz=ex.CONTROL_HZ,
        physics_hz=ex.CONTROL_HZ * args.substeps,
        paired_inputs_sha256=input_hash,
        profiles={k: v.tolist() for k, v in ex.PROFILES.items()},
        failure_criteria={
            "post_1s_rate_vector_rms_rad_s": 0.25,
            "max_tilt_deg": 75,
            "ground_z_m": 0,
        },
        python=platform.python_version(),
        platform=platform.platform(),
        dependencies={
            p: importlib.metadata.version(p)
            for p in ["elodin", "jax", "jaxlib", "numpy", "matplotlib"]
        },
        source_sha256=source_hashes(),
        runtime_seconds=timings,
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out / "environment-lock.txt").write_text(
        subprocess.check_output(
            [__import__("sys").executable, "-m", "pip", "freeze"], text=True
        )
    )
    if not args.smoke:
        from report import report

        report(out)
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
