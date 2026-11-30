"""Replay existing failure seeds with full motor/controller diagnostics."""

import gc
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import jax
import numpy as np
from maneuver_plan import make_plan
from recovery import runner, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corrected", action="store_true")
    corrected = parser.parse_args().corrected
    if corrected:
        source = Path(__file__).parent / "vendor/drone/sim.py"
        assert (
            "torque = rpm**2 * torque_constant * jnp.sign(yaw_factor)"
            in source.read_text()
        )
    out = Path(
        "results/overshoot-probe-corrected" if corrected else "results/overshoot-probe"
    )
    out.mkdir(parents=True, exist_ok=True)
    traces, rows = {}, []
    for strength, indices in [(1.2, [26, 55, 63]), (0.8, [13])]:
        folder = Path(f"results/strength-compensation/evaluation/strength-{strength:g}")
        data = np.load(folder / "inputs.npz")
        original = json.loads((folder / "flights.json").read_text())
        args = [
            data[k][indices]
            for k in ["noise_seed", "euler", "body_rate", "velocity", "height"]
        ]
        for strategy in ["baseline", "adaptive"]:
            for mixer in ["before", "after"]:
                for noise in ["exact", "stress"]:
                    print(strength, strategy, mixer, noise, flush=True)
                    plan = make_plan(90, max_acceleration=0.25 * 0.41332141725746246)
                    batch = np.asarray(
                        runner(
                            plan,
                            mixer,
                            4.0,
                            1.2,
                            "hover" if strength == 1.2 else "stopped",
                            strength=strength,
                            rpm_noise=noise,
                            adaptive=strategy == "adaptive",
                            diagnostics=True,
                        )(*args)
                    )
                    for index, t in zip(indices, batch):
                        name = f"{strength:g}_{strategy}_{mixer}_{noise}_{index}"
                        ref = next(
                            r
                            for r in original
                            if r["trial"] == index
                            and r["sign"] == 1
                            and r["strategy"] == strategy
                            and r["mixer"] == mixer
                            and r["rpm_noise"] == noise
                            and r["motor_start"]
                            == ("hover" if strength == 1.2 else "stopped")
                        )
                        m = metrics(plan, t)
                        for k, v in ({} if corrected else m).items():
                            np.testing.assert_allclose(
                                v,
                                ref[k],
                                atol=1e-10,
                                rtol=1e-10,
                                err_msg=name + ":" + k,
                            )
                        traces[name] = t
                        rows.append(dict(case=name, **m))
                    del batch
                    jax.clear_caches()
                    gc.collect()
    np.savez_compressed(out / "traces.npz", **traces)
    (out / "scores.json").write_text(json.dumps(rows, indent=2) + "\n")
    (out / "metadata.json").write_text(
        json.dumps(
            dict(
                code_commit=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                trace_sha256=hashlib.sha256(
                    (out / "traces.npz").read_bytes()
                ).hexdigest(),
                flights=len(rows),
                original_score_reproduction=not corrected,
                corrected_torque=corrected,
                motor_model_sha256=hashlib.sha256(
                    (Path(__file__).parent / "vendor/drone/sim.py").read_bytes()
                ).hexdigest(),
                columns="Original 24 baseline or 29 adaptive; then input4, PID9 row-major, actual per-motor thrust4.",
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        "Corrected diagnostic replays"
        if corrected
        else "All original scores reproduced",
        len(rows),
        flush=True,
    )


if __name__ == "__main__":
    main()
