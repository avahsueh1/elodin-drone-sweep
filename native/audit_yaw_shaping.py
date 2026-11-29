"""Audit saved shaping outputs without requiring the Elodin SDK."""

import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import numpy as np


def audit(out):
    out = Path(out)
    metadata = json.loads((out / "metadata.json").read_text())
    rows = list(csv.DictReader((out / "evaluation.csv").open()))
    keys = ["strength", "amplitude", "dwell", "mixer", "strategy", "trial"]
    assert len(rows) == metadata["evaluation_flights"] == 9216
    assert len({tuple(r[k] for k in keys) for r in rows}) == 9216
    inputs = np.load(out / "evaluation_inputs.npz")
    names = [
        "parameters",
        "noise_seed",
        "euler",
        "body_rate",
        "velocity",
        "height",
        "shape_fraction",
    ]
    assert (
        hashlib.sha256(b"".join(inputs[k].tobytes() for k in names)).hexdigest()
        == metadata["evaluation_inputs_sha256"]
    )
    for path, sha in metadata["source_sha256"].items():
        assert (
            hashlib.sha256(
                subprocess.check_output(
                    ["git", "show", metadata["code_commit"] + ":" + path]
                )
            ).hexdigest()
            == sha
        ), path
    for old in [
        "native/paired_inputs.npz",
        "mixer-followup/paired_inputs.npz",
        "yaw-envelope/paired_inputs.npz",
        "yaw-tuning/training_inputs.npz",
        "yaw-tuning/evaluation_inputs.npz",
        "yaw-tuning-v2/evaluation_inputs.npz",
    ]:
        assert not set(inputs["noise_seed"]).intersection(
            np.load(Path("results") / old)["noise_seed"]
        ), old
    assert len(set(inputs["noise_seed"])) == 64
    for r in rows:
        for k, v in r.items():
            if k not in [
                "strategy",
                "mixer",
                "failed",
                "ground",
                "tilt",
                "tracking",
                "shaped_failed",
            ]:
                assert math.isfinite(float(v)), (k, v)
        assert (r["failed"] == "True") == any(
            r[k] == "True" for k in ["ground", "tilt", "tracking"]
        )
        assert (r["tracking"] == "True") == (float(r["rate_rms"]) > 0.25)
        assert (r["shaped_failed"] == "True") == (
            r["ground"] == "True"
            or r["tilt"] == "True"
            or float(r["shaped_rate_rms"]) > 0.25
        )
        assert (r["ground"] == "True") == (float(r["min_z"]) <= 0)
        assert (r["tilt"] == "True") == (float(r["peak_tilt_deg"]) > 75)
        if r["ground"] == "False":
            assert int(r["active_samples"]) == 4800
        idx = (
            [0.8, 1.0, 1.2, 1.6].index(float(r["strength"])) * 192
            + metadata["strategies"].index(r["strategy"]) * 64
            + int(r["trial"])
        )
        assert int(r["noise_seed"]) == inputs["noise_seed"][idx]
        assert inputs["parameters"][idx, 1] == float(r["strength"])
        assert inputs["shape_fraction"][idx] == metadata["fractions"][r["strategy"]]
        np.testing.assert_array_equal(
            [float(r[k]) for k in ["p", "i", "d"]], [2.5, 0.02, 0.01]
        )
        if r["strategy"] != "baseline":
            limit = (
                metadata["torque_bound"]["nominal_acceleration"]
                * float(r["strength"])
                * metadata["fractions"][r["strategy"]]
            )
            np.testing.assert_allclose(
                float(r["acceleration_limit"]), limit, rtol=1e-12
            )
            assert float(r["peak_reference_acceleration"]) <= limit + 1e-10
        else:
            assert float(r["reference_deviation_rms"]) == 0
            np.testing.assert_allclose(
                float(r["rate_rms"]), float(r["shaped_rate_rms"]), rtol=1e-11
            )
    traces = np.load(out / "representative_traces.npz")
    second = np.arange(5400) // 300
    rp = np.array([[0.2, 0.1], [-0.2, 0.1], [0.2, -0.1], [-0.2, -0.1]])
    raw = np.zeros((5400, 3))
    active = (second >= 1) & (second < 17)
    raw[active, :2] = rp[(second[active] - 1) % 4]
    raw[active, 2] = 0.8 * np.where((second[active] - 1) % 2 == 0, 1, -1)
    for mixer in ["before", "after"]:
        for strategy in metadata["strategies"]:
            trace = traces[f"{mixer}_{strategy}"]
            r = next(
                r
                for r in rows
                if r["mixer"] == mixer
                and r["strategy"] == strategy
                and float(r["strength"]) == 1
                and float(r["amplitude"]) == 0.8
                and int(r["dwell"]) == 1
                and int(r["trial"]) == 0
            )
            assert r["ground"] == "False"
            error = trace[:, :3] - raw
            shaped_error = error.copy()
            shaped_error[:, 2] = trace[:, 2] - trace[:, 3]
            values = dict(
                rate_rms=np.sqrt(np.mean(np.sum(error[300:] ** 2, axis=1))),
                shaped_rate_rms=np.sqrt(
                    np.mean(np.sum(shaped_error[300:] ** 2, axis=1))
                ),
                yaw_rms=np.sqrt(np.mean(error[300:5100, 2] ** 2)),
                shaped_yaw_rms=np.sqrt(np.mean(shaped_error[300:5100, 2] ** 2)),
                reference_deviation_rms=np.sqrt(
                    np.mean((raw[300:5100, 2] - trace[300:5100, 3]) ** 2)
                ),
            )
            for k, v in values.items():
                np.testing.assert_allclose(float(r[k]), v, rtol=1e-10, atol=1e-12)
    for cell in csv.DictReader((out / "cells.csv").open()):
        data = [r for r in rows if all(r[k] == cell[k] for k in keys[:-1])]
        assert len(data) == 64
        assert int(cell["failed"]) == sum(r["failed"] == "True" for r in data)
    print(
        "PASS: 9,216 unique flights, all flags, finite metrics, unchanged gains, paired/fresh seeds, source/input hashes, acceleration bounds, and independent raw/shaped trace scoring."
    )


if __name__ == "__main__":
    import sys

    audit(Path(sys.argv[1]))
