"""Freeze revised selection from old training data, then evaluate new seeds."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess

import numpy as np
import experiment as ex
from yaw_tuning import BASE, STRENGTHS, run_stage
from yaw_tuning_analysis import write_csv
from yaw_objective_v2_report import report
from yaw_objective_v2 import read_training, select
from run import source_hashes

SEED = 20261203
TRIALS = 64
STRATEGIES = ["baseline", "previous", "revised"]


def canonical_hash(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def evaluation_batch(previous, revised):
    records = []
    for strength in STRENGTHS:
        choices = [(0, "baseline", BASE)]
        for strategy, selection in [("previous", previous), ("revised", revised)]:
            row = selection[str(strength)]
            choices.append(
                (
                    row["candidate"],
                    strategy,
                    np.array([row[k] for k in ["p", "i", "d"]]),
                )
            )
        for candidate, strategy, gains in choices:
            for trial in range(TRIALS):
                records.append(
                    dict(
                        strength=strength,
                        candidate=candidate,
                        strategy=strategy,
                        trial=trial,
                        p=float(gains[0]),
                        i=float(gains[1]),
                        d=float(gains[2]),
                    )
                )
    inputs = ex.trial_inputs(
        np.ones(len(records)),
        np.array([r["strength"] for r in records]),
        np.array([r["trial"] for r in records]),
        SEED,
    )
    gains = np.array([[r[k] for k in ["p", "i", "d"]] for r in records])
    return records, inputs, gains


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/yaw-tuning-v2"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    training_path = Path("results/yaw-tuning/training.csv")
    previous_path = Path("results/yaw-tuning/selected.json")
    training = read_training(training_path)
    assert len(training) == 10560
    scores, selected = select(training)
    write_csv(out / "candidate_scores.csv", scores)
    (out / "selected.json").write_text(json.dumps(selected, indent=2) + "\n")
    selection_hash = canonical_hash(out / "selected.json")
    print("Frozen revised selection: " + json.dumps(selected), flush=True)
    previous = json.loads(previous_path.read_text())
    evaluation, digest = run_stage(
        "evaluation", out, prepared=evaluation_batch(previous, selected)
    )
    assert canonical_hash(out / "selected.json") == selection_hash
    metadata = dict(
        reused_training_flights=len(training),
        evaluation_flights=len(evaluation),
        evaluation_trials_per_cell=TRIALS,
        evaluation_seed=SEED,
        strategies=STRATEGIES,
        training_path=str(training_path),
        training_csv_lf_sha256=canonical_hash(training_path),
        previous_selection_lf_sha256=canonical_hash(previous_path),
        selected_lf_sha256=selection_hash,
        evaluation_inputs_sha256=digest,
        code_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        source_sha256=source_hashes(),
        dependencies={
            p: importlib.metadata.version(p)
            for p in ["elodin", "jax", "jaxlib", "numpy", "matplotlib"]
        },
        execution="Elodin World.to_jax / JAX CPU; 18 seconds; 300/900 Hz",
        objective="mean(normalized yaw RMS) + 0.5*mean(max(0,1-response)^2) + 2*failure_fraction + 4*newly_failed_fraction",
        failure_criteria=dict(rate_rms=0.25, tilt_deg=75, ground_z=0),
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    report(out)


if __name__ == "__main__":
    main()
