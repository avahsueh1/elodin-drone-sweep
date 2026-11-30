"""Compare the pinned LPF diagnostic with its measured impulse response."""

import argparse
import hashlib
import json
from pathlib import Path
import bootstrap  # noqa: F401
import filter
import jax
import jax.numpy as jnp
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/filter-response"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_enable_x64", True)
    sample_rate = 300.0
    lpf = filter.LPF(20.0, sample_rate)
    impulse = jnp.zeros(2048).at[0].set(1.0)

    def step(previous, value):
        current = lpf.apply(previous, value)
        return current, current

    _, samples = jax.lax.scan(step, jnp.float64(0), impulse)
    frequencies = np.array([0.0, 5.0, 20.0, 100.0, 150.0])
    measured = np.abs(
        np.exp(-2j * np.pi * frequencies[:, None] * np.arange(2048) / sample_rate)
        @ np.asarray(samples)
    )
    original = np.asarray(lpf.freq_response(jnp.asarray(frequencies), sample_rate))
    alpha = float(lpf.alpha)
    corrected = alpha / np.abs(
        1 - (1 - alpha) * np.exp(-2j * np.pi * frequencies / sample_rate)
    )
    np.testing.assert_allclose(corrected, measured, rtol=1e-12, atol=1e-12)
    rows = [
        dict(
            frequency_hz=float(f),
            original_reported=float(o),
            measured_gain=float(m),
            corrected_reported=float(c),
        )
        for f, o, m, c in zip(frequencies, original, measured, corrected)
    ]
    data = dict(
        cutoff_hz=20,
        sample_rate_hz=300,
        impulse_samples=2048,
        vendor_filter_sha256_lf=hashlib.sha256(
            Path(filter.__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        jax_version=jax.__version__,
        rows=rows,
        note="Analysis helper defect; does not change LPF.apply or explain flight startup failures.",
    )
    (out / "comparison.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
