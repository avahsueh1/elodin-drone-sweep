"""Synthetic RPM telemetry; percentages are assumptions, not device specs."""

import jax
import jax.numpy as jnp

LEVELS = {
    "exact": (0.0, 0.0, 0.0),
    "moderate": (0.02, 0.01, 20.0),
    "stress": (0.05, 0.03, 50.0),
}


def measured_rpm(rpm, seed, clock, level="exact"):
    if level == "exact":
        return rpm
    relative, bias_sigma, floor = LEVELS[level]
    key = jax.random.key(seed.astype(jnp.uint32))
    tick = jnp.rint(clock * 300).astype(jnp.uint32)
    white = jax.random.normal(
        jax.random.fold_in(jax.random.fold_in(key, 0x52504D), tick),
        rpm.shape,
        dtype=rpm.dtype,
    )
    bias = jax.random.normal(
        jax.random.fold_in(key, 0x525042), rpm.shape, dtype=rpm.dtype
    )
    sigma = jnp.sqrt((relative * rpm) ** 2 + floor**2)
    return jnp.maximum(0.0, rpm * (1 + bias_sigma * bias) + sigma * white)
