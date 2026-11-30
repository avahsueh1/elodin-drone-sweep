"""Synthetic whole-frame telemetry transport at 300 Hz; hold last on loss."""

import jax
import jax.numpy as jnp

PROFILES = {
    "immediate": (0, 0.0, False),
    "delay30": (9, 0.0, False),
    "delay100": (30, 0.0, False),
    "loss20": (0, 0.2, False),
    "burst200": (0, 0.0, True),
    "delay100_burst200": (30, 0.0, True),
}


def advance(state, sample, tick, delay, missing):
    """31 queued frames, held frame, then age/drop-count/missing/sample-count.

    The first acquired frame fills prehistory; no true RPM is synthesized.
    If that frame is lost the output is zero until a packet arrives.
    """
    history = jnp.concatenate([sample[None, :], state[:30]], axis=0)
    history = jnp.where(tick == 0, jnp.broadcast_to(sample, (31, 4)), history)
    received = jnp.where(missing, state[31], history[delay])
    age = jnp.where(missing, state[32, 0] + 1 / 300, jnp.minimum(tick, delay) / 300)
    stats = jnp.array([age, state[32, 1] + missing, missing, state[32, 3] + 1])
    return jnp.concatenate([history, received[None, :], stats[None, :]]), received


def transport(state, sample, seed, clock, profile):
    delay, probability, burst = PROFILES[profile]
    tick = jnp.rint(clock * 300).astype(jnp.int32)
    key = jax.random.fold_in(jax.random.key(seed.astype(jnp.uint32)), 0x525054)
    lost = jax.random.uniform(jax.random.fold_in(key, tick)) < probability
    # Deterministic recurring loss includes the critical 100-300 ms startup window.
    phase = tick % 300
    lost = lost | (burst & (phase >= 30) & (phase < 90))
    return advance(state, sample, tick, delay, lost)
