"""Project timestamped RPM using commanded PWM and a nominal motor model.

No true motor RPM or strength enters this function. History row 91 logs the
effective current RPM; rows 0:91 are free-running nominal predictions.
"""

import jax.numpy as jnp

POLICIES = {"baseline": None, "age10": 0.01, "age30": 0.03, "age100": 0.1}


def compensate(history, received, age, clock, target_rpm, decay, horizon):
    predicted = decay * history[0] + (1 - decay) * target_rpm
    predicted = jnp.where(clock <= 0, received, predicted)
    queued = jnp.concatenate([predicted[None, :], history[:90]])
    queued = jnp.where(clock <= 0, jnp.broadcast_to(received, (91, 4)), queued)
    lag = jnp.maximum(0, jnp.rint(age * 300).astype(jnp.int32))
    # Propagate the old measurement residual to now using the same commands.
    # Outside retained history, use the model rather than a wrong timestamp.
    residual = jnp.where(lag <= 90, received - queued[jnp.minimum(lag, 90)], 0.0)
    projected = jnp.maximum(0.0, predicted + decay**lag * residual)
    weight = jnp.clip(age / horizon, 0.0, 1.0)
    effective = jnp.maximum(0.0, received + weight * (projected - received))
    return jnp.concatenate([queued, effective[None, :]]), effective
