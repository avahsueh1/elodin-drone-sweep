"""Windowed vertical impulse estimator; no access to true motor strength."""

import numpy as np

WINDOW_TICKS = 75  # 0.25 s at 300 Hz
BLEND = 0.5
LOWER, UPPER = 0.6, 1.4


def update(state, rpm, velocity, vertical, clock, coefficient, mass, dt=1 / 300, xp=np):
    estimate, impulse, count, reference_velocity, previous_acceleration = state
    nominal_acceleration = coefficient * xp.sum(rpm**2) * vertical / mass
    impulse = impulse + (previous_acceleration + nominal_acceleration) * (0.5 * dt)
    count = count + 1
    elapsed = count * dt
    # Velocity differences cancel fixed sensor bias. No noisy differentiation
    # at control rate: integrate modeled lift across a quarter-second window.
    observed_impulse = velocity - reference_velocity + 9.81 * elapsed
    candidate = xp.clip(observed_impulse / xp.maximum(impulse, 1e-9), LOWER, UPPER)
    ready = count >= WINDOW_TICKS
    excited = impulse >= 0.25 * 9.81 * elapsed
    estimate = xp.where(
        ready & excited, estimate + BLEND * (candidate - estimate), estimate
    )
    next_state = xp.array(
        [
            estimate,
            xp.where(ready, 0.0, impulse),
            xp.where(ready, 0.0, count),
            xp.where(ready, velocity, reference_velocity),
            nominal_acceleration,
        ]
    )
    initial = xp.array([1.0, 0.0, 0.0, velocity, nominal_acceleration])
    return xp.where(clock <= 0.0, initial, next_state)
