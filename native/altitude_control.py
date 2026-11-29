"""Pure vertical feedback and motor-curve inversion, shared by simulation/tests."""

import numpy as np

TARGET_HEIGHT = 10.0
KP, KD, KI = 2.0, 2.8, 0.4


def feedback(height, velocity, integral, dt, xp=np):
    error = TARGET_HEIGHT - height
    candidate = xp.clip(integral + error * dt, -2.0, 2.0)
    demand = KP * error - KD * velocity + KI * candidate
    # Stop integrating when acceleration saturates in the direction of error.
    accept = (
        ((demand >= -4) & (demand <= 4))
        | ((demand > 4) & (error < 0))
        | ((demand < -4) & (error > 0))
    )
    new_integral = xp.where(accept, candidate, integral)
    return xp.clip(
        KP * error - KD * velocity + KI * new_integral, -4.0, 4.0
    ), new_integral


def throttle_for_force(
    force, coefficient, pwm_ref, rpm_ref, pwm_min, pwm_max, exponent, xp=np
):
    rpm = xp.sqrt(xp.maximum(force, 0) / (4 * coefficient))
    # The measured RPM curve is not monotonic. Find its first piecewise-linear
    # crossing rather than treating RPM as a sorted interpolation coordinate.
    pr, rr = xp.asarray(pwm_ref), xp.asarray(rpm_ref)
    dr = rr[1:] - rr[:-1]
    valid = (rpm >= xp.minimum(rr[:-1], rr[1:])) & (rpm <= xp.maximum(rr[:-1], rr[1:]))
    fraction = (rpm - rr[:-1]) / xp.where(dr != 0, dr, 1.0)
    crossing = pr[:-1] + fraction * (pr[1:] - pr[:-1])
    pwm = xp.min(xp.where(valid, crossing, xp.inf))
    pwm = xp.where(rpm <= rr[0], pwm_min, xp.where(rpm >= rr[-1], pwm_max, pwm))
    actuator = xp.clip((pwm - pwm_min) / (pwm_max - pwm_min), 0, 1)
    return exponent * actuator**2 + (1 - exponent) * actuator
