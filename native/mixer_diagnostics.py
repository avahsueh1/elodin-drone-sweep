"""Read-only allocation diagnostics, checked against real SDK mixer outputs."""

import numpy as np


def allocation(inputs, fixed, matrix, hover=0.35):
    x = np.asarray(inputs)
    roll, pitch, yaw, throttle = np.moveaxis(x, -1, 0)
    rf, pf, yf, tf = matrix
    avg = np.clip(0.5 * hover + 0.5 * throttle, throttle, 1)
    best = np.minimum(0.5, avg)
    out = roll[..., None] * rf + pitch[..., None] * pf
    room = out + best[..., None]
    predicate = yaw[..., None] * yf
    predicate = predicate > 0 if fixed else predicate != 0
    room = np.where(predicate, 1 - room, room)
    allowed = np.min(np.maximum(room, 0) / abs(yf), axis=-1)
    clipped = np.clip(yaw, -allowed, allowed)
    out = out + clipped[..., None] * yf
    low, high = out.min(axis=-1), out.max(axis=-1)
    scale = np.minimum(1, 1 / np.maximum(high - low, 1e-30))
    scale = np.where(
        avg + low < 0, np.minimum(scale, -avg / np.minimum(low, -1e-30)), scale
    )
    low, high = low * scale, high * scale
    best = -low
    adj = np.clip(np.where(scale < 1, 0, throttle - best), 0, 1 - (best + high))
    linear = np.clip((best + adj)[..., None] * tf + out * scale[..., None], 0, 1)
    return linear, allowed, clipped, scale


def decode_pwm(pwm, minimum, maximum, exponent=0.65):
    actuator = (np.asarray(pwm) - minimum) / (maximum - minimum)
    return exponent * actuator**2 + (1 - exponent) * actuator
