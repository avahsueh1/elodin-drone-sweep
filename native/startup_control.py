"""Short-lived downward-velocity braking, with the existing acceleration cap."""

import numpy as np


def braking(acceleration, speed, clock, gain=0.0, xp=np):
    weight = xp.clip((1.5 - clock) / 0.5, 0.0, 1.0)
    return xp.clip(acceleration + gain * xp.maximum(-speed, 0.0) * weight, -4.0, 4.0)
