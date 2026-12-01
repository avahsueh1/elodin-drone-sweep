"""Physical rotor angle from RPM, with a densely sampled visual replay."""

import numpy as np

SPIN_SIGNS = np.array([1.0, 1.0, -1.0, -1.0])
VISUAL_HZ = 12000


def sample_rotors(times, rpm, query):
    """Integrate piecewise-linear recorded RPM exactly; degrees, never modulo.

    Motor reaction torque has the opposite sign to rotor angular momentum.
    rpm * 360 / 60 converts revolutions/minute to degrees/second.
    """
    times, rpm, query = np.asarray(times), np.asarray(rpm), np.asarray(query)
    assert rpm.shape == (len(times), 4) and np.all(np.diff(times) > 0)
    assert np.isfinite(rpm).all() and (rpm >= 0).all()
    assert query.min() >= times[0] and query.max() <= times[-1]
    dt = np.diff(times)
    integral = np.concatenate(
        [
            np.zeros((1, 4)),
            np.cumsum((rpm[:-1] + rpm[1:]) * (0.5 * dt[:, None]), axis=0),
        ]
    )
    index = np.minimum(np.searchsorted(times, query, side="right") - 1, len(times) - 2)
    elapsed = query - times[index]
    slope = (rpm[index + 1] - rpm[index]) / dt[index, None]
    current = rpm[index] + slope * elapsed[:, None]
    phase = (
        integral[index]
        + rpm[index] * elapsed[:, None]
        + 0.5 * slope * elapsed[:, None] ** 2
    )
    return current, phase * (6 * SPIN_SIGNS)


def sample_pose(times, pose, query):
    """Linear translation and shortest-arc normalized quaternion interpolation."""
    index = np.minimum(np.searchsorted(times, query, side="right") - 1, len(times) - 2)
    weight = ((query - times[index]) / (times[index + 1] - times[index]))[:, None]
    a, b = pose[index], pose[index + 1].copy()
    b[:, :4] *= np.where(np.sum(a[:, :4] * b[:, :4], axis=1) < 0, -1, 1)[:, None]
    result = a + weight * (b - a)
    result[:, :4] /= np.linalg.norm(result[:, :4], axis=1)[:, None]
    return result
