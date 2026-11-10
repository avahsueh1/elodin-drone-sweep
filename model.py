"""Standalone NumPy fallback; does not execute the Elodin SDK or MEKF.

Adapted equations: vendor/elodin/{control,motors,sim,params}.py (Apache-2.0).
All batches use body axes forward/left/up and world Z up. Quaternions are wxyz.
"""
from pathlib import Path
import numpy as np

CURVE = np.loadtxt(Path(__file__).parent / 'vendor/elodin/motor_thrust_curve.csv', delimiter=',', skiprows=1)
KT = np.linalg.lstsq(CURVE[:, 3, None] ** 2, CURVE[:, 1], rcond=None)[0][0]
KQ = np.linalg.lstsq(CURVE[:, 3, None] ** 2, CURVE[:, 2], rcond=None)[0][0]
ANGLES = np.pi * np.array([.25, -.75, .75, -.25])
ROLL = np.sin(ANGLES - np.pi / 2) / 2 / np.max(np.abs(np.sin(ANGLES - np.pi / 2)))
PITCH = -np.sin(ANGLES) / 2 / np.max(np.abs(np.sin(ANGLES)))
YAW = np.array([-1., -1., 1., 1.]) / 2
ARMS = .24 * np.column_stack([np.sin(ANGLES), -np.cos(ANGLES), np.zeros(4)])
TORQUE_AXES = np.cross(ARMS, [0., 0., 1.])
INERTIA = np.array([.1, .1, .2])
GAINS = np.array([[.4, .4, 2.5], [.02, .02, .02], [.05, .05, .01]])


def motor_pwm(command):
    """Upstream mixer including yaw limiting and thrust linearization."""
    roll, pitch, yaw = command.T
    throttle = .40  # EDU-450 hover .35 + .05, as in rate_control
    avg = np.clip(.5 * .35 + .5 * throttle, throttle, 1.)
    out = roll[:, None] * ROLL + pitch[:, None] * PITCH
    room = out + min(.5, avg)
    # Preserve upstream jnp.positive(...) condition (numeric truthiness).
    room = np.where(np.positive(yaw[:, None] * YAW), 1 - room, room)
    allowed = np.min(np.maximum(room, 0) / np.abs(YAW), axis=1)
    out += np.clip(yaw, -allowed, allowed)[:, None] * YAW
    low, high = out.min(axis=1), out.max(axis=1)
    scale = 1 / np.maximum(high - low, 1.)
    scale = np.where(avg + low < 0, np.minimum(scale, -avg / np.minimum(low, -1e-15)), scale)
    low, high = low * scale, high * scale
    best = -low
    adj = np.where(scale < 1, 0., throttle - best)
    adj = np.clip(adj, 0., 1 - (best + high))
    linear = np.clip((best + adj)[:, None] + out * scale[:, None], 0, 1)
    actuator = (-.35 + np.sqrt(.35**2 + 4 * .65 * linear)) / (2 * .65)
    return actuator * (1857.5 - 1152.) + 1152.


def rotate(q, v):
    t = 2 * np.cross(q[:, 1:], v)
    return v + q[:, :1] * t + np.cross(q[:, 1:], t)


def advance_quaternion(q, omega, dt):
    # First-order body-rate quaternion integration with unit-norm projection.
    dq = np.column_stack([-np.sum(q[:, 1:] * omega, axis=1),
                          q[:, :1] * omega + np.cross(q[:, 1:], omega)])
    out = q + .5 * dt * dq
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def simulate(gain, strength, trial, seed=20261109, seconds=6., substeps=3):
    """Run independent trials in one batch; same trial randomness across grid cells."""
    gain, strength, trial = np.asarray(gain), np.asarray(strength), np.asarray(trial)
    n, count = len(gain), int(trial.max()) + 1
    rng = np.random.default_rng(seed)
    omega = rng.normal(0, .15, (count, 3))[trial]
    angles = rng.normal(0, np.deg2rad(3), (count, 3))[trial]
    q = np.column_stack([np.ones(n), .5 * angles])
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    pos = np.zeros((n, 3)); pos[:, 2] = 10 + rng.normal(0, .2, count)[trial]
    vel = rng.normal(0, .1, (count, 3))[trial]
    bias = rng.normal(0, .005, (count, 3))[trial]
    rpm = np.zeros((n, 4))
    error_prev = np.zeros((n, 3)); integral = error_prev.copy(); deriv = error_prev.copy()
    ground = np.zeros(n, bool); tilt_fail = ground.copy(); invalid = ground.copy()
    sse = np.zeros(n); samples = 0; min_z = pos[:, 2].copy()
    peak_tilt = np.zeros(n)
    dt = 1 / 300; h = dt / substeps
    e_alpha = np.array([1., 1., dt / (1 / (2 * np.pi * 2.5) + dt)])
    d_alpha = np.array([dt / (1 / (2 * np.pi * 10) + dt)] * 2 + [1.])
    plan = np.array([0., .3, -.2, 0., .4, -.7])
    for tick in range(round(seconds / dt)):
        target = np.zeros(3); target[1] = plan[min(int(tick * dt), 5)]
        gyro = omega + bias + rng.normal(0, .01, (count, 3))[trial]
        error = error_prev + e_alpha * (target - gyro - error_prev)
        integral += error * dt
        deriv += d_alpha * ((error - error_prev) / dt - deriv)
        command = gain[:, None] * (GAINS[0] * error + GAINS[1] * integral + GAINS[2] * deriv)
        error_prev = error
        desired_rpm = np.interp(motor_pwm(command), CURVE[:, 0], CURVE[:, 3])
        for _ in range(substeps):
            rpm += h / (h + .1) * (desired_rpm - rpm)
            thrust = rpm**2 * KT * strength[:, None]
            torque = thrust @ TORQUE_AXES
            torque[:, 2] += np.sum(rpm**2 * KQ * strength[:, None] * YAW, axis=1)
            omega += h * (torque - np.cross(omega, omega * INERTIA)) / INERTIA
            q = advance_quaternion(q, omega, h)
            force = rotate(q, np.column_stack([np.zeros((n, 2)), thrust.sum(axis=1)]))
            force -= .1 * vel * np.linalg.norm(vel, axis=1, keepdims=True)
            force[:, 2] -= 9.81  # 1 kg EDU-450
            vel += h * force
            pos += h * vel
            tilt = np.arccos(np.clip(rotate(q, np.tile([0., 0., 1.], (n, 1)))[:, 2], -1, 1))
            ground |= pos[:, 2] <= 0
            tilt_fail |= tilt > np.deg2rad(75)
            invalid |= ~np.isfinite(pos).all(axis=1) | ~np.isfinite(omega).all(axis=1)
            min_z = np.minimum(min_z, pos[:, 2]); peak_tilt = np.maximum(peak_tilt, tilt)
        if tick * dt >= 1:
            sse += np.sum((omega - target)**2, axis=1); samples += 1
    rms = np.sqrt(sse / samples)
    tracking = rms > .25
    return dict(failed=ground | tilt_fail | invalid | tracking, ground=ground,
                tilt=tilt_fail, invalid=invalid, tracking=tracking, rate_rms=rms,
                min_z=min_z, peak_tilt_deg=np.rad2deg(peak_tilt))
