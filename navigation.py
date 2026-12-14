"""Offline NumPy navigation experiments. No hardware or SDK interface."""
import argparse
import csv
from pathlib import Path
import numpy as np
from model import KT, KQ, CURVE, TORQUE_AXES, YAW, INERTIA, advance_quaternion, rotate

CASES = ('free', 'hold', 'wind_free', 'wind', 'gps', 'route')
ROUTE = np.array([[3., 0.], [3., 3.], [0., 3.], [0., 0.]])
DT = .01
# Map individual rotor thrusts to collective force and body moments.
MIX = np.column_stack((np.ones(4), TORQUE_AXES[:, :2], 2*YAW*KQ/KT))
ALLOCATE = np.linalg.inv(MIX)


def simulate(count=32, seed=1211, step=None):
    rng = np.random.default_rng(seed)
    case = np.repeat(CASES, count)
    n = len(case)
    def noise(sd, dims):
        return np.tile(rng.normal(0, sd, (count, dims)), (len(CASES), 1))
    free = np.isin(case, ['free', 'wind_free'])
    windy = ~np.isin(case, ['free', 'hold'])
    noisy = np.isin(case, ['gps', 'route'])
    route = case == 'route'
    p = np.column_stack((noise(.45, 2), np.full(n, 10.)))
    v = noise(.15, 3)
    q = np.column_stack((np.ones(n), noise(.025, 3)))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    omega = noise(.05, 3)
    rpm = np.full((n, 4), np.sqrt(9.81/(4*KT)))
    up = np.tile([0., 0., 1.], (n, 1))
    integral = np.zeros((n, 2))
    index = np.zeros(n, int)
    dwell = np.zeros(n, int)
    visited = np.zeros(n, int)
    peak_z = np.zeros(n)
    trace = []
    bias = noise(.08, 2)
    for tick in range(4000):
        t = tick * DT
        if tick % 20 == 0:
            fix = p[:, :2] + bias + noise(.18, 2)
            speed = v[:, :2] + noise(.08, 2)
            if tick == 0:
                estimate, velocity = fix, speed
            else:
                estimate += .35*(fix-estimate)
                velocity += .55*(speed-velocity)
        xy = np.where(noisy[:, None], estimate, p[:, :2])
        vel = np.where(noisy[:, None], velocity, v[:, :2])
        estimate += DT*velocity
        target = ROUTE[np.minimum(index, 3)] * route[:, None]
        error = target-xy
        near = (np.linalg.norm(error, axis=1) < .30) & (np.linalg.norm(vel, axis=1) < .35)
        dwell = np.where(route & near & (index < 4), dwell+1, 0)
        arrived = dwell >= 80
        visited += arrived & (np.linalg.norm(target-p[:, :2], axis=1) <= .65)
        index += arrived
        dwell[arrived] = 0
        integral = np.clip(integral + DT*error, -2., 2.)
        accel = np.clip(1.15*error - 1.85*vel + .24*integral, -2., 2.)
        accel[free] = 0
        vertical = 9.81 + 5*(10-p[:, 2]) - 3.6*v[:, 2]
        desired = np.column_stack((accel, vertical))
        desired /= np.linalg.norm(desired, axis=1, keepdims=True)
        axis = rotate(q, up)
        inverse = q.copy()
        inverse[:, 1:] *= -1
        body = rotate(inverse, desired)
        torque = INERTIA*(45*np.cross(up, body) - 9*omega)
        torque[:, 2] = -.12*omega[:, 2]
        collective = vertical / np.maximum(axis[:, 2], .6)
        demand = np.column_stack((collective, torque)) @ ALLOCATE
        requested = np.clip(np.sqrt(np.maximum(0, demand)/KT), CURVE[0, 3], CURVE[-1, 3])
        rpm += DT/(.1+DT)*(requested-rpm)
        actual = rpm**2*KT @ MIX
        air = v.copy()
        if t >= 3:
            air[windy, 0] -= 1.8 + .5*np.sin(t)
            air[windy, 1] += .8 + (1.2 if 12 <= t < 15 else 0)
        force = axis*actual[:, :1] - 9.81*up - .1*air*np.linalg.norm(air, axis=1, keepdims=True)
        if step is None:
            omega += DT*(actual[:, 1:]-np.cross(omega, omega*INERTIA))/INERTIA
            q = advance_quaternion(q, omega, DT)
            v += DT*force
            p += DT*v
        else:
            p, v, q, omega = step(p, v, q, omega, actual[:, 1:], force)
        peak_z = np.maximum(peak_z, abs(p[:, 2]-10))
        if tick % 10 == 9:
            trace.append(p.copy())
    trace = np.array(trace)
    if not np.isfinite(trace).all():
        raise ValueError('Nonfinite state')
    radius = np.linalg.norm(trace[:, :, :2], axis=2)
    tail = radius[-50:].max(axis=0)
    passed = (tail <= .75) & (peak_z <= .5) & (~route | (visited == 4))
    rows = [dict(case=c, trial=i%count, peak_height_error_m=peak_z[i],
                 final_5s_max_radius_m=tail[i], waypoints=visited[i], passed=bool(passed[i]))
            for i, c in enumerate(case)]
    return rows, trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=1211)
    parser.add_argument('--count', type=int, default=32)
    parser.add_argument('--out', type=Path, default=Path('results/navigation'))
    parser.add_argument('--elodin', action='store_true')
    args = parser.parse_args()
    if args.count < 1:
        parser.error('count must be positive')
    step = None
    if args.elodin:
        from navigation_elodin import build
        step = build(DT)
        if args.out == Path("results/navigation"):
            args.out = Path("results/navigation-elodin")
    rows, trace = simulate(args.count, args.seed, step)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'trials.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for case in CASES:
        group = [r for r in rows if r['case']==case]
        print(case, sum(r['passed'] for r in group), 'median tail max',
              round(np.median([r['final_5s_max_radius_m'] for r in group]), 3),
              'peak dz', round(max(r['peak_height_error_m'] for r in group), 3))
    np.savez_compressed(args.out/'positions.npz', xyz=trace, backend='Elodin' if args.elodin else 'NumPy', seed=args.seed, count=args.count, cases=CASES)


if __name__ == '__main__':
    main()

