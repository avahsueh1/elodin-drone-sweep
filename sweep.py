"""Reproduce the standalone fallback campaign and figures."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from model import simulate


def wilson(k, n):
    p, z = k / n, 1.959963984540054
    center = (p + z*z / (2*n)) / (1 + z*z/n)
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return center-half, center+half


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--seed', type=int, default=20261109)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    out = args.out or Path('results/quick' if args.quick else 'results/full')
    out.mkdir(parents=True, exist_ok=True)
    gains = np.array([.1, .5, 1, 2, 4]) if args.quick else np.array([.1, .2, .3, .5, .7, 1., 1.3, 1.6, 2., 2.5, 3., 3.5, 4.])
    strengths = np.linspace(.4, 1.6, 5 if args.quick else 13)
    trials = 8 if args.quick else 32
    g, s, t = np.meshgrid(gains, strengths, np.arange(trials), indexing='ij')
    start = time.perf_counter()
    result = simulate(g.ravel(), s.ravel(), t.ravel(), args.seed)
    if result['invalid'].any():
        raise RuntimeError('Nonfinite simulation states: investigate before plotting.')
    fields = ['gain_scale', 'thrust_scale', 'trial', *result]
    with (out / 'trials.csv').open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(fields)
        writer.writerows(zip(g.ravel(), s.ravel(), t.ravel(), *result.values()))
    fail = result['failed'].reshape(g.shape).sum(axis=2)
    rates = fail / trials
    low, high = wilson(fail, trials)
    with (out / 'grid.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['gain_scale', 'thrust_scale', 'failures', 'trials', 'failure_rate', 'wilson95_low', 'wilson95_high'])
        for i, gain in enumerate(gains):
            for j, strength in enumerate(strengths):
                writer.writerow([gain, strength, fail[i,j], trials, rates[i,j], low[i,j], high[i,j]])
    fig, ax = plt.subplots(figsize=(9, 6))
    mesh = ax.pcolormesh(gains, strengths, rates.T, vmin=0, vmax=1, cmap='magma', shading='nearest')
    if rates.min() < .5 < rates.max():
        lines = ax.contour(gains, strengths, rates.T, levels=[.5], colors='cyan', linewidths=2)
        ax.clabel(lines, fmt={.5: '50% failure'}, fontsize=10)
    ax.set(xlabel='Rate PID gain multiplier (P, I, D together)', ylabel='Motor thrust / reaction-torque multiplier', title=f'Rate-control failure map | {trials} trials per cell\nStandalone NumPy fallback, 6-second flights')
    fig.colorbar(mesh, ax=ax, label='Empirical failure rate')
    fig.tight_layout(); fig.savefig(out / 'failure_heatmap.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    for strength in [.4, 1., 1.6]:
        j = int(np.argmin(abs(strengths - strength)))
        ax.plot(gains, rates[:,j], 'o-', label=f'Motor strength {strengths[j]:.1f}x')
        ax.fill_between(gains, low[:,j], high[:,j], alpha=.12)
    ax.set(xlabel='Rate PID gain multiplier', ylabel='Empirical failure rate', ylim=(-.03, 1.03), title='Slices through the failure map\nShading: pointwise 95% Wilson intervals')
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(out / 'gain_slices.png', dpi=180); plt.close(fig)
    nominal = (np.isclose(g.ravel(), 1) & np.isclose(s.ravel(), 1))
    meta = dict(backend='standalone-numpy-fallback', upstream_commit='d76a3731086ff5cdf1d5b1aeb518f66177bb63e3',
                seed=args.seed, gains=gains.tolist(), strengths=strengths.tolist(), trials_per_cell=trials,
                total_trials=g.size, seconds=6, control_hz=300, physics_hz=900,
                failure_criteria=dict(rate_vector_rms_after_1s_rad_s=.25, tilt_deg=75, ground_z_m=0),
                reason_counts={key:int(result[key].sum()) for key in ['ground','tilt','tracking','invalid']},
                nominal_failures=int(result['failed'][nominal].sum()), nominal_trials=int(nominal.sum()),
                python=platform.python_version(), numpy=np.__version__, matplotlib=matplotlib.__version__,
                source_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['model.py','sweep.py','vendor/elodin/motor_thrust_curve.csv']},
                wall_seconds=round(time.perf_counter()-start, 2))
    (out / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
