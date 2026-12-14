"""Render saved navigation trajectories without running a new simulation."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from navigation import ROUTE


def render(folder):
    with np.load(folder/'positions.npz') as data:
        xyz = data['xyz']
        count = int(data['count'])
        traces = dict(zip(data['cases'], np.split(xyz, len(data['cases']), axis=1)))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
    fig.suptitle(f'Horizontal control   /   {count} paired trials per scenario', fontsize=16)
    seconds = np.arange(1, len(xyz)+1)/10
    for case, name, color in [('wind_free','Wind, no hold','#ad5738'),
                              ('wind','Wind, exact sensing','#13796d'),
                              ('gps','Wind, noisy GPS','#3458a0')]:
        distance = np.linalg.norm(traces[case][:,:,:2], axis=2)
        low, med, high = np.percentile(distance, [10,50,90], axis=1)
        left.fill_between(seconds, low, high, color=color, alpha=.14)
        left.plot(seconds, med, label=name, color=color, lw=2)
    left.set(yscale='log', xlabel='Time (s)', ylabel='Distance from origin (m)',
             title='Median and 10th to 90th percentiles')
    left.legend(frameon=False, loc='upper left')
    route = traces['route']
    right.plot(route[:,:,0], route[:,:,1], color='#13796d', alpha=.18, lw=1)
    targets = np.vstack(([0,0],ROUTE))
    right.plot(*targets.T, '--o', color='#192d42', lw=1.4, ms=5)
    for i, (x,y) in enumerate(ROUTE, 1):
        right.annotate(str(i), (x,y), xytext=(7,6), textcoords='offset points', weight='bold')
    right.set(aspect='equal', xlabel='X (m)', ylabel='Y (m)', title='All routes with wind and noisy GPS')
    for ax in (left,right):
        ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(folder/'navigation.png', dpi=135)
    plt.close(fig)


if __name__ == '__main__':
    render(Path('results/navigation'))
