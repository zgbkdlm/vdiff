"""
Compare integrators with a fixed setting.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'text.latex.preamble': r'\usepackage{amsmath,amsfonts}',
    'font.size': 21})

hs = [0.1, 0.3, 0.5, 0.7, 0.9, 666.]
nstepss = [4, 8, 16, 32, 64, 128]

# Load
data = np.load('./checkerboard/results/errs_integrators.npz')
errs_marginals = np.nanmedian(data['errs_marginalss'], axis=-1)
errs_path = data['errs_path']
h_ests = data['hursts'][-1]

# Plot
labels = ['Euler--Volterra', 'Euler--Maruyama', 'DDPM']
styles = [dict(color='black', linestyle='-', marker='o'),
          dict(color='0.5', linestyle='--', marker='s'),
          dict(color='black', linestyle='-.', marker='^', markerfacecolor='white')]
titles = ([f'$H = {h_}$' for h_ in hs[:-1]]
          + [rf'$\widehat{{H}} \approx {np.mean(h_ests):.2f}$'])

# Plot median over marginals errors
fig, axes = plt.subplots(nrows=2, ncols=3, sharex=True, sharey=True, figsize=(16, 9))
for i, ax in enumerate(axes.reshape(-1)):
    for j in range(len(labels)):
        ax.plot(nstepss, errs_marginals[i, j], linewidth=2, markersize=9, label=labels[j], **styles[j])
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_title(titles[i])
    ax.grid(linestyle='--', alpha=0.3, which='both')
axes[0, 0].set_xticks(nstepss)
for ax in axes[1]:
    ax.set_xlabel('$N$')
    ax.xaxis.set_major_formatter(ScalarFormatter())
axes[0, -1].legend(loc='upper right')
fig.supylabel('Median SWD', x=-0.000001)
plt.tight_layout(pad=.1)
plt.savefig('checkerboard_integrators_marginal_median.pdf', transparent=True)
plt.show()

fig, axes = plt.subplots(nrows=2, ncols=3, sharex=True, sharey=True, figsize=(16, 9))
for i, ax in enumerate(axes.reshape(-1)):
    for j in range(len(labels)):
        ax.plot(nstepss, errs_path[i, j], linewidth=2, markersize=9, label=labels[j], **styles[j])
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_title(titles[i])
    ax.grid(linestyle='--', alpha=0.3, which='both')
axes[0, 0].set_xticks(nstepss)
for ax in axes[1]:
    ax.set_xlabel('$N$')
    ax.xaxis.set_major_formatter(ScalarFormatter())
axes[0, -1].legend(loc='upper right')
fig.supylabel('Bures', x=-0.000001)
plt.tight_layout(pad=.1)
plt.savefig('checkerboard_integrators_path.pdf', transparent=True)
plt.show()
