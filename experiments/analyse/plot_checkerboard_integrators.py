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

path = './checkerboard/results/'
hs = [0.1, 0.3, 0.5, 0.7, 0.9, 666.]
nstepss = [4, 8, 16, 32, 64, 128]
integrators = ['ev', 'emm', 'ddpm']

# Load
errs_marginals = np.zeros((len(hs), len(integrators), len(nstepss)))
errs_path = np.zeros((len(hs), len(integrators), len(nstepss)))
hursts = np.zeros((len(hs), len(nstepss)))
for i, h in enumerate(hs):
    for j, integrator in enumerate(integrators):
        for k, nsteps in enumerate(nstepss):
            data = np.load(path + f'errs-{integrator}-{nsteps}-molchan-{h}-1.0-true_ref.npz')
            errs_marginals[i, j, k] = np.median(data['errs_marginals'])
            errs_path[i, j, k] = data['err_path']
            hursts[i, k] = data['hurst']
h_ests = hursts[-1]

# Plot
labels = ['Euler--Volterra', 'Euler--Maruyama', 'DDPM']
styles = [dict(color='black', linestyle='-', marker='o'),
          dict(color='0.5', linestyle='--', marker='s'),
          dict(color='black', linestyle='-.', marker='^', markerfacecolor='white')]
titles = ([f'$H = {h_}$' for h_ in hs[:-1]]
          + [rf'$\widehat{{H}} \approx {np.mean(h_ests):.2f}$'])

# Plot median over marginals errors, and the path errors
for errs, ylabel, filename in [(errs_marginals, r'SWD (median over $\tau$)', 'checkerboard_integrators_marginal_median.pdf'),
                               (errs_path, 'Bures on $[0, T]$', 'checkerboard_integrators_path.pdf')]:
    fig, axes = plt.subplots(nrows=2, ncols=3, sharex=True, sharey=True, figsize=(16, 8))
    for i, ax in enumerate(axes.reshape(-1)):
        for j in range(len(labels)):
            ax.plot(nstepss, errs[i, j], linewidth=2, markersize=9, label=labels[j], **styles[j])
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.set_title(titles[i])
        ax.grid(linestyle='--', alpha=0.3, which='both')
    axes[0, 0].set_xticks(nstepss)
    for ax in axes[1]:
        ax.set_xlabel('$N$')
        ax.xaxis.set_major_formatter(ScalarFormatter())
    axes[0, -1].legend(loc='upper right')
    fig.supylabel(ylabel, x=-0.000001)
    plt.tight_layout(pad=.1)
    plt.savefig(filename, transparent=True)
plt.show()
