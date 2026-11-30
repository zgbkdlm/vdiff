"""
Cleveland dot plots of the sliced Wasserstein and counting errors, and a showcase of the samples.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'text.latex.preamble': r'\usepackage{amsmath,amsfonts}',
    'font.size': 21})

half_width = 3 ** 0.5
nstepss = [4, 8, 16, 32, 64, 128]
hs = [0.1, 0.3, 0.5, 0.7, 0.9, 666.]
integrators = ['ev', 'emm', 'ddpm', 'em']
schedulers = ([('molchan', h_) for h_ in hs] + [('riemann', h_) for h_ in hs]
              + [('riemann_x_lin', 0.9), ('riemann_x_geo', 0.9)]
              + [('lin', 0.5), ('cos', 0.5), ('geo', 0.5)])

# Load
data = np.load('./checkerboard/results/errs_samples.npz')
errs_all, hists, hists_off, lim = data['errs'], data['hists'], data['hists_off'], data['lim']

# Euler--Maruyama uses left points for the conventional schedulers, and mid points for the fBM kernels
errs = np.concatenate([errs_all[:1],
                       np.concatenate([errs_all[1:2, :-3], errs_all[3:, -3:]], axis=1),
                       errs_all[2:3]], axis=0)

# Dot plots
titles = ['Euler--Volterra', 'Euler--Maruyama', 'DDPM']
labels = ([f'Molchan $H = {h_}$' for h_ in hs[:-1]] + [r'Molchan $\widehat{H}$']
          + [f'Riemann $H = {h_}$' for h_ in hs[:-1]] + [r'Riemann $\widehat{H}$']
          + [r'Riemann $\times$ Linear', r'Riemann $\times$ Geometric']
          + ['Linear', 'Cosine', 'Geometric'])
markers = [dict(marker='^', markerfacecolor='1.'), dict(marker='v', markerfacecolor='0.8'),
           dict(marker='o', markerfacecolor='0.6'), dict(marker='D', markerfacecolor='0.4'),
           dict(marker='p', markerfacecolor='0.2'), dict(marker='s', markerfacecolor='0.')]
rows = np.arange(len(schedulers))[::-1]


def plot_row(ax, row, errs_row, upper):
    """The errors of one scheduler for all N.
    """
    ax.plot(np.minimum(errs_row, upper), np.full(len(nstepss), row), color='0.6', linewidth=1.5)
    for err, marker in zip(errs_row, markers):
        ax.plot(err, row, linestyle='none', markersize=9, markeredgecolor='black', markeredgewidth=1.2,
                clip_on=False, **marker)


def dot_plot(errs_, xlims, xlabel, filename):
    fig, axes = plt.subplots(nrows=1, ncols=3, sharex=True, sharey=True, figsize=(17, 10))
    for col, title in enumerate(titles):
        axes[col].axvline(errs_[col].min(), color='black', linestyle=':', linewidth=1.5)
        axes[col].axhline(10.5, color='black', linewidth=0.8)
        axes[col].axhline(4.5, color='black', linewidth=0.8)
        axes[col].axhline(2.5, color='black', linewidth=0.8)
        for row, errs_row in zip(rows, errs_[col]):
            plot_row(axes[col], row, errs_row, xlims[1])
        axes[col].set_xscale('log')
        axes[col].grid(linestyle='--', alpha=0.3, which='major')
        axes[col].set_title(title)
        axes[col].set_xlabel(xlabel)
    axes[0].set_xlim(*xlims)
    axes[0].set_ylim(-0.6, len(schedulers) - 0.4)
    axes[0].set_yticks(rows, labels=labels)

    handles = [Line2D([], [], linestyle='none', markersize=9, markeredgecolor='black', markeredgewidth=1.2,
                      label=f'$N = {nsteps_}$', **marker) for nsteps_, marker in zip(nstepss, markers)]
    handles.append(Line2D([], [], linestyle=':', linewidth=1.5, color='black', label='Best'))
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False, columnspacing=0.8,
               handlelength=1.4, handletextpad=0.3)
    plt.tight_layout(pad=.1, rect=(0., 0., 1., 0.94))
    plt.savefig(filename, transparent=True)


dot_plot(errs[:, :, :, 0], (1e-2, 1.5), 'Pairwise SWD', 'checkerboard_swd_pair_proj.pdf')
dot_plot(errs[:, :, :, 1], (1e-2, 1.5), 'Full SWD', 'checkerboard_swd_full_proj.pdf')
dot_plot(errs[:, :, :, 2], (1e-2, 1.5), 'Pairwise counting error', 'checkerboard_count_pair_proj.pdf')

# Showcase
integrator, nsteps = 'ev', 4
showcases = [('molchan', 0.9), ('riemann', 666.), ('lin', 0.5), ('cos', 0.5), ('geo', 0.5)]
showcase_titles = ['Molchan $H = 0.9$', r'Riemann $\widehat{H}$', 'Linear', 'Cosine', 'Geometric']
edges = np.linspace(-lim, lim, hists.shape[-1] + 1)
borders = np.linspace(-half_width, half_width, 5)

fig, axes = plt.subplots(nrows=2, ncols=len(showcases), sharex=True, sharey=True, figsize=(17, 7.2))
for col, (showcase, title) in enumerate(zip(showcases, showcase_titles)):
    ids = integrators.index(integrator), schedulers.index(showcase), nstepss.index(nsteps)
    for row, (hist, borders_, vmax) in enumerate([(hists[ids], borders, 1 / half_width ** 2),
                                                  (hists_off[ids], borders[[0, -1]], 0.5 / half_width ** 2)]):
        density = hist / (hist.sum() * (edges[1] - edges[0]) ** 2)
        axes[row, col].pcolormesh(edges, edges, density.T, cmap='Greys', vmin=0., vmax=vmax, rasterized=True)
        axes[row, col].vlines(borders_, -half_width, half_width, colors='black', linewidths=0.8)
        axes[row, col].hlines(borders_, -half_width, half_width, colors='black', linewidths=0.8)
        axes[row, col].set_aspect('equal', anchor='S')
        axes[row, col].set_frame_on(False)
    axes[0, col].set_title(title)
axes[0, 0].set_ylabel('In-checkerboard')
axes[1, 0].set_ylabel('Off-checkerboard')
axes[0, 0].set_xticks([])
axes[0, 0].set_yticks([])
plt.tight_layout(pad=.1)
plt.savefig('checkerboard_showcase_proj.pdf', transparent=True)
plt.show()
