"""
Cleveland dot plots of the sliced Wasserstein and TV counting errors, and a showcase of the samples.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'text.latex.preamble': r'\usepackage{amsmath,amsfonts}',
    'font.size': 21})

path = './checkerboard/results/'
half_width = 3 ** 0.5
nstepss = [4, 8, 16, 32, 64, 128]
hs = [0.1, 0.3, 0.7, 0.9, 666.]
hs_x = [0.3, 0.7, 0.9]
integrators = ['ev', 'emm', 'ddpm']
schedulers = ([('molchan', h_) for h_ in hs] + [('riemann', h_) for h_ in hs]
              + [('riemann_x_lin', h_) for h_ in hs_x] + [('riemann_x_geo', h_) for h_ in hs_x]
              + [('lin', 0.5), ('cos', 0.5), ('geo', 0.5)])


def err_file(integrator_, nsteps_, scheduler_, h_):
    is_left = integrator_ == 'emm' and scheduler_ in ['lin', 'cos', 'geo']
    return path + f'errs-{"em" if is_left else integrator_}-{nsteps_}-{scheduler_}-{h_}-16.0-common_ref.npz'


# Load
errs = np.zeros((len(integrators), len(schedulers), len(nstepss), 3))
for i, integrator in enumerate(integrators):
    for j, (scheduler, h) in enumerate(schedulers):
        for k, nsteps in enumerate(nstepss):
            errs[i, j, k] = np.load(err_file(integrator, nsteps, scheduler, h))['errs']

# Dot plots. Molchan and Riemann of the same H share one row, Molchan above and Riemann below with dashed line
titles = ['Euler--Volterra', 'Euler--Maruyama', 'DDPM']
labels = ([f'Molchan/Riemann $H = {h_}$' for h_ in hs[:-1]] + [r'Molchan/Riemann $\widehat{H}$']
          + [f'Riemann (lin) $H = {h_}$' for h_ in hs_x] + [f'Riemann (geo) $H = {h_}$' for h_ in hs_x]
          + ['Linear', 'Cosine', 'Geometric'])
markers = [dict(marker='^', markerfacecolor='1.'), dict(marker='v', markerfacecolor='0.8'),
           dict(marker='o', markerfacecolor='0.6'), dict(marker='D', markerfacecolor='0.4'),
           dict(marker='p', markerfacecolor='0.2'), dict(marker='s', markerfacecolor='0.')]
ticks = np.arange(len(labels))[::-1]
rows = np.concatenate([ticks[:len(hs)] + 0.175, ticks[:len(hs)] - 0.175, ticks[len(hs):]], axis=0)
linestyles = ['-'] * len(hs) + ['--'] * len(hs) + ['-'] * (len(labels) - len(hs))


def plot_row(ax, row, errs_row, upper, linestyle):
    """Errors of one scheduler for all N.
    """
    ax.plot(np.minimum(errs_row, upper), np.full(len(nstepss), row), color='black', linewidth=1.5, linestyle=linestyle,
            alpha=.7)
    for err, marker in zip(errs_row, markers):
        ax.plot(err, row, linestyle='none', markersize=9, markeredgecolor='black', markeredgewidth=1.2,
                clip_on=False, **marker)


def dot_plot(errs_, xlims, xlabel, filename):
    fig, axes = plt.subplots(nrows=1, ncols=3, sharex=True, sharey=True, figsize=(17, 10))
    for col, title in enumerate(titles):
        axes[col].axvline(errs_[col].min(), color='black', linestyle=':', linewidth=1.5)
        axes[col].axhline(8.5, color='black', linewidth=0.8)
        axes[col].axhline(5.5, color='black', linewidth=0.8)
        axes[col].axhline(2.5, color='black', linewidth=0.8)
        for row, errs_row, linestyle in zip(rows, errs_[col], linestyles):
            plot_row(axes[col], row, errs_row, xlims[1], linestyle)
        axes[col].set_xscale('log')
        axes[col].grid(linestyle='--', alpha=0.3, which='major')
        axes[col].set_title(title)
        axes[col].set_xlabel(xlabel)
    axes[0].set_xlim(*xlims)
    axes[0].set_ylim(-0.6, len(labels) - 0.4)
    axes[0].set_yticks(ticks, labels=labels)

    handles = [Line2D([], [], linestyle='none', markersize=9, markeredgecolor='black', markeredgewidth=1.2,
                      label=f'$N = {nsteps_}$', **marker) for nsteps_, marker in zip(nstepss, markers)]
    handles.append(Line2D([], [], linestyle='-', linewidth=1.5, color='0.6', label='Molchan'))
    handles.append(Line2D([], [], linestyle='--', linewidth=1.5, color='0.6', label='Riemann'))
    handles.append(Line2D([], [], linestyle=':', linewidth=1.5, color='black', label='Best'))
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False, columnspacing=0.8,
               handlelength=1.4, handletextpad=0.3, borderpad=0., borderaxespad=0.1)
    plt.tight_layout(pad=.1, rect=(0., 0., 1., 0.965))
    plt.savefig(filename, transparent=True)


dot_plot(errs[:, :, :, 0], (1e-2, 1.5), 'SWD (pairwise)', 'checkerboard_swd_pair_proj.pdf')
dot_plot(errs[:, :, :, 1], (1e-2, 1.5), 'SWD (full)', 'checkerboard_swd_full_proj.pdf')
dot_plot(errs[:, :, :, 2], (4e-2, 1.5), 'Pairwise TV error', 'checkerboard_tv_pair_proj.pdf')

# Showcase
integrator, nsteps = 'ev', 32
showcases = [('molchan', 0.9), ('riemann_x_lin', 0.9), ('riemann_x_geo', 0.9), ('lin', 0.5), ('cos', 0.5), ('geo', 0.5)]
showcase_titles = ['Molchan $H = 0.9$', 'Riemann (lin) $H = 0.9$', 'Riemann (geo) $H = 0.9$',
                   'Linear', 'Cosine', 'Geometric']
borders = np.linspace(-half_width, half_width, 5)

fig, axes = plt.subplots(nrows=2, ncols=len(showcases), sharex=True, sharey=True, figsize=(20.4, 7.2))
for col, (showcase, title) in enumerate(zip(showcases, showcase_titles)):
    data = np.load(err_file(integrator, nsteps, *showcase))
    edges = np.linspace(-data['lim'], data['lim'], data['hist'].shape[0] + 1)
    for row, (hist, borders_, vmax) in enumerate([(data['hist'], borders, 1 / half_width ** 2),
                                                  (data['hist_off'], borders[[0, -1]], 0.5 / half_width ** 2)]):
        density = hist / (hist.sum() * (edges[1] - edges[0]) ** 2)
        axes[row, col].pcolormesh(edges, edges, density.T, cmap='Greys', vmin=0., vmax=vmax, rasterized=True)
        axes[row, col].vlines(borders_, -half_width, half_width, colors='black', linewidths=0.8)
        axes[row, col].hlines(borders_, -half_width, half_width, colors='black', linewidths=0.8)
        axes[row, col].set_aspect('equal', anchor='S')
        axes[row, col].set_frame_on(False)
    axes[0, col].set_title(title, fontsize='medium')
axes[0, 0].set_ylabel('In-checkerboard dimensions')
axes[1, 0].set_ylabel('Off-checkerboard dimensions')
axes[0, 0].set_xticks([])
axes[0, 0].set_yticks([])
plt.tight_layout(pad=.1)
plt.savefig('checkerboard_showcase_proj.pdf', transparent=True)
plt.show()
