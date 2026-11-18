r"""
plot {(H, T): T^{2H} <= T', H \in(0, 1), T > 0, T' > 0}.
"""
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

jax.config.update('jax_enable_x64', True)

plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'text.latex.preamble': r'\usepackage{amsmath,amsfonts}',
    'font.size': 21})

tps = [0.5, 1., 2., 3.]

hs = jnp.linspace(1e-3, 1., 500)
ts = jnp.linspace(0., 3., 500)
meshes_plot = jnp.meshgrid(hs, ts)
vs = meshes_plot[1] ** (2 * meshes_plot[0])

fig, axes = plt.subplots(nrows=1, ncols=len(tps), sharex=True, sharey=True, figsize=(16, 4))
for col, tp in enumerate(tps):
    axes[col].contourf(*meshes_plot, vs, levels=[0., tp], colors='grey', alpha=.7)
    axes[col].contour(*meshes_plot, vs, levels=[tp], linewidths=1.5, colors='black')
    axes[col].vlines(0.5, 0., tp, linestyles='--', linewidth=1.5, colors='black')
    axes[col].scatter(0.5, tp, s=60, c='white', edgecolors='black', linewidths=1.5, zorder=2, clip_on=False,
                      label=r"$(H, T) = (1 / 2, T')$")
    axes[col].set_title(f"$T' = {tp}$")
    axes[col].grid(linestyle='--', alpha=0.3, which='both')
    axes[col].set_xlabel(r'$H$')
axes[0].set_xlim(0., 1.)
axes[0].set_xticks([0., 0.5, 1.], labels=[r'$0$', r'$1 / 2$', r'$1$'])
axes[0].set_ylabel(r'$T$')
axes[0].legend(loc='upper left', fontsize=19)
plt.tight_layout(pad=.1)
plt.savefig('feasible_region.pdf', transparent=True)
plt.show()
