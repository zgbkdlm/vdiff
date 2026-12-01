"""
Visual comparison of noise schedulers by their g_t and v_tau.
"""
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from vdiff.schedulers import make_linear, make_cosine, make_geometric, make_molchan_golosov

jax.config.update('jax_enable_x64', True)
jax.config.update('jax_platforms', 'cpu')

plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'text.latex.preamble': r'\usepackage{amsmath,amsfonts}',
    'font.size': 21})

T = 1.
ref_var = 1.
hs = [0.1, 0.3, 0.5, 0.7, 0.9]

ts = jnp.linspace(1e-5, T - 1e-5, 500)
taus = jnp.linspace(0., T, 256)

schedulers = ([make_linear(ref_var, T=T), make_cosine(ref_var, T=T), make_geometric(ref_var, T=T)]
              + [make_molchan_golosov(ref_var, h_, T) for h_ in hs])
labels = ['Linear', 'Cosine', 'Geometric'] + [f'Molchan $H = {h_}$' for h_ in hs]
styles = [dict(color='black', linestyle='--'),
          dict(color='black', linestyle='-.'),
          dict(color='black', linestyle=':'),
          dict(color='0.5', marker='^', markerfacecolor='1.', markevery=(10, 50)),
          dict(color='0.5', marker='v', markerfacecolor='0.75', markevery=(30, 50)),
          dict(color='0.5', marker='o', markerfacecolor='0.5', markevery=(50, 50)),
          dict(color='0.5', marker='D', markerfacecolor='0.25', markevery=(70, 50)),
          dict(color='0.5', marker='s', markerfacecolor='0.', markevery=(90, 50))]

fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(16, 6))
for (kernel, kernel_variance), label, style in zip(schedulers, labels, styles):
    gs = jax.vmap(lambda t: kernel(T, T - t))(ts)
    vs = ref_var - jax.vmap(lambda tau: kernel_variance(T, tau))(taus)
    axes[0].plot(ts, gs, linewidth=2.5, markersize=9, markeredgecolor='black', label=label, **style)
    axes[1].plot(taus, vs, linewidth=2.5, markersize=9, markeredgecolor='black', **style)
axes[0].set_yscale('log')
axes[0].set_xlabel('$t$')
axes[0].set_ylabel('$g_t$')
axes[1].set_xlabel(r'$\tau$')
axes[1].set_ylabel(r'$v_\tau$')
for ax in axes:
    ax.grid(linestyle='--', alpha=0.3, which='both')
axes[0].legend(loc='lower right', ncol=2, fontsize=17)
plt.tight_layout(pad=.1)
plt.savefig('schedulers-vis.pdf', transparent=True)
plt.show()
