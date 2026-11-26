"""
Plot Figure xx
"""
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from functools import partial
from vdiff.base import euler_volterra, molchan_variance
from vdiff.syn_models import make_gm_denoising
from vdiff.tools import gm_mean_cov, fwd_gm_path_law, bures, logpdf_mvn

jax.config.update('jax_enable_x64', True)

plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'text.latex.preamble': r'\usepackage{amsmath,amsfonts}',
    'font.size': 21})

T = 4.
n, d = 4, 2
hs = [0.1, 0.3, 0.5, 0.7, 0.9]

key = jax.random.PRNGKey(0)
key_gm, key_sampling = jax.random.split(key, 2)

ws = jnp.ones(n) / n
ms = jnp.array([[3., 3.], [3., -3.], [-3., -3.], [-3., 3.]])
eigvals = jnp.ones((n, d))
eigvecs = jnp.tile(jnp.eye(d), (n, 1, 1))
_, vscore = make_gm_denoising(ws, ms, eigvals, eigvecs, 0., 1., jnp.array([0., T]))


def sample_fwd(key_, nsamples, variance):
    key_c, key_g = jax.random.split(key_)
    cs = jax.random.categorical(key_c, jnp.log(ws), shape=(nsamples,))
    gs = jax.random.normal(key_g, (nsamples, d))
    return ms[cs] + jnp.einsum('nij,nj->ni', eigvecs[cs], (eigvals[cs] + variance) ** 0.5 * gs)


@partial(jax.vmap, in_axes=[0, None])
@partial(jax.vmap, in_axes=[0, None])
def pdfs_target(x, variance):
    return jnp.exp(jax.scipy.special.logsumexp(
        jax.vmap(logpdf_mvn, in_axes=[None, 0, 0, 0])(x, ms, eigvals + variance, eigvecs), b=ws))


nsteps = 1024
ts = jnp.linspace(0., T, nsteps + 1)
key_init, key_noise = jax.random.split(key_sampling)


def sim_paths(h_):
    init = jnp.zeros(d)
    vmodel = (lambda t, u: molchan_variance(t, u, h_), T ** (2 * h_))
    ys_, zs_ = euler_volterra(key_noise, init, ts, vscore, vmodel)
    return jnp.concatenate([init[None, :], ys_], axis=0), jnp.concatenate([init[None, :], zs_], axis=0)


# plot
grids = jnp.linspace(-6., 6., 200)
meshes = jnp.meshgrid(grids, grids)
pdfs_target = pdfs_target(jnp.dstack(meshes), 0.)

fig, axes = plt.subplots(nrows=1, ncols=len(hs), sharex=True, sharey=True, figsize=(17, 4))
for col, h in enumerate(hs):
    ys, zs = sim_paths(h)
    axes[col].contourf(*meshes, pdfs_target, levels=5, cmap='Greys', vmin=0., vmax=1.96 * pdfs_target.max())
    if h < 0.5:
        line_y, = axes[col].plot(ys[:, 0], ys[:, 1], linewidth=1, c='black')
        line_z, = axes[col].plot(zs[:, 0], zs[:, 1], linewidth=1, c='grey')
    else:
        line_z, = axes[col].plot(zs[:, 0], zs[:, 1], linewidth=1, c='grey')
        line_y, = axes[col].plot(ys[:, 0], ys[:, 1], linewidth=1, c='black')
    axes[col].scatter(ys[[0, -1], 0], ys[[0, -1], 1], s=80, marker='x', c='tab:red', linewidths=2, alpha=.7, zorder=3)
    axes[col].set_title(f'$H={h}$')
    axes[col].grid(linestyle='--', alpha=0.3, which='both')
axes[0].set_xticks([-3, 0, 3])
axes[0].set_yticks([-3, 0, 3])
axes[-1].legend([line_y, line_z], [r'$Y_\tau$', r'$Z_\tau$'], loc='upper left')
plt.tight_layout(pad=.1)
plt.savefig(f'path_samples.pdf', transparent=True)
plt.show()
