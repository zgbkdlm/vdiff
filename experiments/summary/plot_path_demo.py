"""
Plot Figure xx
"""
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from fbm.base import euler_maruyama, euler_molchan
from fbm.syn_models import make_gm_denoising
from fbm.tools import gm_mean_cov, fwd_gm_path_law, bures, logpdf_mvn

jax.config.update('jax_enable_x64', True)

plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'text.latex.preamble': r'\usepackage{amsmath,amsfonts}',
    'font.size': 21})

T = 1.
n, d = 2, 2
hs = [0.1, 0.3, 0.5, 0.7, 0.9]

key = jax.random.PRNGKey(777)
key_gm, key_sampling = jax.random.split(key, 2)

# Two unit Gaussians symmetric around the origin
ws = jnp.array([0.5, 0.5])
ms = jnp.array([[-2., -2.], [2., 2.]])
eigvals = jnp.ones((n, d))
eigvecs = jnp.tile(jnp.eye(d), (n, 1, 1))
_, vscore = make_gm_denoising(ws, ms, eigvals, eigvecs, 0., 1., jnp.array([0., T]))


def sample_fwd(key_, nsamples, variance):
    key_c, key_g = jax.random.split(key_)
    cs = jax.random.categorical(key_c, jnp.log(ws), shape=(nsamples,))
    gs = jax.random.normal(key_g, (nsamples, d))
    return ms[cs] + jnp.einsum('nij,nj->ni', eigvecs[cs], (eigvals[cs] + variance) ** 0.5 * gs)


def pdf_fwd(x, variance):
    return jnp.exp(jax.scipy.special.logsumexp(
        jax.vmap(logpdf_mvn, in_axes=[None, 0, 0, 0])(x, ms, eigvals + variance, eigvecs), b=ws))


# Paths show
nsteps, npaths = 1024, 2
ts = jnp.linspace(0., T, nsteps + 1)
key_init, key_noise = jax.random.split(key_sampling)
keys_noise = jax.random.split(key_noise, npaths)
euler_molchan_jitted = jax.jit(jax.vmap(euler_molchan, in_axes=[0, 0, None, None, None]), static_argnums=(3, 4))


def sim_paths(h_):
    inits = jnp.array([[-0.5, -0.5], [0.5, 0.5]])
    ys, zs = euler_molchan_jitted(keys_noise, inits, ts, h_, vscore)
    return jnp.concatenate([inits[:, None, :], ys], axis=1), jnp.concatenate([inits[:, None, :], zs], axis=1)


# Contour of the target
grids = jnp.linspace(-4.5, 4.5, 200)
meshes_plot = jnp.meshgrid(grids, grids)
pdfs_target = jax.vmap(jax.vmap(pdf_fwd, in_axes=[0, None]), in_axes=[0, None])(jnp.dstack(meshes_plot), 0.)

# White halo for the path drawn on top
halo = [pe.Stroke(linewidth=3, foreground='white'), pe.Normal()]

fig, axes = plt.subplots(nrows=1, ncols=len(hs), sharex=True, sharey=True, figsize=(16, 4))
for col, h in enumerate(hs):
    yss, zss = sim_paths(h)
    axes[col].contour(*meshes_plot, pdfs_target, levels=5, linewidths=1, colors='black', alpha=0.3)
    for i in range(npaths):
        # The smoother one of Y and Z is drawn on top with the halo
        line_z, = axes[col].plot(zss[i, ::4, 0], zss[i, ::4, 1], linewidth=1, c='gray', zorder=2 + (h < 0.5),
                                 path_effects=halo if h < 0.5 else None)
        line_y, = axes[col].plot(yss[i, ::4, 0], yss[i, ::4, 1], linewidth=1, c='black', zorder=2.5,
                                 path_effects=None if h < 0.5 else halo)
    axes[col].scatter(yss[:, 0, 0], yss[:, 0, 1], s=40, c='white', edgecolors='black', linewidths=1.5, zorder=4,
                      label=r'$Y_0$')
    axes[col].scatter(yss[:, -1, 0], yss[:, -1, 1], s=40, c='black', edgecolors='white', zorder=4, label=r'$Y_T$')
    axes[col].set_title(f'$H={h}$')
    axes[col].grid(linestyle='--', alpha=0.3, which='both')
    axes[col].set_xlabel(r'$x_1$')
axes[0].set_ylabel(r'$x_2$')
axes[0].legend(loc='upper left', handlelength=1.)
axes[-1].legend([line_y, line_z], [r'$Y_\tau$', r'$Z_\tau$'], loc='upper left', handlelength=1.)
plt.tight_layout(pad=.1)
plt.savefig(f'path_samples.pdf', transparent=True)
plt.show()