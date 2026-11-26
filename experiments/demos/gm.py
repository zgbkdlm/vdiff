"""
Gaussian mixture sanity test.
"""
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from vdiff.base import euler_maruyama, euler_volterra, molchan_golosov, molchan_variance
from vdiff.syn_models import make_gm_denoising
from vdiff.tools import gm_mean_cov, fwd_gm_path_law, bures

jax.config.update('jax_enable_x64', True)

plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'text.latex.preamble': r'\usepackage{amsmath,amsfonts}',
    'font.size': 21})

T = 1.
n, d = 3, 2
hs = [0.1, 0.3, 0.7, 0.9]

key = jax.random.PRNGKey(666)
key_gm, key_paths, key_errs = jax.random.split(key, 3)

# Random GM
key_ws, key_ms, key_eigvals, key_eigvecs = jax.random.split(key_gm, 4)
ws = jax.random.dirichlet(key_ws, jnp.ones(n))
ms = 2. * jax.random.normal(key_ms, (n, d))
eigvals = jax.random.uniform(key_eigvals, (n, d), minval=0.1, maxval=0.5)
eigvecs, _ = jnp.linalg.qr(jax.random.normal(key_eigvecs, (n, d, d)))
_, vscore = make_gm_denoising(ws, ms, eigvals, eigvecs, 0., 1., jnp.array([0., T]))


def sample_fwd(key_, nsamples, variance):
    key_c, key_g = jax.random.split(key_)
    cs = jax.random.categorical(key_c, jnp.log(ws), shape=(nsamples,))
    gs = jax.random.normal(key_g, (nsamples, d))
    return ms[cs] + jnp.einsum('nij,nj->ni', eigvecs[cs], (eigvals[cs] + variance) ** 0.5 * gs)


def make_fbm(h_):
    return (lambda t, u: molchan_variance(t, u, h_), T ** (2 * h_)), lambda t, s: molchan_golosov(t, s, h_)


# Paths show
nsteps, npaths = 1024, 3
ts_ = jnp.linspace(0., T, nsteps + 1)
key_init, key_noise = jax.random.split(key_paths)
keys_noise = jax.random.split(key_noise, npaths)
euler_volterra_jitted = jax.jit(jax.vmap(euler_volterra, in_axes=[0, 0, None, None, None]), static_argnums=(3, 4))
euler_maruyama_jitted = jax.jit(jax.vmap(euler_maruyama, in_axes=[0, 0, None, None, None, None]),
                                static_argnums=(3, 4, 5))


def sim_paths(h_):
    inits = sample_fwd(key_init, npaths, T ** (2 * h_))
    ys, _ = euler_volterra_jitted(keys_noise, inits, ts_, vscore, make_fbm(h_)[0])
    return jnp.concatenate([inits[:, None, :], ys], axis=1)


paths_standard = sim_paths(0.5)

fig, axes = plt.subplots(nrows=1, ncols=len(hs), sharey=True, figsize=(16, 7))
for col, h in enumerate(hs):
    paths = sim_paths(h)
    for i in range(npaths):
        axes[col].plot(ts_, paths_standard[i, :, 0], '--', alpha=0.7)
        axes[col].plot(ts_, paths[i, :, 0], '-')
        axes[col].set_title(f'$h={h}$')
        axes[col].grid(linestyle='--', alpha=0.3, which='both')
    axes[0].set_xlabel(r'$\tau$')
    axes[0].set_ylabel(r'$Y_\tau$')
plt.tight_layout(pad=.1)
plt.savefig('gm_paths.pdf')
plt.show()

# Error (weak)
nstepss = [4, 8, 16, 32, 64]
num_mcs = 100000
key_y0s, key_sims = jax.random.split(key_errs)
keys = jax.random.split(key_sims, num_mcs)

errs = np.zeros((len(hs), len(nstepss), 2))
for i, h in enumerate(hs):
    y0s = sample_fwd(key_y0s, num_mcs, T ** (2 * h))
    vmodel, kernel = make_fbm(h)
    for j, nsteps in enumerate(nstepss):
        ts = jnp.linspace(0., T, nsteps + 1)
        true_law = gm_mean_cov(*fwd_gm_path_law(ws, ms, eigvals, eigvecs, T - ts, h))

        ys_euler_maruyama, _ = euler_maruyama_jitted(keys, y0s, ts, vscore, vmodel, kernel)
        ys_euler_volterra, _ = euler_volterra_jitted(keys, y0s, ts, vscore, vmodel)
        paths_euler_maruyama = jnp.concatenate([y0s, ys_euler_maruyama.reshape(num_mcs, -1)], axis=1)
        paths_euler_volterra = jnp.concatenate([y0s, ys_euler_volterra.reshape(num_mcs, -1)], axis=1)

        approx_law_euler_maruyama = jnp.mean(paths_euler_maruyama, axis=0), jnp.cov(paths_euler_maruyama, rowvar=False)
        approx_law_euler_volterra = jnp.mean(paths_euler_volterra, axis=0), jnp.cov(paths_euler_volterra, rowvar=False)

        error_euler_maruyama = bures(true_law, approx_law_euler_maruyama) / (nsteps + 1) ** 0.5
        error_euler_volterra = bures(true_law, approx_law_euler_volterra) / (nsteps + 1) ** 0.5
        errs[i, j] = error_euler_maruyama, error_euler_volterra

fig, axes = plt.subplots(nrows=1, ncols=len(hs), sharey=True, figsize=(16, 5))
for col, h in enumerate(hs):
    axes[col].plot(nstepss, errs[col, :, 0], marker='o', label='Euler--Maruyama')
    axes[col].plot(nstepss, errs[col, :, 1], marker='s', label='Euler--Volterra')
    axes[col].set_xscale('log', base=2)
    axes[col].set_yscale('log')
    axes[col].set_title(f'$h={h}$')
for ax in axes:
    ax.grid(linestyle='--', alpha=0.3, which='both')
axes[0].set_xlabel('nsteps')
axes[0].set_ylabel('Bures distance')
axes[0].legend()
plt.tight_layout(pad=.1)
plt.savefig('gm_errors.pdf', transparent=True)
plt.show()
