import math
import mpmath
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
from scipy.special import hyp1f1
from vdiff.base import fbm_cov
from vdiff.quad import tanh_sinh
from vdiff.tools import hyp2f2, fwd_gm_path_law

jax.config.update('jax_enable_x64', True)
jax.config.update('jax_platforms', 'cpu')


def test_tanh_sinh():
    a, b = 0.5, 2.
    ws, xs = tanh_sinh(a, b)
    npt.assert_allclose(jnp.sum(ws), b - a, rtol=1e-12)
    npt.assert_allclose(jnp.sum(ws * jnp.exp(xs)), math.exp(b) - math.exp(a), rtol=1e-12)

    # singularity at the end points
    ws, xs = tanh_sinh(0., b)
    for h in [0.1, 0.3, 0.7, 0.9]:
        npt.assert_allclose(jnp.sum(ws * xs ** (2 * h - 1)), b ** (2 * h) / (2 * h), rtol=1e-12)

    @jax.jit
    @jax.vmap
    def integrate(b_):
        ws_, xs_ = tanh_sinh(0., b_)
        return jnp.sum(ws_ * xs_ ** 2)

    bs = jnp.linspace(0.5, 2., 4)
    npt.assert_allclose(integrate(bs), bs ** 3 / 3, rtol=1e-12)


def test_hyp2f2():
    zs = np.array([0., 0.5, 2., 8., 16.])

    for h in [0.1, 0.3, 0.5, 0.7, 0.9]:
        a1, a2, b1, b2 = 1., 2 * h + 1, h + 1.5, 2 * h + 2
        true_vals = np.zeros(zs.shape[0])
        for i in range(zs.shape[0]):
            true_vals[i] = mpmath.hyp2f2(a1, a2, b1, b2, zs[i])

        npt.assert_allclose(hyp2f2(a1, a2, b1, b2, zs), true_vals, rtol=1e-12)
        npt.assert_allclose(hyp2f2(a1, a2, b1, a2, zs), hyp1f1(a1, b1, zs), rtol=1e-12)


def test_fwd_gm_path_law():
    n, d, nsteps = 3, 2, 8
    h, q = 0.3, 1.3
    ts = jnp.linspace(0., 1., nsteps + 1)

    key = jax.random.PRNGKey(666)
    key_ws, key_ms, key_eigvals, key_eigvecs = jax.random.split(key, 4)
    ws0 = jax.random.dirichlet(key_ws, jnp.ones(n))
    ms0 = jax.random.normal(key_ms, (n, d))
    eigvals0 = jax.random.uniform(key_eigvals, (n, d), minval=0.1, maxval=0.5)
    eigvecs0, _ = jnp.linalg.qr(jax.random.normal(key_eigvecs, (n, d, d)))

    ws, ms, eigvals, eigvecs = fwd_gm_path_law(ws0, ms0, eigvals0, eigvecs0, ts, h, q)

    covs0 = jnp.einsum('nij,nj,nkj->nik', eigvecs0, eigvals0, eigvecs0)
    covs = jnp.einsum('nij,nj,nkj->nik', eigvecs, eigvals, eigvecs)
    true_covs = (jax.vmap(jnp.kron, in_axes=[None, 0])(jnp.ones((nsteps + 1, nsteps + 1)), covs0)
                 + jnp.kron(fbm_cov(ts[:, None], ts[None, :], h, q), jnp.eye(d)))

    npt.assert_array_equal(ws, ws0)
    npt.assert_array_equal(ms.reshape(n, nsteps + 1, d), jnp.broadcast_to(ms0[:, None, :], (n, nsteps + 1, d)))
    npt.assert_allclose(covs, true_covs, atol=1e-12)
    npt.assert_allclose(jnp.einsum('nij,nkj->nik', eigvecs, eigvecs),
                        jnp.broadcast_to(jnp.eye(d * (nsteps + 1)), covs.shape), atol=1e-12)
