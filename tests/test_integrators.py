import pytest
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
from vdiff.base import fbm_cov, euler_volterra, euler_maruyama, ddpm, transform_path
from vdiff.schedulers import make_linear, make_molchan_golosov
from vdiff.syn_models import make_norm_denoising

jax.config.update('jax_enable_x64', True)
jax.config.update('jax_platforms', 'cpu')

# Times
T, nsteps = 1., 64
ts = jnp.linspace(0., T, nsteps + 1)

# Gaussian target
d = 2
m = jnp.array([1., -0.5])
eigvals = jnp.array([0.5, 1.5])
eigvecs, _ = jnp.linalg.qr(jnp.array([[1., 0.5],
                                      [-0.3, 1.]]))
cov = eigvecs @ jnp.diag(eigvals) @ eigvecs.T
_, vscore = make_norm_denoising(m, eigvals, eigvecs, 0., 1., ts)

ref_variance = 1.
nsamples = 100000
keys = jax.random.split(jax.random.PRNGKey(666), nsamples)


def sampling(integrator, vmodel, **kwargs):
    @jax.jit
    @jax.vmap
    def sampler(key_):
        key_init, key_path = jax.random.split(key_)
        init = m + eigvecs @ ((eigvals + ref_variance) ** 0.5 * jax.random.normal(key_init, (d,)))
        return integrator(key_path, init, ts, vscore, vmodel, **kwargs)

    return sampler(keys)


def true_cov_zs(vmodel):
    vs = vmodel.v0 - jax.vmap(vmodel.kernel_variance, in_axes=[None, 0])(T, ts)
    return (jnp.kron(jnp.ones((nsteps + 1, nsteps + 1)), cov)
            + jnp.kron(jnp.minimum(vs[:, None], vs[None, :]), jnp.eye(d)))


def true_cov_ys(h):
    q = (ref_variance / T ** (2 * h)) ** 0.5
    return (jnp.kron(jnp.ones((nsteps + 1, nsteps + 1)), cov)
            + jnp.kron(fbm_cov(T - ts[:, None], T - ts[None, :], h, q), jnp.eye(d)))


def check_mean_cov(xss, true_cov):
    xss = np.asarray(xss).reshape(nsamples, -1)
    npt.assert_allclose(np.mean(xss, axis=0), np.tile(m, nsteps + 1), atol=2e-2)
    npt.assert_allclose(np.cov(xss, rowvar=False), true_cov, atol=5e-2)


@pytest.mark.parametrize('h', [0.3, 0.5, 0.7])
def test_euler_volterra(h):
    vmodel = make_molchan_golosov(ref_variance, h, T)
    yss, zss = sampling(euler_volterra, vmodel)

    check_mean_cov(zss, true_cov_zs(vmodel))
    check_mean_cov(yss, true_cov_ys(h))


@pytest.mark.parametrize('mid_rule', [True, False])
def test_euler_maruyama(mid_rule):
    if mid_rule:
        h = 0.3
        vmodel = make_molchan_golosov(ref_variance, h, T)
        yss, zss = sampling(euler_maruyama, vmodel)

        check_mean_cov(zss, true_cov_zs(vmodel))
        check_mean_cov(yss, true_cov_ys(h))
    else:
        vmodel = make_linear(ref_variance, T=T)
        yss, zss = sampling(euler_maruyama, vmodel, mid_rule=False)

        check_mean_cov(zss, true_cov_zs(vmodel))
        npt.assert_allclose(yss, zss, atol=1e-12)


def test_ddpm():
    h = 0.7
    vmodel = make_molchan_golosov(ref_variance, h, T)
    yss, zss = sampling(ddpm, vmodel)

    check_mean_cov(zss, true_cov_zs(vmodel))
    check_mean_cov(yss, true_cov_ys(h))


def test_transform_path():
    h = 0.3
    vmodel = make_molchan_golosov(ref_variance, h, T)
    vs = jax.vmap(vmodel.kernel_variance_inc, in_axes=[None, 0, 0])(T, ts[1:], ts[:-1])

    @jax.jit
    @jax.vmap
    def sampler(key_):
        key_x0, key_rnds = jax.random.split(key_)
        x0 = m + eigvecs @ (eigvals ** 0.5 * jax.random.normal(key_x0, (d,)))
        incs = vs[:, None] ** 0.5 * jax.random.normal(key_rnds, (nsteps, d))
        zs = x0 + jnp.concatenate([jnp.cumsum(incs[::-1], axis=0)[::-1], jnp.zeros((1, d))], axis=0)
        return transform_path(zs, ts, vmodel), zs

    yss, zss = sampler(keys)

    check_mean_cov(yss, true_cov_ys(h))
    npt.assert_array_equal(yss[:, 0], zss[:, 0])
    npt.assert_allclose(yss[:, -1], zss[:, -1], atol=1e-12)
