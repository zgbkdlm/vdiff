import pytest
import jax
import jax.numpy as jnp
import numpy.testing as npt
from vdiff.syn_models import make_gm_denoising, make_norm_denoising, make_checkerboard_denoising
from vdiff.tools import sampling_gm, sampling_checkerboard, gm_mean_cov

jax.config.update('jax_enable_x64', True)
jax.config.update('jax_platforms', 'cpu')

# GM
n, d = 3, 2
key_ws, key_ms, key_eigvals, key_eigvecs = jax.random.split(jax.random.PRNGKey(666), 4)
ws = jax.random.dirichlet(key_ws, jnp.ones(n))
ms = 2. * jax.random.normal(key_ms, (n, d))
eigvals = jax.random.uniform(key_eigvals, (n, d), minval=0.1, maxval=0.5)
eigvecs, _ = jnp.linalg.qr(jax.random.normal(key_eigvecs, (n, d, d)))
covs = jnp.einsum('nij,nj,nkj->nik', eigvecs, eigvals, eigvecs)

# Fwd SDE
b = 1.2
ts = jnp.linspace(0.2, 1.2, 5)
x, t, v = jnp.array([0.3, -0.7]), 0.8, 0.5

# Checkerboard
half_width, ncells = 3 ** 0.5, 4
blacks = (jnp.arange(ncells)[:, None] + jnp.arange(ncells)[None, :]) % 2 == 0


def pushfwd(m, cov, a):
    dt = t - ts[0]
    if a == 0.:
        return m, cov + b ** 2 * dt * jnp.eye(d)
    else:
        semigroup = jnp.exp(a * dt)
        return semigroup * m, semigroup ** 2 * cov + b ** 2 / (2 * a) * (semigroup ** 2 - 1) * jnp.eye(d)


def logpdf_norm(x_, m, cov):
    return jax.scipy.stats.multivariate_normal.logpdf(x_, m, cov)


def logpdf_gm(x_, ms_, covs_):
    return jax.scipy.special.logsumexp(jax.vmap(logpdf_norm, in_axes=[None, 0, 0])(x_, ms_, covs_), b=ws)


@pytest.mark.parametrize('a', [-1., 0.])
def test_norm_denoising(a):
    score, vscore = make_norm_denoising(ms[0], eigvals[0], eigvecs[0], a, b, ts)

    npt.assert_allclose(vscore(x, v), jax.grad(logpdf_norm)(x, ms[0], covs[0] + v * jnp.eye(d)), rtol=1e-10)
    npt.assert_allclose(score(x, t), jax.grad(logpdf_norm)(x, *pushfwd(ms[0], covs[0], a)), rtol=1e-10)


@pytest.mark.parametrize('a', [-1., 0.])
def test_gm_denoising(a):
    score, vscore = make_gm_denoising(ws, ms, eigvals, eigvecs, a, b, ts)

    npt.assert_allclose(vscore(x, v), jax.grad(logpdf_gm)(x, ms, covs + v * jnp.eye(d)), rtol=1e-10)
    npt.assert_allclose(score(x, t), jax.grad(logpdf_gm)(x, *jax.vmap(pushfwd, in_axes=[0, 0, None])(ms, covs, a)),
                        rtol=1e-10)

    # One component
    score_one, vscore_one = make_gm_denoising(jnp.ones(1), ms[:1], eigvals[:1], eigvecs[:1], a, b, ts)
    score_norm, vscore_norm = make_norm_denoising(ms[0], eigvals[0], eigvecs[0], a, b, ts)
    npt.assert_allclose(vscore_one(x, v), vscore_norm(x, v), rtol=1e-10)
    npt.assert_allclose(score_one(x, t), score_norm(x, t), rtol=1e-10)

    # Batch
    xs = jax.random.normal(jax.random.PRNGKey(666), (5, d))
    npt.assert_allclose(vscore(xs, v), jax.vmap(vscore, in_axes=[0, None])(xs, v), rtol=1e-10)
    npt.assert_allclose(score(xs, t), jax.vmap(score, in_axes=[0, None])(xs, t), rtol=1e-10)


def test_checkerboard_denoising():
    vscore = make_checkerboard_denoising(half_width, ncells)
    edges = jnp.linspace(-half_width, half_width, ncells + 1)

    def true_logpdf(z_, v_):
        masses = (jax.scipy.stats.norm.cdf((edges[1:] - z_[:, None]) / v_ ** 0.5)
                  - jax.scipy.stats.norm.cdf((edges[:-1] - z_[:, None]) / v_ ** 0.5))
        return jnp.log(masses[0] @ blacks @ masses[1])

    key_zs, key_far = jax.random.split(jax.random.PRNGKey(666))
    zs = jax.random.uniform(key_zs, (20, 2), minval=-1.5 * half_width, maxval=1.5 * half_width)
    for variance in [0.05, 1.]:
        npt.assert_allclose(jax.vmap(vscore, in_axes=[0, None])(zs, variance),
                            jax.vmap(jax.grad(true_logpdf), in_axes=[0, None])(zs, variance), rtol=1e-8)

    # The coordinate pairs are independent
    npt.assert_allclose(vscore(zs[:3].reshape(-1), 1.), jax.vmap(vscore, in_axes=[0, None])(zs[:3], 1.).reshape(-1),
                        rtol=1e-12)

    # Small variances and points far away from the board
    zs_far = 10 * half_width * jax.random.normal(key_far, (100, 2))
    for variance in [1e-6, 1e-2, 1., 100.]:
        projs = zs_far + variance * jax.vmap(vscore, in_axes=[0, None])(zs_far, variance)
        assert jnp.all(jnp.isfinite(projs))
        assert jnp.all(jnp.abs(projs) <= half_width + 1e-5)


def test_sampling_gm():
    keys = jax.random.split(jax.random.PRNGKey(666), 100000)
    xs = jax.vmap(sampling_gm, in_axes=[0, None, None, None, None])(keys, ws, ms, eigvals, eigvecs)
    m, cov = gm_mean_cov(ws, ms, eigvals, eigvecs)

    npt.assert_allclose(jnp.mean(xs, axis=0), m, atol=2e-2)
    npt.assert_allclose(jnp.cov(xs, rowvar=False), cov, atol=5e-2)


def test_sampling_checkerboard():
    keys = jax.random.split(jax.random.PRNGKey(666), 100000)
    xs = jax.vmap(sampling_checkerboard, in_axes=[0, None, None])(keys, 4, half_width)
    pairs = xs.reshape(-1, 2)

    # Black cells only, equally likely
    counts, _, _ = jnp.histogram2d(pairs[:, 0], pairs[:, 1], bins=ncells, range=[[-half_width, half_width]] * 2)
    npt.assert_array_equal(counts[~blacks], 0.)
    npt.assert_allclose(counts[blacks] / pairs.shape[0], 2 / ncells ** 2, atol=5e-3)

    # Mean and covariance, see data_cov in post_run.py
    data_cov = half_width ** 2 * jnp.array([[1 / 3, 1 / 16],
                                            [1 / 16, 1 / 3]])
    npt.assert_allclose(jnp.mean(xs, axis=0), 0., atol=2e-2)
    npt.assert_allclose(jnp.cov(xs, rowvar=False), jnp.kron(jnp.eye(2), data_cov), atol=2e-2)

    # Tweedie's formula with the samples as the data
    vscore = make_checkerboard_denoising(half_width, ncells)
    for z in jnp.array([[0.2, -0.4], [1.5, 1.], [-2.5, 0.3]]):
        post_ws = jax.nn.softmax(-jnp.sum((z - pairs) ** 2, axis=1) / (2 * v))
        npt.assert_allclose(z + v * vscore(z, v), post_ws @ pairs, atol=2e-2)
