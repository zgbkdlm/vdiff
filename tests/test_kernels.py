import math
import pytest
import jax
import jax.numpy as jnp
import numpy.testing as npt
from scipy.integrate import quad
from vdiff.base import fbm_cov, molchan_golosov, molchan_variance, riemann_liouville, riemann_variance

jax.config.update('jax_enable_x64', True)
jax.config.update('jax_platforms', 'cpu')

q = 1.3
hs = [0.1, 0.3, 0.5, 0.7, 0.9]
ts = [0.5, 1., 2.]


@pytest.mark.parametrize('h', hs)
def test_molchan_golosov(h):
    c_h = 2 * h * math.gamma(1.5 - h) / (math.gamma(h + 0.5) * math.gamma(2 - 2 * h))

    def true_kernel(t_, s_):
        integral, _ = quad(lambda x: (s_ + x) ** (h - 1.5), 0., t_ - s_, weight='alg', wvar=(h - 0.5, 0.),
                           epsabs=0., epsrel=1e-12)
        return q * c_h ** 0.5 * ((t_ * (t_ - s_) / s_) ** (h - 0.5) - (h - 0.5) * s_ ** (0.5 - h) * integral)

    for t in ts:
        for r in [0.1, 0.5, 0.9]:
            npt.assert_allclose(molchan_golosov(t, r * t, h, q), true_kernel(t, r * t), rtol=1e-10)

    npt.assert_array_equal(molchan_golosov(jnp.asarray(1.), jnp.asarray(1.5), h, q), 0.)


@pytest.mark.parametrize('h', hs)
def test_molchan_golosov_cov(h):
    kernel = jax.jit(lambda t_, s_: molchan_golosov(t_, s_, h, q))

    for t, s in [(1., 0.4), (2., 1.5), (0.7, 0.1)]:
        cov, _ = quad(lambda u: kernel(t, u) * kernel(s, u), 0., s, epsabs=0., epsrel=1e-10, limit=500)
        npt.assert_allclose(cov, fbm_cov(t, s, h, q), rtol=1e-8)


@pytest.mark.parametrize('h', hs)
def test_molchan_variance(h):
    kernel = jax.jit(lambda t_, s_: molchan_golosov(t_, s_, h, q))

    for t in ts:
        for r in [0.2, 0.6, 1.]:
            variance, _ = quad(lambda s: kernel(t, s) ** 2, 0., r * t, epsabs=0., epsrel=1e-10, limit=500)
            npt.assert_allclose(molchan_variance(t, r * t, h, q), variance, rtol=1e-8)

        npt.assert_allclose(molchan_variance(t, 0., h, q), 0., atol=1e-12)
        npt.assert_allclose(molchan_variance(t, t, h, q), q ** 2 * t ** (2 * h), rtol=1e-12)


@pytest.mark.parametrize('h', hs)
def test_riemann_variance(h):
    kernel = jax.jit(lambda t_, s_: riemann_liouville(t_, s_, h, q))

    for t in ts:
        for r in [0.2, 0.6, 1.]:
            variance, _ = quad(lambda s: kernel(t, s) ** 2, 0., r * t, epsabs=0., epsrel=1e-10, limit=500)
            npt.assert_allclose(riemann_variance(t, r * t, h, q), variance, rtol=1e-8)

    npt.assert_array_equal(riemann_liouville(jnp.asarray(1.), jnp.asarray(1.5), h, q), 0.)
