import math
import pytest
import jax
import jax.numpy as jnp
import numpy.testing as npt
from scipy.integrate import quad
from vdiff.schedulers import (make_linear, make_cosine, make_geometric, make_molchan_golosov, make_riemann_liouville,
                              make_riemann_x_lin, make_riemann_x_geo)

jax.config.update('jax_enable_x64', True)
jax.config.update('jax_platforms', 'cpu')

ref_variance = 16.
hs = [0.1, 0.3, 0.5, 0.7, 0.9]
schedulers = ['lin', 'cos', 'geo', 'molchan', 'riemann', 'riemann_x_lin', 'riemann_x_geo']


def make_vmodel(scheduler, h, T):
    if scheduler == 'lin':
        return make_linear(ref_variance, T=T)
    elif scheduler == 'cos':
        return make_cosine(ref_variance, T=T)
    elif scheduler == 'geo':
        return make_geometric(ref_variance, T=T)
    elif scheduler == 'molchan':
        return make_molchan_golosov(ref_variance, h, T)
    elif scheduler == 'riemann':
        return make_riemann_liouville(ref_variance, h, T)
    elif scheduler == 'riemann_x_lin':
        return make_riemann_x_lin(ref_variance, h, T=T)
    else:
        return make_riemann_x_geo(ref_variance, h, T=T)


def true_varphi(theta, t, s, h):
    r"""paper \varphi(t, s) = \Theta(t) K(t, s) - \int_s^t K(u, s) d\Theta(u) with the Riemann--Liouville K.
    """
    dtheta = jax.jit(jax.grad(theta))
    integral, _ = quad(lambda x: dtheta(s + x), 0., t - s, weight='alg', wvar=(h - 0.5, 0.), epsabs=0., epsrel=1e-12)
    return (theta(t) * (t - s) ** (h - 0.5) - integral) / math.gamma(h + 0.5)


@pytest.mark.parametrize('scheduler', schedulers)
@pytest.mark.parametrize('h', [0.3, 0.7])
def test_ref_variance(scheduler, h):
    for T in [1., 2.5]:
        vmodel = make_vmodel(scheduler, h, T)
        npt.assert_array_equal(vmodel.v0, ref_variance)
        npt.assert_allclose(vmodel.kernel_variance(T, T), ref_variance, rtol=1e-10)


@pytest.mark.parametrize('scheduler', schedulers)
@pytest.mark.parametrize('h', [0.3, 0.7])
def test_kernel_variance(scheduler, h):
    vmodel = make_vmodel(scheduler, h, 1.)
    kernel = jax.jit(vmodel.kernel)

    for t, u, s in [(1., 0.6, 0.), (1., 0.6, 0.2), (1., 1., 0.7), (0.5, 0.5, 0.), (0.5, 0.5, 0.4)]:
        variance, _ = quad(lambda z: kernel(t, z) ** 2, s, u, epsabs=0., epsrel=1e-10, limit=500)
        npt.assert_allclose(vmodel.kernel_variance_inc(t, u, s), variance, rtol=1e-8)
        npt.assert_allclose(vmodel.kernel_variance(t, u) - vmodel.kernel_variance(t, s), variance, rtol=1e-8)

    npt.assert_array_equal(kernel(0.5, 0.7), 0.)


def test_make_linear():
    offset, slope, T = 0.1, 19.9, 2.
    vmodel = make_linear(ref_variance, offset, slope, T)

    ts = jnp.linspace(0., T, 11)
    vs = vmodel.v0 - jax.vmap(vmodel.kernel_variance, in_axes=[None, 0])(T, T - ts)
    true_vs = ref_variance * (offset * ts + 0.5 * slope * ts ** 2) / (offset * T + 0.5 * slope * T ** 2)
    npt.assert_allclose(vs, true_vs, rtol=1e-10, atol=1e-12)


def test_make_cosine():
    offset, T = 0.008, 2.
    vmodel = make_cosine(ref_variance, offset, T)
    theta0 = offset / (1 + offset) * math.pi / 2
    thetaT = math.acos(math.cos(theta0) / (1 + ref_variance) ** 0.5)

    ts = jnp.linspace(0., T, 11)
    vs = vmodel.v0 - jax.vmap(vmodel.kernel_variance, in_axes=[None, 0])(T, T - ts)
    true_vs = (math.cos(theta0) / jnp.cos(theta0 + (thetaT - theta0) * ts / T)) ** 2 - 1
    npt.assert_allclose(vs, true_vs, rtol=1e-10, atol=1e-12)


def test_make_geometric():
    iota_min, T = 0.01, 2.
    vmodel = make_geometric(ref_variance, iota_min, T)
    iota_max = (ref_variance + iota_min ** 2) ** 0.5

    ts = jnp.linspace(0., T, 11)
    vs = vmodel.v0 - jax.vmap(vmodel.kernel_variance, in_axes=[None, 0])(T, T - ts)
    true_vs = iota_min ** 2 * ((iota_max / iota_min) ** (2 * ts / T) - 1)
    npt.assert_allclose(vs, true_vs, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize('h', hs)
def test_make_molchan_golosov(h):
    T = 2.
    vmodel = make_molchan_golosov(ref_variance, h, T)

    ts = jnp.linspace(0.2, T, 10)
    variances = jax.vmap(lambda t: vmodel.kernel_variance(t, t))(ts)
    npt.assert_allclose(variances, ref_variance * (ts / T) ** (2 * h), rtol=1e-10)

    if h == 0.5:
        npt.assert_allclose(jax.vmap(vmodel.kernel, in_axes=[None, 0])(T, ts), (ref_variance / T) ** 0.5)


@pytest.mark.parametrize('h', hs)
def test_make_riemann_liouville(h):
    T = 2.
    vmodel = make_riemann_liouville(ref_variance, h, T)

    ts = jnp.linspace(0.2, T, 10)
    variances = jax.vmap(lambda t: vmodel.kernel_variance(t, t))(ts)
    npt.assert_allclose(variances, ref_variance * (ts / T) ** (2 * h), rtol=1e-10)

    if h == 0.5:
        npt.assert_allclose(jax.vmap(vmodel.kernel, in_axes=[None, 0])(T, ts), (ref_variance / T) ** 0.5)


@pytest.mark.parametrize('h', hs)
def test_make_riemann_x_lin(h):
    offset, slope, T = 0.1, 19.9, 2.
    vmodel = make_riemann_x_lin(ref_variance, h, offset, slope, T)
    pairs = [(T, 0.5), (T, 1.9), (1.2, 0.3), (0.7, 0.6)]

    def theta(u):
        return (offset + slope * (T - u)) ** 0.5

    for t, s in pairs:
        npt.assert_allclose(vmodel.kernel(t, s) / vmodel.kernel(T, 0.),
                            true_varphi(theta, t, s, h) / true_varphi(theta, T, 0., h), rtol=1e-9)

    if h == 0.5:
        linear = make_linear(ref_variance, offset, slope, T)
        for t, s in pairs:
            npt.assert_allclose(vmodel.kernel(t, s), linear.kernel(t, s), rtol=1e-10)
            npt.assert_allclose(vmodel.kernel_variance(t, s), linear.kernel_variance(t, s), rtol=1e-10)

    vmodel = make_riemann_x_lin(ref_variance, h, 0., slope, T)
    ts = jnp.linspace(0., T, 11)
    vs = vmodel.v0 - jax.vmap(vmodel.kernel_variance, in_axes=[None, 0])(T, ts)
    npt.assert_allclose(vs, ref_variance * (1 - ts / T) ** (2 * h + 1), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize('h', hs)
def test_make_riemann_x_geo(h):
    iota_min, T = 0.01, 2.
    vmodel = make_riemann_x_geo(ref_variance, h, iota_min, T)
    rate = math.log((ref_variance + iota_min ** 2) ** 0.5 / iota_min) / T
    pairs = [(T, 0.5), (T, 1.9), (1.2, 0.3), (0.7, 0.6)]

    def theta(u):
        return jnp.exp(rate * (T - u))

    for t, s in pairs:
        npt.assert_allclose(vmodel.kernel(t, s) / vmodel.kernel(T, 0.),
                            true_varphi(theta, t, s, h) / true_varphi(theta, T, 0., h), rtol=1e-9)

    if h == 0.5:
        geometric = make_geometric(ref_variance, iota_min, T)
        for t, s in pairs:
            npt.assert_allclose(vmodel.kernel(t, s), geometric.kernel(t, s), rtol=1e-10)
            npt.assert_allclose(vmodel.kernel_variance(t, s), geometric.kernel_variance(t, s), rtol=1e-10)
