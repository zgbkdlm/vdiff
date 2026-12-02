import jax
import jax.numpy as jnp
import numpy as np
import math
from typing import Callable
from scipy.optimize import minimize_scalar
from vdiff.quad import tanh_sinh
from vdiff.tools import leading_concat
from vdiff.typings import FloatScalar, IntScalar, JFloat, JArray, JKey
from typing import NamedTuple, Optional


class VolterraModel(NamedTuple):
    r"""Abstract of Volterra models.

    v_0: \int^T K(T, s)^2 ds
    kernel: K
    kernel_variance: V(t, u) = \int_0^u K(t, s)^2 ds
    kernel_variance_inc: VV(t, u, s) = \int_s^u K(t, z)^2 dz = V(t, u) - V(t, s). This is needed when it is easier to
    approx \int_s^u K(t, z)^2 dz.
    """
    v0: FloatScalar
    kernel: Optional[Callable] = None
    kernel_variance: Optional[Callable] = None
    kernel_variance_inc: Optional[Callable] = None


def fbm_cov(t: FloatScalar, s: FloatScalar, h: float, q: float = 1.):
    """Standard fBM cov function.
    """
    p = 2 * h
    return 0.5 * q ** 2 * (t ** p + s ** p - jnp.abs(t - s) ** p)


def molchan_golosov(t: FloatScalar, s: FloatScalar, h: float, q: float = 1.) -> JFloat:
    """The Molchan--Golosov kernel.

    with x = 1 - s / t and I_x(a, b) the regularised incomplete beta function:

        H < 1/2  K = sqrt(c_H) (t (t-s) / s)^{H-1/2} + H / sqrt(c_H) s^{H-1/2} I_x(H + 1/2, 1 - 2H),
        H = 1/2  K = 1,
        H > 1/2  K = sqrt(c_H) / 2 (t (t-s) / s)^{H-1/2} + H / sqrt(c_H) s^{H-1/2} I_x(H - 1/2, 2 - 2H).

    better than implement the gauss hyper F stuff.

    Parameters
    ----------
    t : FloatScalar
        0 < s <= t.
    s : FloatScalar
        0 < s <= t.
    h : float, non-jitable, (0, 1).
        Hurst
    q : float > 0
        Scaling (dispersion) constant.

    Returns
    -------
    JFloat
    """
    if h == 0.5:
        return jax.lax.cond(s <= t,
                            lambda _: q,
                            lambda _: 0.,
                            None)
    elif h > 0.5:
        c_h = 2 * h * math.gamma(1.5 - h) / (math.gamma(h + 0.5) * math.gamma(2. - 2. * h))
        a, b = h - 0.5, 2. - 2. * h
        c = 0.5 * c_h ** 0.5
    else:
        c_h = 2 * h * math.gamma(1.5 - h) / (math.gamma(h + 0.5) * math.gamma(2. - 2. * h))
        a, b = h + 0.5, 1 - 2. * h
        c = c_h ** 0.5

    return jax.lax.cond(s <= t,
                        lambda _: q * c * (t * (t - s) / s) ** (h - 0.5)
                                  + q * h / c_h ** 0.5 * s ** (h - 0.5) * jax.scipy.special.betainc(a, b, 1 - s / t),
                        lambda _: 0.,
                        None)


def riemann_liouville(t: FloatScalar, s: FloatScalar, h: float, q: float = 1.) -> JFloat:
    return jax.lax.cond(s <= t,
                        lambda _: q * (t - s) ** (h - 0.5) / math.gamma(h + 0.5),
                        lambda _: 0.,
                        None)


def molchan_golosov_prod(t1: FloatScalar, t2: FloatScalar, s: FloatScalar, h: float, q: float = 1.) -> JFloat:
    """K(t1, s) K(t2, s)
    """
    pass


def molchan_variance(t: FloatScalar, u: FloatScalar, h: float, q: float = 1.) -> JFloat:
    r"""The variance V(t, u) = \int_0^u K(t, s)^2 ds in closed form by regularised incomplete beta functions.

    Parameters
    ----------
    t : FloatScalar
        The first argument of the kernel.
    u : FloatScalar
        0 <= u <= t.
    h : float, non-jitable, (0, 1).
    q : float > 0
        Scaling (dispersion) constant.

    Returns
    -------
    JFloat
    """
    if h == 0.5:
        return q ** 2 * u

    beta = jax.scipy.special.beta
    betainc = jax.scipy.special.betainc

    c_h = 2 * h * math.gamma(1.5 - h) / (math.gamma(h + 0.5) * math.gamma(2. - 2. * h))
    zeta = c_h ** 0.5 if h < 0.5 else 0.5 * c_h ** 0.5
    eta = h / c_h ** 0.5
    chi = 1 - u / t

    a = h + 0.5 if h < 0.5 else h - 0.5
    b = 1 - 2 * h if h < 0.5 else 2 - 2 * h

    i1 = beta(2 * h, 2 - 2 * h) * (1 - betainc(2 * h, 2 - 2 * h, chi))
    i2 = ((1 - chi ** (h + 0.5) * betainc(a, b, chi)) / (h + 0.5)
          - beta(h + 0.5 + a, b) * (1 - betainc(h + 0.5 + a, b, chi)) / ((h + 0.5) * beta(a, b)))
    if h < 0.5:
        i4 = i2 / (h * beta(a, b))
    else:
        i5 = ((1 - chi ** (h - 0.5) * betainc(a, b, chi)) / (h - 0.5)
              - beta(2 * h - 1, 2 - 2 * h) * (1 - betainc(2 * h - 1, 2 - 2 * h, chi)) / ((h - 0.5) * beta(a, b)))
        i4 = (i5 - i2) / (h * beta(a, b))
    i3 = (1 - chi) ** (2 * h) * betainc(a, b, chi) ** 2 / (2 * h) + i4

    return q ** 2 * t ** (2 * h) * (zeta ** 2 * i1 + 2 * zeta * eta * i2 + eta ** 2 * i3)


def riemann_variance(t: FloatScalar, u: FloatScalar, h: float, q: float = 1.) -> JFloat:
    r"""The variance V(t, u) = \int_0^u K(t, s)^2 ds of the Riemann--Liouville kernel,
    V(t, u) = (t^{2H} - (t - u)^{2H}) / (2 H Gamma(H + 1/2)^2).
    """
    return q ** 2 * (t ** (2 * h) - (t - u) ** (2 * h)) / (2 * h * math.gamma(h + 0.5) ** 2)


def molchan_pred_cov(i, k, j, h: float, ts: JArray, quadrature: Callable, q: float = 1.):
    r"""The predictive covariance C_{i, k, j} = \int_{tau_{j-1}}^{tau_j} K(tau_i, s) K(tau_k, s) ds.
    """
    ws, nodes = quadrature(ts[j - 1], ts[j])
    return jax.lax.cond(i == k,
                        lambda _: molchan_variance(ts[i], ts[j], h, q) - molchan_variance(ts[i], ts[j - 1], h, q),
                        lambda _: jnp.sum(ws * molchan_golosov_prod(ts[i], ts[k], nodes, h, q)),
                        None)


def euler_volterra(key: JKey, init: JArray, ts: JArray,
                   score: Callable, vmodel: tuple[Callable, JArray],
                   proj_last: bool = False) -> tuple[JArray, JArray] | tuple[JArray, JArray, JArray]:
    r"""Euler--Volterra (level 1) for the Volterra reversal.

    Parameters
    ----------
    key : JKey
    init : JArray (d, )
        Y_0 = Z_0.
    ts : JArray (nsteps + 1, )
        0 = tau0 < ... < tauN = T.
    vmodel : (Callable float, float -> float, JArray)
        A tuple containing the Volterra variance function V(t, u) = \int_0^u K(t, s)^2 ds
        and its reverse-time initial v_0 = \int_0^T K(T, s)^2 ds.
    score : Callable (d, ), () -> (d, )
        The score s(z, v) of X_0 + R ~ N(0, v), where v is the variance NOT time.
    proj_last : bool, default=False
        Whether additionally return the Tweedie projection Z + v s(Z, v) at tau_{N-1}. The path is not affected.

    Returns
    -------
    JArray (nsteps + 1, d), JArray (nsteps + 1, d)
        Y and Z at tau0, tau1, ..., tauN.
    JArray (d, )
        `proj_sample`, returned only when `proj_last`.
    """
    nsteps, d = ts.shape[0] - 1, init.shape[0]
    T = ts[-1]
    key_rnds, _ = jax.random.split(key)
    rnds = jax.random.normal(key_rnds, (nsteps, d))

    volterra_variance, v0 = vmodel

    def v_entry(k, j):
        s = ts[k + 1]
        return volterra_variance(s, ts[j + 1]) - volterra_variance(s, ts[j])

    ks_, js = jnp.tril_indices(nsteps)
    vs = jnp.zeros((nsteps, nsteps)).at[ks_, js].set(jax.vmap(v_entry)(ks_, js))
    vs_pred = v0 - jax.vmap(lambda t: volterra_variance(T, t))(ts[:-1])

    def scan_body(carry, elem):
        rnd, v_, v_pred = elem
        z = carry

        score_eval = score(z, v_pred)
        z = z + score_eval * v_ - v_ ** 0.5 * rnd
        return z, (z, score_eval)

    _, (zs, scores) = jax.lax.scan(scan_body, init, (rnds, vs[-1], vs_pred))
    ys = init + jnp.einsum('kj,jd->kd', vs ** 0.5, scores * vs[-1, :, None] ** 0.5 - rnds)
    if proj_last:
        proj_sample = zs[-2] + vs_pred[-1] * scores[-1]
        return leading_concat(init, ys), leading_concat(init, zs), proj_sample
    return leading_concat(init, ys), leading_concat(init, zs)


def euler_volterra_lv2(key: JKey, init: JArray, ts: JArray, h: float, score: Callable,
                       quadrature: Callable = tanh_sinh) -> tuple[JArray, JArray]:
    pass


def euler_maruyama(key: JKey, init: JArray, ts: JArray,
                   score: Callable,
                   vmodel: tuple[Callable, JArray],
                   kernel: Callable,
                   mid_rule: bool = True,
                   proj_last: bool = False) -> tuple[JArray, JArray] | tuple[JArray, JArray, JArray]:
    r"""Euler--Maruyama for the Volterra reversal. The singularity problems were dealt with midpoints.

    Parameters
    ----------
    key : JKey
    init : JArray (d, )
        Y_0 = Z_0.
    ts : JArray (nsteps + 1, )
        0 = tau0 < ... < tauN = T.
    score : Callable (d, ), () -> (d, )
        The score s(z, v) of X_0 + R ~ N(0, v), where v is the variance NOT time.
    vmodel : (Callable float, float -> float, JArray)
        A tuple containing the Volterra variance function V(t, u) = \int_0^u K(t, s)^2 ds and the reverse-time initial v_0.
    kernel : Callable float, float -> float
        The Volterra kernel K(t, s), which is zero for s > t.
    mid_rule : bool, default=True
        Whether use mid time points to avoid singularity problems.
    proj_last : bool, default=False
        Whether additionally return the Tweedie projection Z + v s(Z, v) at tau_{N-1}. The path is not affected.

    Returns
    -------
    JArray (nsteps + 1, d), JArray (nsteps + 1, d)
        Y and Z at tau0, tau1, ..., tauN.
    JArray (d, )
        `proj_sample`, returned only when `proj_last`.
    """
    nsteps, d = ts.shape[0] - 1, init.shape[0]
    T = ts[-1]
    key_rnds, _ = jax.random.split(key)

    dts = jnp.diff(ts)
    mid_ts = (ts[:-1] + ts[1:]) / 2 if mid_rule else ts[:-1]
    rnds = jax.random.normal(key_rnds, (nsteps, d))

    volterra_variance, v0 = vmodel

    km = jax.vmap(jax.vmap(kernel, in_axes=[None, 0]), in_axes=[0, None])(ts[1:], mid_ts)
    gs = km[-1]
    vs_pred = v0 - jax.vmap(lambda t: volterra_variance(T, t))(ts[:-1])

    def scan_body(carry, elem):
        rnd, g, dt, v_pred = elem
        z = carry

        score_eval = score(z, v_pred)
        z = z + g ** 2 * score_eval * dt - g * dt ** 0.5 * rnd
        return z, (z, score_eval)

    _, (zs, scores) = jax.lax.scan(scan_body, init, (rnds, gs, dts, vs_pred))
    ys = init + jnp.einsum('kj,jd->kd', km, scores * (gs * dts)[:, None] - dts[:, None] ** 0.5 * rnds)
    if proj_last:
        proj_sample = zs[-2] + vs_pred[-1] * scores[-1]
        return leading_concat(init, ys), leading_concat(init, zs), proj_sample
    return leading_concat(init, ys), leading_concat(init, zs)


def ddpm(key: JKey, init: JArray, ts: JArray,
         score: Callable, vmodel: tuple[Callable, JArray],
         proj_last: bool = False) -> tuple[JArray, JArray] | tuple[JArray, JArray, JArray]:
    r"""DDPM for the Volterra reversal. Sample Z via DDPM, then transform Z to Y by
    Y_\tau = Y_0 + \int_0^\tau K(\tau, s) / K(T, s) dZ_s.
    The posterior variance is zero at the last step, which takes the Euler--Volterra variance instead.

    Parameters
    ----------
    key : JKey
    init : JArray (d, )
        Y_0 = Z_0.
    ts : JArray (nsteps + 1, )
        0 = tau0 < ... < tauN = T.
    score : Callable (d, ), () -> (d, )
        The score s(z, v) of X_0 + R ~ N(0, v), where v is the variance NOT time.
    vmodel : (Callable float, float -> float, JArray)
        A tuple containing the Volterra variance function V(t, u) = \int_0^u K(t, s)^2 ds and the reverse-time initial v_0.
    proj_last : bool, default=False
        Whether additionally return the Tweedie projection Z + v s(Z, v) at tau_{N-1}. The path is not affected.

    Returns
    -------
    JArray (nsteps + 1, d), JArray (nsteps + 1, d)
        Y and Z at tau0, tau1, ..., tauN.
    JArray (d, )
        `proj_sample`, returned only when `proj_last`.
    """
    nsteps, d = ts.shape[0] - 1, init.shape[0]
    T = ts[-1]
    key_rnds, _ = jax.random.split(key)
    rnds = jax.random.normal(key_rnds, (nsteps, d))

    volterra_variance, v0 = vmodel

    def v_entry(k, j):
        s = ts[k + 1]
        return volterra_variance(s, ts[j + 1]) - volterra_variance(s, ts[j])

    ks_, js = jnp.tril_indices(nsteps)
    vs = jnp.zeros((nsteps, nsteps)).at[ks_, js].set(jax.vmap(v_entry)(ks_, js))
    vs_pred = v0 - jax.vmap(lambda t: volterra_variance(T, t))(ts[:-1])
    vs_post = vs[-1] * jnp.concatenate([vs_pred[1:], vs_pred[-1:]], axis=0) / vs_pred

    def scan_body(carry, elem):
        rnd, v_, v_pred, v_post = elem
        z, _ = carry

        score_eval = score(z, v_pred)
        z = z + score_eval * v_ - v_post ** 0.5 * rnd
        return (z, score_eval), z

    (_, score_last), zs = jax.lax.scan(scan_body, (init, jnp.zeros(d)), (rnds, vs[-1], vs_pred, vs_post))
    ys = init + jnp.einsum('kj,jd->kd', (vs / vs[-1]) ** 0.5, jnp.diff(zs, axis=0, prepend=init[None, :]))
    if proj_last:
        proj_sample = zs[-2] + vs_pred[-1] * score_last
        return leading_concat(init, ys), leading_concat(init, zs), proj_sample
    return leading_concat(init, ys), leading_concat(init, zs)


def transform_path(zs: JArray, ts: JArray, vmodel: tuple[Callable, JArray]) -> JArray:
    r"""Given a path of Z at tau0, tau1, ..., tauN, get the path of Y by
    Y_\tau = Y_0 + \int_0^\tau K(\tau, s) / K(T, s) dZ_s.

    Parameters
    ----------
    zs : JArray (nsteps + 1, d)
        Z at tau0, tau1, ..., tauN.
    ts : JArray (nsteps + 1, )
        0 = tau0 < ... < tauN = T.
    vmodel : (Callable float, float -> float, JArray)
        A tuple containing the Volterra variance function V(t, u) = \int_0^u K(t, s)^2 ds and the reverse-time initial v_0.

    Returns
    -------
    JArray (nsteps + 1, d)
        Y at tau0, tau1, ..., tauN.
    """
    nsteps = ts.shape[0] - 1
    volterra_variance, _ = vmodel

    def v_entry(k, j):
        s = ts[k + 1]
        return volterra_variance(s, ts[j + 1]) - volterra_variance(s, ts[j])

    ks_, js = jnp.tril_indices(nsteps)
    vs = jnp.zeros((nsteps, nsteps)).at[ks_, js].set(jax.vmap(v_entry)(ks_, js))
    return leading_concat(zs[0], zs[0] + jnp.einsum('kj,jd->kd', (vs / vs[-1]) ** 0.5, jnp.diff(zs, axis=0)))


def estimate_hurst(kernel_variance: Callable, ts: JArray, gamma: float, ref_variance: float) -> float:
    r"""Estimating the Hurst parameter by minimising the Euler--Volterra error of a Gaussian target N(m, gamma),
    see paper.

    Parameters
    ----------
    kernel_variance : Callable float, float, float -> float
        The variance of an fBM kernel, e.g., `molchan_variance` or `riemann_variance`.
    ts : JArray (nsteps + 1, )
    gamma : float
        The variance of the Gaussian target.
    ref_variance : float
        A given reference variance v_0.

    Returns
    -------
    float

    Notes
    -----
    This is BIASED!
    """
    T = ts[-1]
    gamma = np.asarray(gamma)

    def error(h):
        vs = ref_variance * (1 - jax.vmap(lambda t: kernel_variance(T, t, h))(ts[:-1]) / kernel_variance(T, T, h))
        vs = np.concatenate([np.asarray(vs), np.zeros(1)], axis=0)
        return gamma ** 2 * np.sum((vs[:-1] - vs[1:]) ** 2 / ((gamma + vs[1:]) ** 2 * (gamma + vs[:-1])))

    return minimize_scalar(error, bounds=(0., 1.), method='bounded').x
