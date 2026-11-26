r"""
Common noise schedulers in view of Volterra kernel. For the undefined part in the kernel, they are defined to be dummy
values, e.g., 0.
"""
import jax
import jax.numpy as jnp
import math
from vdiff.base import molchan_golosov, molchan_variance, riemann_liouville, riemann_variance
from typing import Callable


def make_linear(ref_variance: float, offset: float = 0.1, slope: float = 19.9,
                T: float = 1.) -> tuple[Callable, Callable]:
    r"""The linear scheduler g_t^2 = q^2 (offset + slope t), where q is such that v_0 = ref_variance.

    Parameters
    ----------
    ref_variance : float
        A given reference variance v_0.
    offset : float
    slope : float
    T : float, default=1.

    Returns
    -------
    Callable float, float -> float, Callable float, float -> float
        Kernel and kernel predictive variance.
    """
    q = (ref_variance / (offset * T + 0.5 * slope * T ** 2)) ** 0.5

    def kernel(t, s):
        return jax.lax.cond(s <= t,
                            lambda _: q * (offset + slope * (T - s)) ** 0.5,
                            lambda _: 0.,
                            None)

    def kernel_variance(_, u):
        return q ** 2 * ((offset + slope * T) * u - 0.5 * slope * u ** 2)

    return kernel, kernel_variance


def make_cosine(ref_variance: float, offset: float = 0.008, T: float = 1.) -> tuple[Callable, Callable]:
    r"""The cosine scheduler of Nichol and Dhariwal (2021) in the VE form. The forward variance is

        cos(theta_0)^2 / cos(theta_t)^2 - 1, theta_t = theta_0 + (theta_T - theta_0) t / T,

    with theta_0 = offset / (1 + offset) pi / 2, and theta_T is such that v_0 = ref_variance.

    Parameters
    ----------
    ref_variance : float
        A given reference variance v_0.
    offset : float
    T : float, default=1.

    Returns
    -------
    Callable float, float -> float, Callable float, float -> float
        Kernel and kernel predictive variance.
    """
    theta0 = offset / (1 + offset) * math.pi / 2
    omega = (math.acos(math.cos(theta0) / (1 + ref_variance) ** 0.5) - theta0) / T

    def kernel(t, s):
        theta = theta0 + omega * (T - s)
        return jax.lax.cond(s <= t,
                            lambda _: math.cos(theta0) * (2 * omega * jnp.tan(theta)) ** 0.5 / jnp.cos(theta),
                            lambda _: 0.,
                            None)

    def kernel_variance(_, u):
        return 1 + ref_variance - (math.cos(theta0) / jnp.cos(theta0 + omega * (T - u))) ** 2

    return kernel, kernel_variance


def make_geometric(ref_variance: float, iota_min: float = 0.01, T: float = 1.) -> tuple[Callable, Callable]:
    r"""The geometric scheduler g_t = iota_min (iota_max / iota_min)^{t / T} (2 log(iota_max / iota_min) / T)^{1 / 2},
    where iota_max is such that v_0 = iota_max^2 - iota_min^2 = ref_variance.

    Parameters
    ----------
    ref_variance : float
        A given reference variance v_0.
    iota_min : float
    T : float, default=1.

    Returns
    -------
    Callable float, float -> float, Callable float, float -> float
        Kernel and kernel predictive variance.
    """
    iota_max = (ref_variance + iota_min ** 2) ** 0.5
    ratio = iota_max / iota_min

    def kernel(t, s):
        return jax.lax.cond(s <= t,
                            lambda _: iota_min * ratio ** ((T - s) / T) * (2 * math.log(ratio) / T) ** 0.5,
                            lambda _: 0.,
                            None)

    def kernel_variance(t, u):
        return iota_max ** 2 - iota_min ** 2 * ratio ** (2 * (T - u) / T)

    return kernel, kernel_variance


def make_molchan_golosov(ref_variance: float, h: float, T: float = 1.) -> tuple[Callable, Callable]:
    r"""The Molchan--Golosov kernel scaled by q such that v_0 = q^2 T^{2 H} = ref_variance.

    Parameters
    ----------
    ref_variance : float
        A given reference variance v_0.
    h : float, non-jitable, (0, 1).
    T : float, default=1.

    Returns
    -------
    Callable float, float -> float, Callable float, float -> float
        Kernel and kernel predictive variance.
    """
    q = (ref_variance / T ** (2 * h)) ** 0.5

    def kernel(t, s):
        return molchan_golosov(t, s, h, q)

    def kernel_variance(t, u):
        return molchan_variance(t, u, h, q)

    return kernel, kernel_variance


def make_riemann_liouville(ref_variance: float, h: float, T: float = 1.) -> tuple[Callable, Callable]:
    r"""The Riemann--Liouville kernel scaled by q such that v_0 = q^2 T^{2 H} / (2 H Gamma(H + 1/2)^2) = ref_variance.

    Parameters
    ----------
    ref_variance : float
        A given reference variance v_0.
    h : float, non-jitable, (0, 1).
    T : float, default=1.

    Returns
    -------
    Callable float, float -> float, Callable float, float -> float
        Kernel and kernel predictive variance.
    """
    q = (2 * h * ref_variance / T ** (2 * h)) ** 0.5 * math.gamma(h + 0.5)

    def kernel(t, s):
        return riemann_liouville(t, s, h, q)

    def kernel_variance(t, u):
        return riemann_variance(t, u, h, q)

    return kernel, kernel_variance
