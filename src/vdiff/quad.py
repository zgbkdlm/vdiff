import jax.numpy as jnp
import math
from vdiff.typings import FloatScalar, JArray


def tanh_sinh(a: FloatScalar, b: FloatScalar, n: int = 65) -> tuple[JArray, JArray]:
    r"""The tanh-sinh quadrature \int_a^b f(s) ds \approx \sum_l w_l f(s_l).

    adapted from scipy _tanhsinh.py.

    Parameters
    ----------
    a : FloatScalar
    b : FloatScalar
    n : int, default=65
        The number of nodes.

    Returns
    -------
    JArray (n, ), JArray (n, )
        Weights and nodes.
    """
    finfo = jnp.finfo(jnp.result_type(float))
    u_max = math.asinh(math.log(finfo.eps / finfo.tiny) / math.pi)  # numerical issue here, fixed by Claude

    us, du = jnp.linspace(-u_max, u_max, n, retstep=True)
    xs = 0.5 * math.pi * jnp.sinh(us)
    return 0.25 * (b - a) * math.pi * jnp.cosh(us) / jnp.cosh(xs) ** 2 * du, a + (b - a) / (1 + jnp.exp(-2 * xs))
