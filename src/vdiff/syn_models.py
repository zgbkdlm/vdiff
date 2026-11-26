import jax
import jax.numpy as jnp
from vdiff.tools import logpdf_mvn


def make_gm_denoising(ws, ms, eigvals, eigvecs, a, b, ts):
    """Define the standard diffusion model where the initial is a GM with means and cov eigendecompositions

    Parameters
    ----------
    ws : JArray (n, )
    ms : JArray (n, d)
    eigvals : JArray (n, d)
    eigvecs : JArray (n, d, d)
    a, b : float, linear SDE coefficients
    ts : JArray (nsteps + 1, )
        Note: in this paper the terminal time T is mostly assumed to be 1 for simplicity.
    """
    t0 = ts[0]

    def drift(x, k):
        return a * x

    def dispersion(k):
        return b

    def logpdf_kth(x, m, u, d, t):
        dt = t - t0
        pushfwd_m = jnp.exp(a * dt) * m
        if a == 0.:
            pushfwd_d = d + b ** 2 * dt
        else:
            pushfwd_d = jnp.exp(2 * a * dt) * d + (b ** 2 / (2 * a) * (jnp.exp(2 * a * dt) - 1))
        return logpdf_mvn(x, pushfwd_m, pushfwd_d, u)

    def logpdf(x, t):
        return jax.scipy.special.logsumexp(
            jax.vmap(logpdf_kth, in_axes=[None, 0, 0, 0, None])(x, ms, eigvecs, eigvals, t), b=ws)

    def score(x, t):
        if x.ndim > 1:
            return jax.vmap(jax.grad(logpdf), in_axes=[0, None])(x, t)
        else:
            return jax.grad(logpdf)(x, t)

    def vlogpdf_kth(x, m, u, d, v):
        return logpdf_mvn(x, m, d + v, u)

    def vlogpdf(x, v):
        return jax.scipy.special.logsumexp(
            jax.vmap(vlogpdf_kth, in_axes=[None, 0, 0, 0, None])(x, ms, eigvecs, eigvals, v), b=ws)

    def vscore(x, v):
        if x.ndim > 1:
            return jax.vmap(jax.grad(vlogpdf), in_axes=[0, None])(x, v)
        else:
            return jax.grad(vlogpdf)(x, v)

    return score, vscore


def make_norm_denoising(m, eigvals, eigvecs, a, b, ts):
    """Define the standard diffusion model where the initial is a Normal with mean and cov eigendecomposition.

    Parameters
    ----------
    m : JArray (d, )
    eigvals : JArray (d, )
    eigvecs : JArray (d, d)
    a, b : float, linear SDE coefficients
    ts : JArray (nsteps + 1, )
    """
    t0 = ts[0]

    def pushfwd(t):
        dt = t - t0
        pushfwd_m = jnp.exp(a * dt) * m
        if a == 0.:
            pushfwd_d = eigvals + b ** 2 * dt
        else:
            pushfwd_d = jnp.exp(2 * a * dt) * eigvals + (b ** 2 / (2 * a) * (jnp.exp(2 * a * dt) - 1))
        return pushfwd_m, pushfwd_d

    def score(x, t):
        pushfwd_m, pushfwd_d = pushfwd(t)
        return -((x - pushfwd_m) @ eigvecs / pushfwd_d) @ eigvecs.T

    def vscore(x, v):
        return -((x - m) @ eigvecs / (eigvals + v)) @ eigvecs.T

    return score, vscore
