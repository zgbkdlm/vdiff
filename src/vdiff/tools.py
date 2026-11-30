import jax
import jax.numpy as jnp
import math
from vdiff.typings import JArray, JFloat, Array, JKey, FloatScalar


def leading_concat(a: JArray, b: JArray) -> JArray:
    """Creating a new leading axis on `a` or `b` and then concat.

    If ndim(a) > ndim(b) then create a new leading axis on `b`.
    """
    if a.ndim > b.ndim:
        return jnp.concatenate([a, b[None, ...]], axis=0)
    else:
        return jnp.concatenate([a[None, ...], b], axis=0)


def sampling_gm(key: JKey, ws: Array, ms: Array, eigvals: Array, eigvecs: Array) -> JArray:
    """Sampling a Gaussian mixture distribution.

    Parameters
    ----------
    key : JKey
        A JAX random key.
    ws : Array (n, )
        The weights.
    ms : Array (n, d)
        The means.
    eigvals : Array (n, d)
        The eigenvalues of the covariance matrices.
    eigvecs : Array (n, d, d)
        The eigenvectors of the covariance matrices.

    Returns
    -------
    JAarray (shape, d)
        A sample from the Gaussian mixture distribution.
    """
    n, d = ws.shape[0], ms.shape[1]
    key_cat, key_nor = jax.random.split(key)

    ind = jax.random.choice(key_cat, n, p=ws)
    return ms[ind] + eigvecs[ind] @ (eigvals[ind] ** 0.5 * jax.random.normal(key_nor, (d,)))


def sampling_checkerboard(key: JKey, d: int, half_width: float, ncells: int = 4) -> JArray:
    """Sampling FFJORD-like checkerboard

    Parameters
    ----------
    key : JKey
        A JAX random key.
    d : int
        The dimension, even.
    half_width : float
        Half width of the board.
    ncells : int, default=4
        Number of cells per side, even.

    Returns
    -------
    JArray (d, )
        A sample from the checkerboard distribution.
    """
    key_row, key_col, key_unif = jax.random.split(key, 3)

    rows = jax.random.randint(key_row, (d // 2,), 0, ncells)
    cols = 2 * jax.random.randint(key_col, (d // 2,), 0, ncells // 2) + rows % 2
    cells = jnp.concatenate([rows[:, None], cols[:, None]], axis=1)
    return (-half_width + 2 * half_width / ncells * (cells + jax.random.uniform(key_unif, (d // 2, 2)))).reshape(-1)


def logpdf_mvn(x, m, eigvals, eigvecs):
    """Log pdf of a multivariate Normal distribution (without known eigendecomposition).
    """
    n = m.shape[0]
    res = x - m
    c_ = eigvecs.T @ res
    return -0.5 * (jnp.dot(c_, c_ / eigvals) + jnp.sum(jnp.log(eigvals)) + n * math.log(2 * math.pi))


def logpdf_mvn_chol(x: JArray, m: JArray, chol: JArray) -> JFloat:
    n = m.shape[0]
    z = jax.lax.linalg.triangular_solve(chol, x - m, left_side=True, lower=True)
    log_det = jnp.sum(jnp.log(jnp.diag(chol)))
    return -0.5 * (jnp.dot(z, z) + n * math.log(2 * math.pi) + 2 * log_det)


def gm_mean_cov(ws, ms, eigvals, eigvecs):
    m = jnp.einsum('i,id->d', ws, ms)
    second_moments = jnp.einsum('nj,nij,nkj->nik', eigvals, eigvecs, eigvecs) + jnp.einsum('ni,nj->nij', ms, ms)
    v = jnp.einsum('n,nij->ij', ws, second_moments - jnp.outer(m, m))
    return m, v


def mvn_posterior(prior_m, prior_cov, obs_op, obs_cov, y):
    G = obs_op @ prior_cov @ obs_op.T + obs_cov
    chol = jax.scipy.linalg.cho_factor(G)
    posterior_m = prior_m + prior_cov @ obs_op.T @ jax.scipy.linalg.cho_solve(chol, y - obs_op @ prior_m)
    posterior_cov = prior_cov - prior_cov @ obs_op.T @ jax.scipy.linalg.cho_solve(chol, obs_op @ prior_cov)
    return posterior_m, posterior_cov


def bures(law0, law1):
    """Wasserstein distance between two Gaussians given by their (mean, cov).
    """
    (m0, cov0), (m1, cov1) = law0, law1
    chol0, chol1 = jnp.linalg.cholesky(cov0), jnp.linalg.cholesky(cov1)
    return (jnp.sum((m0 - m1) ** 2) + jnp.trace(cov0 + cov1) - 2 * jnp.linalg.norm(chol0.T @ chol1, 'nuc')) ** 0.5


def fwd_gm_path_law(ws0: JArray, ms0: JArray, eigvals0: JArray, eigvecs0: JArray,
                    ts: JArray, h: float, q: float = 1.):
    """Let X0 ~ GM with the given weights, means, and covs (eig),
    and define the fBM noising Xt = X0 + Bt. This computes the joint law of (X0, X1, ... XN) which is too a GM.

    Parameters
    ----------
    ws0 : (n, )
    ms0 : (n, d)
    eigvals0 : (n, d)
    eigvecs0 : (n, d, d)
    ts : (nsteps + 1, )
    h : float, (0, 1)
    q : float > 0
        Scaling (dispersion) constant.

    Returns
    -------
    (n, ), (n, d * (nsteps + 1)), (n, d * (nsteps + 1)), (n, d * (nsteps + 1), d * (nsteps + 1))
        Weights, means, covariances (eig).
    """
    n, d = ms0.shape
    fbm_cov = 0.5 * q ** 2 * (ts[:, None] ** (2 * h) + ts[None, :] ** (2 * h)
                              - jnp.abs(ts[:, None] - ts[None, :]) ** (2 * h))

    eigvals_t, eigvecs_t = jnp.linalg.eigh(eigvals0[:, :, None, None] + fbm_cov)
    ms = jnp.tile(ms0, (1, ts.shape[0]))
    eigvals = jnp.reshape(eigvals_t, (n, -1))
    eigvecs = jnp.reshape(jnp.einsum('nlkj,nil->nkilj', eigvecs_t, eigvecs0), (n, ts.shape[0] * d, -1))
    return ws0, ms, eigvals, eigvecs


def sum_except_leading(arr: Array) -> JArray:
    """Sum over an array except for the leading axis.

    Parameters
    ----------
    arr : (n, ...) or (n, )
        When the array's ndim is larger than 1, then all axes except for the leading one are summed.
        However, when the array is 1-dimensional, this function reduces to a standard sum.

    Returns
    -------
    JArray (n, ) or ()
        The sum of the array except for the leading axis.
    """
    if arr.ndim == 1:
        return jnp.sum(arr)
    else:
        return jnp.sum(jnp.reshape(arr, (arr.shape[0], -1)), axis=-1)


def op_except_leading(arr: Array, op) -> JArray:
    if arr.ndim == 1:
        return op(arr)
    else:
        return op(jnp.reshape(arr, (arr.shape[0], -1)), axis=-1)


def print_argparse(args, title: str):
    args_dict = vars(args)
    max_chars = max(len(title), max(len(key) + len(str(value)) + 2 for key, value in args_dict.items()))

    message = '-' * max_chars + '\n' + title + '\n' + '-' * max_chars + '\n'
    for key, value in args_dict.items():
        message += f'{key}: {value}\n'
    message += '-' * max_chars + '\n'
    print(message)
    return message


def hyp2f2(a1: float, a2: float, b1: float, b2: float, z: FloatScalar, n: int = 64) -> JFloat:
    r"""The generalised hypergeometric function 2F2(a1, a2; b1, b2; z), summing the first n terms of its series.
    """
    ks = jnp.arange(n - 1)
    ratios = (a1 + ks) * (a2 + ks) / ((b1 + ks) * (b2 + ks) * (ks + 1))
    coeffs = jnp.concatenate([jnp.ones(1), jnp.cumprod(ratios)], axis=0)
    return jnp.polyval(coeffs[::-1], z)
