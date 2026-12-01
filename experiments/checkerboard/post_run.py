"""
Post running of one checkerboard result, to get its errors.
"""
import argparse
import jax
import jax.numpy as jnp
import numpy as np
from ott.tools.sliced import sliced_wasserstein
from vdiff.base import fbm_cov
from vdiff.tools import sampling_checkerboard, bures

parser = argparse.ArgumentParser()
parser.add_argument('--num_mcs', type=int, default=10000, help='The number of MC runs.')
parser.add_argument('--d', type=int, default=64, help='The problem dimension.')
parser.add_argument('--integrator', type=str, default='ev',
                    help='ev: euler volterra, em: euler maruyama, emm: euler maruyama with mid points, ddpm.')
parser.add_argument('--nsteps', type=int, default=16, help='Integrations steps.')
parser.add_argument('--scheduler', type=str, default='molchan',
                    help='lin, cos, geo, molchan, riemann, riemann_x_lin, riemann_x_geo')
parser.add_argument('--H', type=float, default=0.7, help='Hurst. Setting it to 666 will use the estimated optimal.')
parser.add_argument('--ref_var', type=float, default=16., help='Reference variance.')
parser.add_argument('--true_ref', action='store_true', help='Use true reference distribution')

args = parser.parse_args()
jax.config.update('jax_enable_x64', True)

path = './checkerboard/results/'
T = 1.
num_mcs, d, nsteps = args.num_mcs, args.d, args.nsteps
half_width = 3 ** 0.5
ref_var = 1. if args.true_ref else args.ref_var
filename = (f'{args.integrator}-{args.nsteps}-{args.scheduler}-{args.H}-{ref_var}-'
            f'{"true_ref" if args.true_ref else "common_ref"}.npz')
data = np.load(path + filename)

key = jax.random.PRNGKey(666)
key_data, key_noise = jax.random.split(key)


@jax.jit
@jax.vmap
def sample_board(key_):
    return sampling_checkerboard(key_, d, half_width)


# True samples
x0s = sample_board(jax.random.split(key_data, num=num_mcs))

# Covariance of the 2D checkerboard
data_cov = jnp.array([[half_width ** 2 / 3, half_width ** 2 / 16],
                      [half_width ** 2 / 16, half_width ** 2 / 3]])

# True checkerboard probs.
boxes = jnp.arange(16) // 4
probs_true = ((boxes[:, None] + boxes[None, :]) % 2 == 0) / 128
probss_true = jnp.where(jnp.arange(d - 1)[:, None, None] % 2 == 0, probs_true, 1 / 256)


def pairwise(xs):
    """The coordinate pairs (x_1, x_2), (x_2, x_3), ....
    (nsamples, d) -> (d - 1, nsamples, 2).
    """
    return jnp.concatenate([xs[:, :-1].T[:, :, None], xs[:, 1:].T[:, :, None]], axis=2)


@jax.jit
def swd(xs0, xs1):
    """Sliced Wasserstein distance between two sample sets of shape (nsamples, d).
    """
    return sliced_wasserstein(xs0, xs1, n_proj=16 if xs0.shape[1] == 2 else 1000)[0] ** 0.5


@jax.jit
def swds(pairss0, pairss1):
    """Vmapped swd, (n, nsamples, 2), (n, nsamples, 2) -> (n, ).
    """
    return jax.vmap(swd, in_axes=[0, 0])(pairss0, pairss1)


@jax.jit
def counting(pairs, probs_true_):
    """Total variation counting error.
    """
    counts, _, _ = jnp.histogram2d(pairs[:, 0], pairs[:, 1], bins=16, range=[[-half_width, half_width]] * 2)
    probs = counts / pairs.shape[0]
    return 0.5 * (jnp.sum(jnp.abs(probs - probs_true_)) + 1 - jnp.sum(probs))


@jax.jit
def countings(pairss, probss_true_):
    """Total variation counting errors at the coordinate pairs, (n, nsamples, 2), (n, 16, 16) -> (n, ).
    """
    return jax.vmap(counting, in_axes=[0, 0])(pairss, probss_true_)


def err_path(ys_, ts_, h_, q_):
    """Bures distance between the true and sample (mean, cov) of the path
    """
    n = ts_.shape[0]
    paths = ys_.reshape(num_mcs, n, -1, 2).transpose(0, 2, 1, 3).reshape(-1, 2 * n)
    true_cov = (jnp.kron(jnp.ones((n, n)), data_cov)
                + jnp.kron(fbm_cov(ts_[:, None], ts_[None, :], h_, q_), jnp.eye(2)))
    true_law = jnp.zeros(2 * n), true_cov
    approx_law = jnp.mean(paths, axis=0), jnp.cov(paths, rowvar=False)
    return bures(true_law, approx_law) / n ** 0.5


if args.true_ref:
    # Integrator errors
    ts, hurst = jnp.asarray(data['ts']), data['h']
    q = (data['ref_var'] / T ** (2 * hurst)) ** 0.5
    ys = jnp.asarray(data['ys'])
    pairs0 = x0s.reshape(-1, 2)
    rnds = jax.random.normal(key_noise, (num_mcs * d // 2, 2))
    errs_marginals = np.zeros(nsteps)
    for k in range(nsteps):
        errs_marginals[k] = swd(ys[:, k + 1].reshape(-1, 2), pairs0 + q * (T - ts[k + 1]) ** hurst * rnds)
    np.savez_compressed(path + 'errs-' + filename, errs_marginals=errs_marginals,
                        err_path=err_path(ys, T - ts, hurst, q), hurst=hurst)
else:
    # Generative error
    lim = 1.05 * half_width
    proj_samples = data['proj_samples']
    pairss = pairwise(jnp.asarray(proj_samples))
    errs = np.array([jnp.mean(swds(pairss, pairwise(x0s))), swd(jnp.asarray(proj_samples), x0s),
                     jnp.mean(countings(pairss, probss_true))])
    pairs = proj_samples.reshape(-1, 2)
    hist, _, _ = np.histogram2d(pairs[:, 0], pairs[:, 1], bins=100, range=[[-lim, lim]] * 2)
    pairs_off = proj_samples[:, 1:-1].reshape(-1, 2)
    hist_off, _, _ = np.histogram2d(pairs_off[:, 0], pairs_off[:, 1], bins=100, range=[[-lim, lim]] * 2)
    np.savez_compressed(path + 'errs-' + filename, errs=errs, hist=hist, hist_off=hist_off, lim=lim)
print('done')
