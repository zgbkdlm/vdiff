"""
Post running of the checkerboard results, to get errors.
"""
import jax
import jax.numpy as jnp
import numpy as np
from ott.tools.sliced import sliced_wasserstein
from vdiff.base import fbm_cov
from vdiff.tools import sampling_checkerboard, bures

jax.config.update('jax_enable_x64', True)

path = './checkerboard/results/'
T = 1.
num_mcs, d = 10000, 128
half_width = 3 ** 0.5
nstepss = [4, 8, 16, 32, 64, 128]
hs = [0.1, 0.3, 0.5, 0.7, 0.9, 666.]
integrators = ['ev', 'emm', 'ddpm', 'em']
schedulers = ([('molchan', h_) for h_ in hs] + [('riemann', h_) for h_ in hs]
              + [('riemann_x_lin', 0.9), ('riemann_x_geo', 0.9)]
              + [('lin', 0.5), ('cos', 0.5), ('geo', 0.5)])

key = jax.random.PRNGKey(666)
key_data, key_noise = jax.random.split(key)


@jax.jit
@jax.vmap
def sample_board(key_):
    return sampling_checkerboard(key_, d, half_width)


# True samples and the noising
x0s = sample_board(jax.random.split(key_data, num=num_mcs))
rnds = jax.random.normal(key_noise, (num_mcs * d // 2, 2))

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


# Errors of the samples: pairwise SWD, joint SWD, and pairwise counting, where pairwise averages over all the pairs
ref_var = 16.
lim = 1.05 * half_width
x0_pairss = pairwise(x0s)
errs = np.full((len(integrators), len(schedulers), len(nstepss), 3), np.nan)
hists = np.zeros((len(integrators), len(schedulers), len(nstepss), 100, 100))
hists_off = np.zeros((len(integrators), len(schedulers), len(nstepss), 100, 100))

for i, integrator in enumerate(integrators):
    for j, (scheduler, h) in enumerate(schedulers):
        if integrator == 'em' and scheduler not in ['lin', 'cos', 'geo']:
            continue
        for k, nsteps in enumerate(nstepss):
            data = np.load(path + f'{integrator}-{nsteps}-{scheduler}-{h}-{ref_var}-common_ref.npz')
            proj_samples = data['proj_samples']
            pairss = pairwise(jnp.asarray(proj_samples))
            errs[i, j, k] = (jnp.mean(swds(pairss, x0_pairss)), swd(jnp.asarray(proj_samples), x0s),
                             jnp.mean(countings(pairss, probss_true)))
            pairs = proj_samples.reshape(-1, 2)
            hists[i, j, k], _, _ = np.histogram2d(pairs[:, 0], pairs[:, 1], bins=100, range=[[-lim, lim]] * 2)
            pairs_off = proj_samples[:, 1:-1].reshape(-1, 2)
            hists_off[i, j, k], _, _ = np.histogram2d(pairs_off[:, 0], pairs_off[:, 1], bins=100,
                                                      range=[[-lim, lim]] * 2)
    print(f'Samples | {integrator}')
np.savez_compressed(path + 'errs_samples.npz', errs=errs, hists=hists, hists_off=hists_off, lim=lim)

# Integrators comparison results
errs_marginals = np.full((len(hs), 3, len(nstepss), nstepss[-1]), np.nan)
errs_path = np.full((len(hs), 3, len(nstepss)), np.nan)
hursts = np.zeros((len(hs), len(nstepss)))

for i, h in enumerate(hs):
    for k, nsteps in enumerate(nstepss):
        for j, integrator in enumerate(integrators[:-1]):
            data = np.load(path + f'{integrator}-{nsteps}-molchan-{h}-1.0-true_ref.npz')
            ts, hurst = jnp.asarray(data['ts']), data['h']
            q = (data['ref_var'] / T ** (2 * hurst)) ** 0.5
            ys = jnp.asarray(data['ys'])
            noising_marginals = x0s.reshape(-1, 2) + q * (T - ts[1:, None, None]) ** hurst * rnds
            errs_marginals[i, j, k, :nsteps] = swds(ys[:, 1:].transpose(1, 0, 2).reshape(nsteps, -1, 2),
                                                    noising_marginals)
            errs_path[i, j, k] = err_path(ys, T - ts, hurst, q)
        hursts[i, k] = hurst
        print(f'Integrators | H = {h} | N = {nsteps}')
np.savez_compressed(path + 'errs_integrators.npz', errs_marginalss=errs_marginals, errs_path=errs_path, hursts=hursts)
print('done')
