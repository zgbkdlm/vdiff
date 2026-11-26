"""
The codes in this file are selected and adapted from
https://github.com/AdrienCorenflos/parallel-ps/blob/e5a24fe0ba4afbf3275bcbfbd06908ace2ea7257/parallel_ps/core/resampling.py
which is now shipped as
a module in https://github.com/blackjax-devs/blackjax/blob/2bbdefc28cc7c2048431405fe5d47a1b76a69e64/blackjax/smc/resampling.py
under the Apache-2.0 license.

Here are the changes:

1. Simplified the signatures of systematic, stratified.
2. Removed the comments of multinomial.
3. Renamed rng_key to key.
4. Changed typing and the code formatting style.

The copyright notice:

Copyright 2020 The Blackjax developers, and Adrien Corenflos
"""
import jax
import jax.numpy as jnp
from vdiff.typings import JArray, JKey


def _sorted_uniforms(n, key: JKey) -> JArray:
    # Credit goes to Nicolas Chopin
    us = jax.random.uniform(key, (n + 1,))
    z = jnp.cumsum(-jnp.log(us))
    return z[:-1] / z[-1]


def _systematic_or_stratified(key: JKey, weights: JArray, is_systematic: bool) -> JArray:
    n = weights.shape[0]
    if is_systematic:
        u = jax.random.uniform(key, ())
    else:
        u = jax.random.uniform(key, (n,))
    idx = jnp.searchsorted(jnp.cumsum(weights),
                           (jnp.arange(n, dtype=weights.dtype) + u) / n)
    return jnp.clip(idx, 0, n - 1)


def systematic(key: JKey, weights: JArray) -> JArray:
    return _systematic_or_stratified(weights, key, True)


def stratified(key: JKey, weights: JArray) -> JArray:
    return _systematic_or_stratified(key, weights, False)


def multinomial(key: JKey, weights: JArray) -> JArray:
    """Not tested.
    """
    n = weights.shape[0]
    idx = jnp.searchsorted(jnp.cumsum(weights),
                           _sorted_uniforms(n, key))
    return jnp.clip(idx, 0, n - 1)


def cond_multinomial(key: JKey, weights: JArray, i: int = 0, j: int = 0) -> JArray:
    """
    Multinomial resampling. The weights are assumed to be normalised already.

    Parameters
    ----------
    key:
        Random number generator key.
    weights:
        Weights of the particles.
    i, j:
        Conditional indices: the resampling is conditioned on the fact that the ancestor at index j is equal to i.

    Returns
    -------
    indices:
        Indices of the resampled particles.
    """
    N = weights.shape[0]
    indices = jax.random.choice(key, N, p=weights, shape=(N,), replace=True)
    indices = indices.at[j].set(i)
    return indices


def killing(key: JKey, weights: JArray, i: int = 0, j: int = 0) -> JArray:
    """
    Killing resampling. The weights are assumed to be normalised already.
    Compared to the multinomial resampling, this algorithm does not move the indices when the weights are uniform.

    Parameters
    ----------
    key:
        Random number generator key.
    weights:
        Weights of the particles.
    i, j:
        Conditional indices: the resampling is conditioned on the fact that the ancestor at index j is equal to i.

    Returns
    -------
    indices:
        Indices of the resampled particles.
    """

    # unconditional killing
    key_1, key_2, key_3 = jax.random.split(key, 3)

    N = weights.shape[0]
    w_max = weights.max()

    killed = (jax.random.uniform(key_1, (N,)) * w_max >= weights)
    idx = jnp.arange(N)
    idx = jnp.where(~killed, idx,
                    jax.random.choice(key_2, N, (N,), p=weights))
    # Random permutation
    # TODO: logspace ?
    J_prob = (1. - weights / w_max) / N
    J_prob = J_prob.at[i].set(0.)
    J_prob_i = jnp.maximum(1 - jnp.sum(J_prob), 0.)
    J_prob = J_prob.at[i].set(J_prob_i)

    J = jax.random.choice(key_3, N, (), p=J_prob)
    idx = jnp.roll(idx, j - J)
    idx = idx.at[j].set(i)

    return idx
