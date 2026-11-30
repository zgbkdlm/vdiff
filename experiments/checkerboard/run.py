"""
Experiments on the checkerboard model.
"""
import argparse
import jax
import jax.numpy as jnp
import numpy as np
from vdiff.schedulers import (make_linear, make_cosine, make_geometric, make_molchan_golosov, make_riemann_liouville,
                              make_riemann_x_lin, make_riemann_x_geo)
from vdiff.base import euler_maruyama, euler_volterra, ddpm, molchan_variance, riemann_variance, estimate_hurst
from vdiff.syn_models import make_checkerboard_denoising
from vdiff.tools import print_argparse, sampling_checkerboard

parser = argparse.ArgumentParser()
parser.add_argument('--num_mcs', type=int, default=10000, help='The number of MC runs.')
parser.add_argument('--vmap_batch', type=int, default=1000, help='Chunk size to vmap the total mc runs.')

# Data model specs
parser.add_argument('--d', type=int, default=64, help='The problem dimension.')

# Integrators
parser.add_argument('--integrator', type=str, default='ev',
                    help='ev: euler volterra, em: euler maruyama, emm: euler maruyama with mid points, ddpm.')
parser.add_argument('--nsteps', type=int, default=16, help='Integrations steps.')
parser.add_argument('--proj_last', action='store_true', help='Additionally do the Tweedie projection at the last step.')

# Scheduler
parser.add_argument('--scheduler', type=str, default='molchan',
                    help='lin, cos, geo, molchan, riemann, riemann_x_lin, riemann_x_geo')
parser.add_argument('--H', type=float, default=0.7, help='Hurst. Setting it to 666 will use the estimated optimal.')
parser.add_argument('--ref_var', type=float, default=16., help='Reference variance.')
parser.add_argument('--true_ref', action='store_true', help='Use true reference distribution')

args = parser.parse_args()
jax.config.update('jax_enable_x64', True)

#
_ = print_argparse(args, 'Running ')

# Times
T = 1.
nsteps = args.nsteps
ts = jnp.linspace(0., T, nsteps + 1)

# Data
d = args.d
half_width = 3 ** 0.5
data_var = half_width ** 2 / 3

# Reference dist
ref_m, ref_var = 0., 1. if args.true_ref else args.ref_var


@jax.jit
@jax.vmap
def sample_ref(key_):
    if args.true_ref:
        key_data, key_noise = jax.random.split(key_)
        return sampling_checkerboard(key_data, d, half_width) + ref_var ** 0.5 * jax.random.normal(key_noise, (d,))
    else:
        return ref_m + (data_var + ref_var) ** 0.5 * jax.random.normal(key_, (d,))


# Denoising model
score = make_checkerboard_denoising(half_width)

# Scheduler
h = args.H
if args.scheduler == 'lin':
    kernel, kernel_variance = make_linear(ref_var, T=T)
elif args.scheduler == 'cos':
    kernel, kernel_variance = make_cosine(ref_var, T=T)
elif args.scheduler == 'geo':
    kernel, kernel_variance = make_geometric(ref_var, T=T)
elif args.scheduler == 'molchan':
    if h == 666:
        h = estimate_hurst(molchan_variance, ts, data_var, ref_var)
    kernel, kernel_variance = make_molchan_golosov(ref_var, h, T)
elif args.scheduler == 'riemann':
    if h == 666:
        h = estimate_hurst(riemann_variance, ts, data_var, ref_var)
    kernel, kernel_variance = make_riemann_liouville(ref_var, h, T)
elif args.scheduler == 'riemann_x_lin':
    kernel, kernel_variance = make_riemann_x_lin(ref_var, h, T=T)
else:
    kernel, kernel_variance = make_riemann_x_geo(ref_var, h, T=T)

vmodel = (kernel_variance, ref_var)
is_fbm = args.scheduler in ['molchan', 'riemann', 'riemann_x_lin', 'riemann_x_geo']


# Integrator
@jax.jit
@jax.vmap
def integrator(key_, init):
    if args.integrator == 'ev':
        return euler_volterra(key_, init, ts, score, vmodel, proj_last=args.proj_last)
    elif args.integrator == 'em':
        return euler_maruyama(key_, init, ts, score, vmodel, kernel, mid_rule=False, proj_last=args.proj_last)
    elif args.integrator == 'emm':
        return euler_maruyama(key_, init, ts, score, vmodel, kernel, mid_rule=True, proj_last=args.proj_last)
    else:
        return ddpm(key_, init, ts, score, vmodel, proj_last=args.proj_last)


# MC loop
batch_size = args.vmap_batch
nchunks = args.num_mcs // batch_size
ys = np.zeros((nchunks * batch_size, nsteps + 1, d))
zs = np.zeros((nchunks * batch_size, nsteps + 1, d))
proj_samples = np.zeros((nchunks * batch_size, d))

for i in range(nchunks):
    key_chunk = jnp.asarray(np.load('rnd_keys.npy'))[i]
    key_init, key_sim = jax.random.split(key_chunk)
    keys_init = jax.random.split(key_init, num=batch_size)
    keys_sim = jax.random.split(key_sim, num=batch_size)

    inits = sample_ref(keys_init)
    id_l, id_u = i * batch_size, (i + 1) * batch_size
    if args.proj_last:
        ys[id_l:id_u], zs[id_l:id_u], proj_samples[id_l:id_u] = integrator(keys_sim, inits)
    else:
        ys[id_l:id_u], zs[id_l:id_u] = integrator(keys_sim, inits)

# save as npz
filename = (f'{args.integrator}-{args.nsteps}-{args.scheduler}-{args.H}-{ref_var}-'
            f'{"true_ref" if args.true_ref else "common_ref"}.npz')
results = dict(zs=zs, ts=ts, h=h, ref_var=ref_var, half_width=half_width)
if is_fbm:
    results['ys'] = ys
if args.proj_last:
    results['proj_samples'] = proj_samples
np.savez_compressed('./checkerboard/results/' + filename, **results)
print('bingo')
