r"""
plot the condition \Bigl(\frac{T}{N}\Bigr)^{2\,H} + \frac{2^{2\,H+1}\,H}{c_H}\,\gamma \leq v^g_{N-1} (first row), and
\frac{v_0}{N^{2\,H}} + \frac{2^{2\,H+1}\,H}{c_H}\,\gamma \leq v^g_{N-1} with the common v_0 = v^g_0 (second row).
"""
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

jax.config.update('jax_enable_x64', True)
jax.config.update('jax_platforms', 'cpu')

plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'text.latex.preamble': r'\usepackage{amsmath,amsfonts}',
    'font.size': 21})

T = 1.
gamma = 1e-4
iota_min, iota_max = 0.01, 50.

hs = jnp.linspace(1e-3, 1. - 1e-3, 500)
dts = jnp.geomspace(1e-4, 2., 500)
meshes = jnp.meshgrid(hs, dts)
c_hs = (2 * hs * jax.scipy.special.gamma(1.5 - hs)
        / (jax.scipy.special.gamma(hs + 0.5) * jax.scipy.special.gamma(2 - 2 * hs)))
zetas = 2 ** (2 * hs + 1) * hs / c_hs
vs = meshes[1] ** (2 * meshes[0])

# The schedulers and their v^g_{N-1} as functions of T / N
labels = ['Constant\n' r'$g_t^2 = 1$',
          'Linear\n' r'$g_t^2 = 0.1 + 19.9 \, t$',
          'Linear\n' r'$g_t^2 = 2 \, t$',
          'Geometric\n' r'$g_t^2 \propto (50 \, / \, 0.01)^{2 \, t}$']
vgs = [meshes[1],
       0.1 * meshes[1] + 9.95 * meshes[1] ** 2,
       meshes[1] ** 2,
       iota_min ** 2 * (iota_max / iota_min) ** (2 * meshes[1]) - iota_min ** 2]
v0s = [T,
       0.1 * T + 9.95 * T ** 2,
       T ** 2,
       iota_min ** 2 * (iota_max / iota_min) ** (2 * T) - iota_min ** 2]

fig, axes = plt.subplots(nrows=2, ncols=4, sharex=True, sharey='row', figsize=(16, 8))
for col, label in enumerate(labels):
    axes[0, col].contourf(*meshes, vgs[col] - vs - zetas * gamma, levels=[0., jnp.inf], colors='grey', alpha=.7)
    axes[0, col].contourf(*meshes, vgs[col] - vs, levels=[0., jnp.inf], colors='none', hatches=['/'], hatchcolor='0.3')
    axes[0, col].contour(*meshes, vgs[col] - vs, levels=[0.], linewidths=1.5, colors='black', alpha=.7)
    axes[0, col].grid(linestyle='--', alpha=0.3, which='both')

    vv = v0s[col] * (meshes[1] / T) ** (2 * meshes[0])
    axes[1, col].contourf(*meshes, vgs[col] - vv - zetas * gamma, levels=[0., jnp.inf], colors='grey', alpha=.7)
    axes[1, col].contourf(*meshes, vgs[col] - vv, levels=[0., jnp.inf], colors='none', hatches=['/'], hatchcolor='0.3')
    axes[1, col].contour(*meshes, vgs[col] - vv, levels=[0.], linewidths=1.5, colors='black', alpha=.7)
    axes[1, col].grid(linestyle='--', alpha=0.3, which='both')

    axes[0, col].set_title(label)
    axes[1, col].set_xlabel(r'$H$')
axes[0, 0].set_xlim(0., 1.)
axes[0, 0].set_xticks([0., 0.5, 1.], labels=[r'$0$', r'$1 / 2$', r'$1$'])
axes[0, 0].set_yscale('log')
axes[0, 0].set_ylim(1e-4, 2)
axes[0, 0].set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1., 2.])
axes[0, 0].set_ylabel(r'$T\,/\,N$')
axes[1, 0].set_yscale('log')
axes[1, 0].set_ylim(1e-4, T)
axes[1, 0].set_ylabel(r'$1\,/\,N, \quad v_0^f=v^g_0$')
plt.tight_layout(pad=.1)
plt.savefig('region-frac-vs-common.pdf', transparent=True)
plt.show()
