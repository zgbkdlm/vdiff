"""
Tedious calculus. Used for derivations and also unit tests.
"""
import sympy as sp

tau, s, u, T, H, q = sp.symbols('tau s u T H q', positive=True)
half = sp.S.Half


def riemann_kernel(t, r):
    return (t - r) ** (H - half) / sp.gamma(H + half)


def integrate(f):
    x, y = sp.symbols('x y', positive=True)
    I = sp.integrate(f.subs({u: s + u, T: s + y}), (u, 0, x), meijerg=True)
    I = sp.simplify(I).replace(sp.exp_polar, sp.exp)
    return I.subs({x: tau - s, y: T - s})


def riemann_x_lin():
    a, b = sp.symbols('a b', positive=True)

    def theta(t):
        return q * (a + b * (T - t)) ** half

    I = integrate((u - s) ** (H - half) / theta(u))
    varphi = theta(tau) * riemann_kernel(tau, s) + q ** 2 * b / (2 * sp.gamma(H + half)) * I
    print(sp.powsimp(varphi))


def riemann_x_geo():
    lam = sp.symbols('lambda', positive=True)

    def theta(t):
        return q * sp.exp(lam * (T - t))

    I = integrate((u - s) ** (H - half) * theta(u))
    varphi = theta(tau) * riemann_kernel(tau, s) + lam / sp.gamma(H + half) * I
    print(sp.powsimp(varphi))

    x = sp.symbols('x', positive=True)
    k = sp.symbols('k', integer=True, nonnegative=True)
    c = lam ** (half - H) * theta(tau) / sp.gamma(H + half)
    g = sp.simplify(varphi.subs(s, tau - s / lam) / c)
    series = sp.gamma(H + half) * s ** (2 * H + k - 1) / sp.gamma(H + k + half)
    F = sp.summation(sp.integrate(series, (s, 0, x)), (k, 0, sp.oo))
    F = F + sp.integrate((g - s ** (H - half)) * g, (s, 0, x), manual=True)
    V = c ** 2 / lam * (F.subs(x, lam * tau) - F.subs(x, lam * (tau - u)))
    print(sp.simplify(V))


def molchan_variance(rough):
    chi = sp.symbols('chi', positive=True)
    h = H if rough else half + sp.symbols('a', positive=True)
    a, b = (h + half, 1 - 2 * h) if rough else (h - half, 2 - 2 * h)

    def reg(y, z, x):
        return sp.betainc_regularized(y, z, 0, x)

    def by_parts(n, dg):
        dg = sp.powsimp(dg)
        if n == 0:
            return sp.hyperexpand(sp.integrate(dg, (u, chi, 1), meijerg=True).replace(sp.exp_polar, sp.exp))
        g = sp.integrate(dg, u)
        rest = sum(by_parts(n - 1, n * sp.diff(reg(a, b, u), u) * gi) for gi in sp.Add.make_args(sp.expand_mul(g)))
        return g.subs(u, 1) - reg(a, b, chi) ** n * g.subs(u, chi) - rest

    I1 = by_parts(0, u ** (2 * h - 1) * (1 - u) ** (1 - 2 * h))
    I2 = by_parts(1, u ** (h - half))
    I3 = by_parts(2, (1 - u) ** (2 * h - 1))

    J1 = sp.beta(2 * h, 2 - 2 * h) * (1 - reg(2 * h, 2 - 2 * h, chi))
    J2 = ((1 - chi ** (h + half) * reg(a, b, chi)) / (h + half)
          - sp.beta(h + half + a, b) * (1 - reg(h + half + a, b, chi)) / ((h + half) * sp.beta(a, b)))
    if rough:
        J4 = J2 / (h * sp.beta(a, b))
    else:
        J5 = ((1 - chi ** (h - half) * reg(a, b, chi)) / (h - half)
              - sp.beta(2 * h - 1, 2 - 2 * h) * (1 - reg(2 * h - 1, 2 - 2 * h, chi)) / ((h - half) * sp.beta(a, b)))
        J4 = (J5 - J2) / (h * sp.beta(a, b))
    J3 = (1 - chi) ** (2 * h) * reg(a, b, chi) ** 2 / (2 * h) + J4

    for I, J in ((I1, J1), (I2, J2), (I3, J3)):
        print(I)
        print(sp.simplify((I - J).rewrite(sp.hyper)))


riemann_x_lin()
riemann_x_geo()
molchan_variance(True)
molchan_variance(False)
