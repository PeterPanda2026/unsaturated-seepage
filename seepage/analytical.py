"""
Analytical solutions used to verify the numerical solver.

All the unsaturated solutions use the Gardner exponential model, for
which the Kirchhoff-type transformation u = exp(alpha h) turns the Richards
equation into the *linear* advection-diffusion equation

    du/dt = D (lap(u) + alpha du/dz),     D = Ks / (alpha (theta_s - theta_r))

(z upward), which can be solved by separation of variables.
"""
import numpy as np
from scipy.optimize import brentq


def infiltration_1d(z, t, L, alpha, Ks, theta_r, theta_s, qA, qB, n_terms=400):
    """Exact transient 1-D infiltration toward a water table (Gardner soil).

    1-D vertical column 0 <= z <= L (z upward), water table (h = 0) at z = 0.
    Initially steady state with surface infiltration qA; at t = 0 the surface
    flux changes to qB (infiltration positive). Returns pressure head h(z, t).
    """
    z = np.asarray(z, dtype=float)
    a = 0.5 * alpha
    D = Ks / (alpha * (theta_s - theta_r))
    # eigenvalues: lam cos(lam L) + (alpha/2) sin(lam L) = 0  (tan(lam L) = -2 lam/alpha)
    f = lambda lam: lam * np.cos(lam * L) + a * np.sin(lam * L)
    lams = np.array([brentq(f, ((k - 0.5) * np.pi + 1e-12) / L, (k * np.pi - 1e-12) / L,
                            xtol=1e-14, rtol=1e-15, maxiter=200)
                     for k in range(1, n_terms + 1)])
    sL, cL = np.sin(lams * L), np.cos(lams * L)

    def I(b):  # int_0^L exp(b z) sin(lam z) dz
        return (np.exp(b * L) * (b * sL - lams * cL) + lams) / (b * b + lams * lams)

    norm = 0.5 * L - np.sin(2 * lams * L) / (4 * lams)
    c = 2.0 * (qA - qB) / Ks * 0.5 * (I(a) - I(-a)) / norm
    decay = np.exp(-D * (lams ** 2 + a * a) * t)
    w = np.exp(-a * z) * (np.sin(np.outer(z.ravel(), lams)) @ (c * decay)).reshape(z.shape)
    u = qB / Ks + (1.0 - qB / Ks) * np.exp(-alpha * z) + w
    return np.log(np.maximum(u, 1e-300)) / alpha


def infiltration_1d_steady(z, alpha, Ks, q):
    """Steady 1-D profile above a water table at z = 0 with surface flux q."""
    u = q / Ks + (1.0 - q / Ks) * np.exp(-alpha * np.asarray(z, dtype=float))
    return np.log(u) / alpha


def unsaturated_2d(x, z, t, a, L, alpha, Ks, theta_r, theta_s, hr, n_terms=400):
    """Exact 2-D transient/steady unsaturated flow in a rectangle (Gardner soil).

    Rectangle 0<=x<=a, 0<=z<=L (z upward). h = hr on the bottom and both sides;
    on the top h = (1/alpha) ln[ur + (1 - ur) sin(pi x / a)], ur = exp(alpha hr).
    Initial condition h = hr everywhere. ``t=None`` (or inf) gives the steady
    state. Returns h(x, z, t).
    """
    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)
    ur = np.exp(alpha * hr)
    beta = np.pi / a
    gam = np.sqrt(0.25 * alpha ** 2 + beta ** 2)
    amp = np.exp(0.5 * alpha * L) * (1.0 - ur)
    psi = amp * np.sinh(gam * z) / np.sinh(gam * L)
    if t is not None and np.isfinite(t):
        D = Ks / (alpha * (theta_s - theta_r))
        k = np.arange(1, n_terms + 1)
        mu = k * np.pi / L
        b = 2.0 * mu * (-1.0) ** k * amp / (L * (gam ** 2 + mu ** 2))
        coef = b * np.exp(-D * (gam ** 2 + mu ** 2) * t)
        psi = psi + (np.sin(np.outer(z.ravel(), mu)) @ coef).reshape(z.shape)
    u = ur + np.sin(beta * x) * np.exp(-0.5 * alpha * z) * psi
    return np.log(np.maximum(u, 1e-300)) / alpha


def unsaturated_2d_top_head(x, a, alpha, hr):
    ur = np.exp(alpha * hr)
    return np.log(ur + (1.0 - ur) * np.sin(np.pi * np.asarray(x) / a)) / alpha


def dam_discharge_exact(K, H1, H2, L):
    """Exact discharge through a rectangular dam: q = K (H1^2 - H2^2) / (2 L).
    The Dupuit formula is exact for this geometry, including the free
    surface and seepage face (classical result of seepage theory)."""
    return K * (H1 ** 2 - H2 ** 2) / (2.0 * L)


def unsaturated_3d(x, y, z, t, a, b, L, alpha, Ks, theta_r, theta_s, hr, n_terms=400):
    """Exact 3-D transient/steady unsaturated flow in a box (Gardner soil).

    Box 0<=x<=a, 0<=y<=b, 0<=z<=L (z upward). h = hr on the base and the four
    sides; on the top h = (1/alpha) ln[ur + (1 - ur) sin(pi x/a) sin(pi y/b)],
    ur = exp(alpha hr). Initial condition h = hr. ``t=None`` gives the steady
    state. Same derivation as ``unsaturated_2d`` with the single Fourier mode
    sin(pi x/a) sin(pi y/b), i.e. beta^2 = (pi/a)^2 + (pi/b)^2.
    """
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    ur = np.exp(alpha * hr)
    gam = np.sqrt(0.25 * alpha ** 2 + (np.pi / a) ** 2 + (np.pi / b) ** 2)
    amp = np.exp(0.5 * alpha * L) * (1.0 - ur)
    psi = amp * np.sinh(gam * z) / np.sinh(gam * L)
    if t is not None and np.isfinite(t):
        D = Ks / (alpha * (theta_s - theta_r))
        k = np.arange(1, n_terms + 1)
        mu = k * np.pi / L
        coef = 2.0 * mu * (-1.0) ** k * amp / (L * (gam ** 2 + mu ** 2)) * np.exp(-D * (gam ** 2 + mu ** 2) * t)
        psi = psi + (np.sin(np.outer(z.ravel(), mu)) @ coef).reshape(z.shape)
    u = ur + np.sin(np.pi * x / a) * np.sin(np.pi * y / b) * np.exp(-0.5 * alpha * z) * psi
    return np.log(np.maximum(u, 1e-300)) / alpha


def unsaturated_3d_top_head(x, y, a, b, alpha, hr):
    ur = np.exp(alpha * hr)
    return np.log(ur + (1.0 - ur) * np.sin(np.pi * np.asarray(x) / a) * np.sin(np.pi * np.asarray(y) / b)) / alpha
