"""
Soil hydraulic (constitutive) models for variably saturated flow.

Every model exposes the same interface, with pressure head ``h`` (negative in
the unsaturated zone, >= 0 when saturated):

    theta(h)  volumetric water content              [-]
    K(h)      hydraulic conductivity                [L/T]
    C(h)      specific moisture capacity d(theta)/dh [1/L]

Available models: VanGenuchten (-Mualem), Gardner (exponential),
Haverkamp, BrooksCorey (Burdine or Mualem K) and FredlundXing (with the
Fredlund–Xing K integral).

plus the attributes ``theta_s`` (saturated water content) and ``Ss`` (specific
storage, 1/L) used by the solver for the saturated storage term.

Units are whatever the user chooses, as long as they are consistent
(e.g. cm and s, or m and day).
"""
import numpy as np


class VanGenuchten:
    """van Genuchten retention curve with Mualem conductivity.

    Se(h) = [1 + (alpha |h|)^n]^(-m),          m = 1 - 1/n
    K(h)  = Ks Se^l [1 - (1 - Se^(1/m))^m]^2
    """

    def __init__(self, theta_r, theta_s, alpha, n, Ks, l=0.5, Ss=0.0, name="van Genuchten"):
        if n <= 1.0:
            raise ValueError("van Genuchten n must be > 1")
        self.theta_r = float(theta_r)
        self.theta_s = float(theta_s)
        self.alpha = float(alpha)
        self.n = float(n)
        self.m = 1.0 - 1.0 / self.n
        self.Ks = float(Ks)
        self.l = float(l)
        self.Ss = float(Ss)
        self.name = name

    def _x(self, h):
        """(alpha*|h|)^n for h<0, 0 for h>=0."""
        ah = self.alpha * np.abs(np.minimum(np.asarray(h, dtype=float), 0.0))
        return ah, ah ** self.n

    def Se(self, h):
        _, x = self._x(h)
        return (1.0 + x) ** (-self.m)

    def theta(self, h):
        return self.theta_r + (self.theta_s - self.theta_r) * self.Se(h)

    def K(self, h):
        _, x = self._x(h)
        Se = (1.0 + x) ** (-self.m)
        # 1 - Se^(1/m) = x/(1+x): written this way to avoid cancellation near saturation
        inner = 1.0 - (x / (1.0 + x)) ** self.m
        return self.Ks * Se ** self.l * inner ** 2

    def C(self, h):
        ah, x = self._x(h)
        return ((self.theta_s - self.theta_r) * self.alpha * self.m * self.n
                * ah ** (self.n - 1.0) * (1.0 + x) ** (-self.m - 1.0))


class Gardner:
    """Gardner exponential model, as used by many analytical solutions.

    theta(h) = theta_r + (theta_s - theta_r) exp(alpha h)
    K(h)     = Ks exp(alpha h)                     (h < 0)
    """

    def __init__(self, theta_r, theta_s, alpha, Ks, Ss=0.0, name="Gardner"):
        self.theta_r = float(theta_r)
        self.theta_s = float(theta_s)
        self.alpha = float(alpha)
        self.Ks = float(Ks)
        self.Ss = float(Ss)
        self.name = name

    def _u(self, h):
        return np.exp(self.alpha * np.minimum(np.asarray(h, dtype=float), 0.0))

    def theta(self, h):
        return self.theta_r + (self.theta_s - self.theta_r) * self._u(h)

    def K(self, h):
        return self.Ks * self._u(h)

    def C(self, h):
        h = np.asarray(h, dtype=float)
        return np.where(h < 0.0, (self.theta_s - self.theta_r) * self.alpha * self._u(h), 0.0)


class Haverkamp:
    """Haverkamp empirical model.

    theta(h) = theta_r + (theta_s - theta_r) A / (A + |h|^B)
    K(h)     = Ks Ak / (Ak + |h|^gamma)
    """

    def __init__(self, theta_r, theta_s, A, B, Ks, Ak, gamma, Ss=0.0, name="Haverkamp"):
        self.theta_r, self.theta_s = float(theta_r), float(theta_s)
        self.A, self.B = float(A), float(B)
        self.Ks, self.Ak, self.gamma = float(Ks), float(Ak), float(gamma)
        self.Ss = float(Ss)
        self.name = name

    def _a(self, h):
        return np.abs(np.minimum(np.asarray(h, dtype=float), 0.0))

    def theta(self, h):
        a = self._a(h)
        return self.theta_r + (self.theta_s - self.theta_r) * self.A / (self.A + a ** self.B)

    def K(self, h):
        a = self._a(h)
        return self.Ks * self.Ak / (self.Ak + a ** self.gamma)

    def C(self, h):
        a = self._a(h)
        return ((self.theta_s - self.theta_r) * self.A * self.B * a ** (self.B - 1.0)
                / (self.A + a ** self.B) ** 2)


class BrooksCorey:
    """Brooks–Corey retention curve with Burdine or Mualem conductivity.

    Se(h) = (hb / |h|)^lam   for |h| > hb  (hb > 0: air-entry head),  1 otherwise
    K(h)  = Ks Se^(3 + 2/lam)          (Burdine, default)
    K(h)  = Ks Se^(l + 2 + 2/lam)      (Mualem, l = 0.5)
    """

    def __init__(self, theta_r, theta_s, hb, lam, Ks, conductivity="burdine", l=0.5, Ss=0.0,
                 name="Brooks-Corey"):
        if hb <= 0 or lam <= 0:
            raise ValueError("Brooks-Corey hb and lambda must be > 0")
        self.theta_r, self.theta_s = float(theta_r), float(theta_s)
        self.hb, self.lam, self.Ks = float(hb), float(lam), float(Ks)
        if conductivity == "burdine":
            self.eta = 3.0 + 2.0 / self.lam
        elif conductivity == "mualem":
            self.eta = l + 2.0 + 2.0 / self.lam
        else:
            raise ValueError("conductivity must be 'burdine' or 'mualem'")
        self.Ss = float(Ss)
        self.name = name

    def _s(self, h):
        return np.maximum(-np.asarray(h, dtype=float), 0.0)  # suction head

    def Se(self, h):
        s = self._s(h)
        return np.where(s > self.hb, (self.hb / np.maximum(s, self.hb)) ** self.lam, 1.0)

    def theta(self, h):
        return self.theta_r + (self.theta_s - self.theta_r) * self.Se(h)

    def K(self, h):
        return self.Ks * self.Se(h) ** self.eta

    def C(self, h):
        s = self._s(h)
        sc = np.maximum(s, self.hb)
        return np.where(s > self.hb, (self.theta_s - self.theta_r) * self.lam / self.hb
                        * (self.hb / sc) ** (self.lam + 1.0), 0.0)


def fx_relative_conductivity(theta, dtheta_dpsi, psi_aev, psi_max, n_points=4000):
    """Fredlund–Xing relative conductivity, evaluated by
    numerical integration of the SWCC:

        Kr(psi) = int_{ln psi}^{b} [theta(e^y) - theta(psi)] / e^y * theta'(e^y) dy
                  / (same integral from ln psi_aev),           b = ln psi_max

    theta(psi), dtheta_dpsi(psi): retention curve and its derivative as
    functions of suction psi >= 0. Returns (psi grid, Kr on the grid);
    Kr = 1 for psi <= psi_aev.
    """
    y = np.linspace(np.log(psi_aev), np.log(psi_max), n_points)
    psi = np.exp(y)
    th = theta(psi)
    w = dtheta_dpsi(psi) / psi  # theta'(e^y) / e^y   (<= 0)

    def tail(f):  # int_{y_j}^{b} f dy for every j (trapezoid, from the top)
        seg = 0.5 * (f[1:] + f[:-1]) * np.diff(y)
        return np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])

    num = tail(th * w) - th * tail(w)
    kr = np.clip(num / num[0], 0.0, 1.0)
    return psi, kr


class FredlundXing:
    """Fredlund–Xing SWCC with the Fredlund–Xing
    conductivity function.

    theta(psi) = Cc(psi) theta_s / [ln(e + (psi/a)^n)]^m,       psi = -h (suction)
    Cc(psi)    = 1 - ln(1 + psi/psi_r) / ln(1 + psi_max/psi_r)
    Kr(psi)    = FXH integral of the SWCC (computed once, tabulated, and
                 interpolated in log space)

    a, psi_r, psi_max, psi_aev are heads in the model's length unit;
    psi_max corresponds to 10^6 kPa (= 1.02e5 m = 1.02e7 cm of water).
    theta_r is 0 by definition (theta -> 0 at psi_max).
    """

    def __init__(self, theta_s, a, n, m, Ks, psi_r, psi_max=1.02e5, psi_aev=None, Ss=0.0,
                 name="Fredlund-Xing"):
        self.theta_s, self.theta_r = float(theta_s), 0.0
        self.a, self.n, self.m = float(a), float(n), float(m)
        self.Ks, self.psi_r, self.psi_max = float(Ks), float(psi_r), float(psi_max)
        self.Ss = float(Ss)
        self.name = name
        self._lncr = np.log(1.0 + self.psi_max / self.psi_r)
        # lower limit of the FXH integral: air-entry suction (default: a
        # value well inside the near-saturated range of the curve)
        self.psi_aev = float(psi_aev) if psi_aev is not None else 1e-3 * self.a
        psi, kr = fx_relative_conductivity(self._theta_psi, self._dtheta_dpsi,
                                            self.psi_aev, self.psi_max)
        self._lnpsi = np.log(psi)
        self._lnkr = np.log(np.maximum(kr, 1e-300))

    def _theta_psi(self, psi):
        psi = np.asarray(psi, dtype=float)
        cc = 1.0 - np.log1p(psi / self.psi_r) / self._lncr
        x = (psi / self.a) ** self.n
        return cc * self.theta_s / np.log(np.e + x) ** self.m

    def _dtheta_dpsi(self, psi):
        psi = np.asarray(psi, dtype=float)
        cc = 1.0 - np.log1p(psi / self.psi_r) / self._lncr
        dcc = -1.0 / ((self.psi_r + psi) * self._lncr)
        x = (psi / self.a) ** self.n
        L = np.log(np.e + x)
        dx = self.n * x / np.maximum(psi, 1e-300)
        dG = -self.m * L ** (-self.m - 1.0) * dx / (np.e + x)
        return self.theta_s * (dcc * L ** (-self.m) + cc * dG)

    def _psi(self, h):
        return np.clip(-np.asarray(h, dtype=float), 0.0, self.psi_max)

    def theta(self, h):
        return self._theta_psi(self._psi(h))

    def C(self, h):
        h = np.asarray(h, dtype=float)
        return np.where(h < 0.0, -self._dtheta_dpsi(self._psi(h)), 0.0)

    def K(self, h):
        psi = self._psi(h)
        lnpsi = np.log(np.maximum(psi, self.psi_aev))
        return self.Ks * np.exp(np.interp(lnpsi, self._lnpsi, self._lnkr))
