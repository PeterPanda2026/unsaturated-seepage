"""
Verification 6 - soil-water characteristic curve (SWCC) models.

Models: van Genuchten-Mualem, Gardner, Haverkamp, Brooks-Corey (Burdine),
Fredlund-Xing (with Fredlund–Xing conductivity).

Part 1  Consistency of every model: C(h) equals d theta/dh (central
        differences), theta(0) = theta_s, K(0) = Ks, theta and K monotone in
        suction; Fredlund-Xing: theta(psi_max) = 0 (by construction of the
        model).
Part 2  The numerical Fredlund–Xing conductivity integral is
        checked against a closed form: for a Brooks-Corey SWCC (theta_r = 0)
        the FXH integral is exactly Kr = Se^(2 + 2/lambda).
Part 3  Brooks-Corey and Fredlund-Xing curves are least-squares fitted to the
        van Genuchten SWCC of the dry-soil benchmark (V3), and the dry-soil
        infiltration problem is solved with each model by BOTH the finite
        volume and the finite element solver: water balance must close and
        FV and FEM must agree on the wetting front.
"""
import time

from common import RESULTS, np, plt, report, save_json
from scipy.optimize import curve_fit

from seepage import (BC, BrooksCorey, FERichardsSolver, FredlundXing, Gardner, Grid, Haverkamp,
                     RichardsSolver, TriMesh, VanGenuchten)
from seepage.soil import fx_relative_conductivity
from v3_dry_soil_infiltration import L, SOIL as VG_DRY, T_END, front_elevation


def check_model(soil, h):
    """Return dict of consistency metrics on suction heads h (< 0)."""
    dh = 1e-5 * np.abs(h)
    num = (soil.theta(h + dh) - soil.theta(h - dh)) / (2 * dh)
    C = soil.C(h)
    # error normalised by the peak capacity: a pointwise relative error is
    # meaningless where d(theta) falls below the round-off of theta itself
    # (very dry or nearly saturated soil), the finite-difference reference
    # being pure noise there
    rel = np.abs(num - C) / C.max()
    s = np.sort(h)[::-1]  # increasing suction
    return dict(C_rel_err=float(rel.max()),
                theta0=float(soil.theta(0.0)), K0=float(soil.K(0.0)),
                theta_monotone=bool(np.all(np.diff(soil.theta(s)) <= 1e-15)),
                K_monotone=bool(np.all(np.diff(soil.K(s)) <= 1e-15 * soil.Ks)))


def fit_bc_fx():
    """Fit Brooks-Corey and Fredlund-Xing to the dry-soil van Genuchten SWCC."""
    psi = np.logspace(0, 3, 60)  # 1 - 1000 cm suction
    th = VG_DRY.theta(-psi)
    ths = VG_DRY.theta_s

    def bc_t(p, thr, hb, lam):
        return BrooksCorey(thr, ths, hb, lam, 1.0).theta(-p)

    pb, _ = curve_fit(bc_t, psi, th, p0=[0.1, 20.0, 1.0], bounds=([0, 1, 0.05], [0.3, 200, 5]))

    def fx_t(p, a, n, m):
        return FredlundXing(ths, a, n, m, 1.0, psi_r=1500.0, psi_max=1.02e7)._theta_psi(p)

    pf, _ = curve_fit(fx_t, psi, th, p0=[30.0, 2.0, 1.0], bounds=([1, 0.3, 0.1], [500, 10, 5]))
    r2 = lambda f: 1 - np.sum((f - th) ** 2) / np.sum((th - th.mean()) ** 2)
    return (dict(theta_r=pb[0], hb=pb[1], lam=pb[2], r2=r2(bc_t(psi, *pb))),
            dict(a=pf[0], n=pf[1], m=pf[2], r2=r2(fx_t(psi, *pf))))


def dry_soil_run(method, soil):
    bcs_fv = {"bottom": BC.head(-1000.0), "top": BC.head(-75.0)}
    if method == "FV":
        g = Grid.column(L, 100)
        s = RichardsSolver(g, soil, bcs=bcs_fv)
        z = g.z
        r = s.run(np.full(g.n, -1000.0), T_END, 10.0, dt_max=600.0, tol=1e-4, max_iter=50)
        return z, r.h[-1], r
    m = TriMesh.column(L, 100)
    s = FERichardsSolver(m, soil, bcs=[BC.head(-1000.0, where=lambda x, z: np.isclose(z, 0.0)),
                                       BC.head(-75.0, where=lambda x, z: np.isclose(z, L))])
    r = s.run(np.full(m.n, -1000.0), T_END, 10.0, dt_max=600.0, tol=1e-4, max_iter=50)
    col = np.isclose(m.x, 0.0)
    return m.z[col], r.h[-1][col], r


def run(plot=True):
    # ---------------- Part 1: model consistency
    bc_fit, fx_fit = fit_bc_fx()
    print(f"  Brooks-Corey fit to dry-soil vG SWCC: theta_r={bc_fit['theta_r']:.4f} hb={bc_fit['hb']:.2f} cm "
          f"lambda={bc_fit['lam']:.3f} (R2={bc_fit['r2']:.5f})")
    print(f"  Fredlund-Xing fit: a={fx_fit['a']:.2f} cm n={fx_fit['n']:.3f} m={fx_fit['m']:.3f} "
          f"(R2={fx_fit['r2']:.5f})")
    Ks = VG_DRY.Ks
    models = {
        "van Genuchten": VG_DRY,
        "Gardner": Gardner(0.102, 0.368, 0.0335, Ks),
        "Haverkamp": Haverkamp(0.075, 0.287, 1.611e6, 3.96, 0.00944, 1.175e6, 4.74),  # Haverkamp
        "Brooks-Corey": BrooksCorey(bc_fit["theta_r"], 0.368, bc_fit["hb"], bc_fit["lam"], Ks),
        "Fredlund-Xing": FredlundXing(0.368, fx_fit["a"], fx_fit["n"], fx_fit["m"], Ks,
                                      psi_r=1500.0, psi_max=1.02e7),
    }
    h = -np.logspace(-1, 5, 241)
    h = h[np.abs(h + models["Brooks-Corey"].hb) > 1e-3]  # avoid BC's kink (C is discontinuous there)
    part1 = {}
    for name, soil in models.items():
        part1[name] = check_model(soil, h)
        c = part1[name]
        print(f"  {name:14s}: max|C - dtheta/dh|/max C={c['C_rel_err']:.1e}  theta(0)={c['theta0']:.4f}  "
              f"K(0)={c['K0']:.3e}  monotone={c['theta_monotone'] and c['K_monotone']}")
    fx = models["Fredlund-Xing"]
    fx_end = float(fx.theta(-fx.psi_max))

    # ---------------- Part 2: FXH integrator vs closed form
    lam, hb = 0.6, 10.0
    th = lambda p: np.where(p > hb, (hb / np.maximum(p, hb)) ** lam, 1.0)
    dth = lambda p: np.where(p > hb, -lam / hb * (hb / np.maximum(p, hb)) ** (lam + 1), 0.0)
    psi, kr = fx_relative_conductivity(th, dth, hb, 1e12)
    sel = (psi > 1.5 * hb) & (psi < 1e5)
    fx_k_err = float(np.max(np.abs(kr[sel] / th(psi[sel]) ** (2 + 2 / lam) - 1)))
    print(f"  FXH integral on Brooks-Corey SWCC vs exact Se^(2+2/lambda): max rel err {fx_k_err:.1e}")

    # ---------------- Part 3: dry-soil infiltration with each model, FV and FE
    part3 = {}
    profiles = {}
    for name in ("van Genuchten", "Brooks-Corey", "Fredlund-Xing"):
        for method in ("FV", "FE"):
            t0 = time.time()
            z, hh, r = dry_soil_run(method, models[name])
            zf = front_elevation(z, hh)
            part3[(name, method)] = dict(front_z=zf, mb_ratio=r.mass_balance_ratio,
                                         infiltration=r.inflow_cum["top" if method == "FV" else 1],
                                         steps=r.n_steps, cpu_s=time.time() - t0)
            profiles[(name, method)] = (z, hh)
            print(f"  dry-soil problem, {name:14s} {method}: front z={zf:6.2f} cm  MB ratio={r.mass_balance_ratio:.6f}  "
                  f"infiltrated={part3[(name, method)]['infiltration']:.3f} cm ({time.time() - t0:.1f} s)")

    if plot:
        fig, ax = plt.subplots(1, 3, figsize=(17, 5))
        sp_ = np.logspace(-1, 5, 400)
        for k, (name, soil) in enumerate(models.items()):
            if name in ("Gardner", "Haverkamp"):
                continue
            ax[0].semilogx(sp_, soil.theta(-sp_), f"C{k}", label=name)
            ax[1].loglog(sp_, soil.K(-sp_), f"C{k}", label=name)
        ax[0].set_xlabel("suction [cm]"); ax[0].set_ylabel("theta [-]")
        ax[0].set_title("SWCC: BC and FX fitted to the dry-soil vG soil"); ax[0].legend()
        ax[1].set_xlabel("suction [cm]"); ax[1].set_ylabel("K [cm/s]"); ax[1].set_ylim(1e-14, 1e-1)
        ax[1].set_title("Conductivity (Mualem / Burdine / FXH)"); ax[1].legend()
        for k, name in enumerate(("van Genuchten", "Brooks-Corey", "Fredlund-Xing")):
            for method, ls in (("FV", "-"), ("FE", "--")):
                z, hh = profiles[(name, method)]
                ax[2].plot(hh, z, ls, color=f"C{[0, 3, 4][k]}", label=f"{name} {method}")
        ax[2].set_xlabel("h [cm]"); ax[2].set_ylabel("z [cm]")
        ax[2].set_title("Dry-soil infiltration problem, t = 1 d"); ax[2].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{RESULTS}/v6_swcc_models.png", dpi=130)
        plt.close(fig)

    checks = []
    for name, c in part1.items():
        soil = models[name]
        checks.append((f"{name}: C = dtheta/dh (max err / max C = {c['C_rel_err']:.1e} < 1e-6), theta(0)=theta_s, "
                       f"K(0)=Ks, monotone",
                       c["C_rel_err"] < 1e-6 and abs(c["theta0"] - soil.theta_s) < 1e-12
                       and abs(c["K0"] / soil.Ks - 1) < 1e-9 and c["theta_monotone"] and c["K_monotone"]))
    checks += [
        (f"Fredlund-Xing theta(psi_max) = 0 ({fx_end:.1e})", abs(fx_end) < 1e-12),
        (f"FXH integral reproduces exact Brooks-Corey result (max rel err {fx_k_err:.1e} < 1e-6)", fx_k_err < 1e-6),
        (f"Brooks-Corey and Fredlund-Xing fit the vG SWCC (R2 = {bc_fit['r2']:.4f}, {fx_fit['r2']:.4f} > 0.99)",
         bc_fit["r2"] > 0.99 and fx_fit["r2"] > 0.99),
    ]
    for name in ("van Genuchten", "Brooks-Corey", "Fredlund-Xing"):
        a, b = part3[(name, "FV")], part3[(name, "FE")]
        checks += [
            (f"{name}: water balance closes in FV and FE (|MB-1| < 1e-4)",
             abs(a["mb_ratio"] - 1) < 1e-4 and abs(b["mb_ratio"] - 1) < 1e-4),
            (f"{name}: FV and FE wetting fronts agree within 1 cm ({a['front_z'] - b['front_z']:+.2f} cm)",
             abs(a["front_z"] - b["front_z"]) < 1.0),
        ]
    ok = report("V6 SWCC models (vG, Gardner, Haverkamp, Brooks-Corey, Fredlund-Xing)", checks)
    save_json("v6_swcc_models", dict(bc_fit=bc_fit, fx_fit=fx_fit, part1=part1, fx_theta_at_psi_max=fx_end,
                                     fx_k_err=fx_k_err, part3={f"{k[0]} {k[1]}": v for k, v in part3.items()},
                                     checks=checks, passed=ok))
    return ok


if __name__ == "__main__":
    run()
