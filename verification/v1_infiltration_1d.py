"""
Verification 1 - 1-D transient infiltration toward a water table,
compared with an exact series solution (Gardner soil).

100 cm column above a water table (h = 0 at the base). Initially at steady
state under a surface infiltration rate qA = 0.1 cm/h; at t = 0 the rate is
raised to qB = 0.9 cm/h. Gardner soil, alpha = 0.1 1/cm, Ks = 1 cm/h,
theta_s = 0.40, theta_r = 0.06.

Checks: pointwise pressure-head error, convergence under refinement of
dz and dt together, and global mass balance.
"""
import time

from common import RESULTS, np, observed_order, plt, report, save_json

from seepage import BC, Gardner, Grid, RichardsSolver
from seepage.analytical import infiltration_1d, infiltration_1d_steady

P = dict(L=100.0, alpha=0.1, Ks=1.0, theta_r=0.06, theta_s=0.40, qA=0.1, qB=0.9)
T_OUT = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0]  # hours


def simulate(nz, dt):
    soil = Gardner(P["theta_r"], P["theta_s"], P["alpha"], P["Ks"])
    g = Grid.column(P["L"], nz)
    s = RichardsSolver(g, soil, bcs={"bottom": BC.head(0.0), "top": BC.flux(P["qB"])})
    h0 = infiltration_1d_steady(g.z, P["alpha"], P["Ks"], P["qA"])
    r = s.run(h0, T_OUT[-1], dt, t_out=T_OUT, dt_max=dt, tol=1e-7)
    return g, r


def run(plot=True):
    grids = [(25, 0.04), (50, 0.02), (100, 0.01), (200, 0.005)]
    rows = []
    finest = None
    for nz, dt in grids:
        t0 = time.time()
        g, r = simulate(nz, dt)
        err = np.array([np.abs(h - infiltration_1d(g.z, t, **P)).max()
                        for t, h in zip(r.times, r.h)])
        rms = np.sqrt(np.mean([(h - infiltration_1d(g.z, t, **P)) ** 2
                               for t, h in zip(r.times, r.h)]))
        rows.append(dict(nz=nz, dz=P["L"] / nz, dt=dt, max_err=err.max(), rms_err=rms,
                         max_err_by_time=err, mb_ratio=r.mass_balance_ratio,
                         cpu_s=time.time() - t0))
        print(f"  nz={nz:4d} dt={dt:.4f} h  max|err|={err.max():.4f} cm  rms={rms:.4f} cm  "
              f"MB ratio={r.mass_balance_ratio:.8f}  ({time.time() - t0:.1f} s)")
        finest = (g, r)

    dz = [r_["dz"] for r_ in rows]
    emax = [r_["max_err"] for r_ in rows]
    erms = [r_["rms_err"] for r_ in rows]
    order_rms = observed_order(erms, dz)
    h_range = abs(infiltration_1d_steady(P["L"], P["alpha"], P["Ks"], P["qA"]))
    print(f"  observed order (rms): {np.round(order_rms, 2)}; head range = {h_range:.2f} cm")

    if plot:
        g, r = finest
        zf = np.linspace(0, P["L"], 401)
        fig, ax = plt.subplots(1, 2, figsize=(11, 5))
        for k, (t, h) in enumerate(zip(r.times, r.h)):
            c = f"C{k}"
            ax[0].plot(infiltration_1d(zf, t, **P), zf, "-", color=c, label=f"analytical t={t:g} h")
            ax[0].plot(h[::8], g.z[::8], "o", mfc="none", color=c, ms=5)
        ax[0].plot(infiltration_1d_steady(zf, P["alpha"], P["Ks"], P["qA"]), zf, "k--", lw=1,
                   label="initial (qA steady)")
        ax[0].set_xlabel("pressure head h [cm]")
        ax[0].set_ylabel("elevation above water table z [cm]")
        ax[0].set_title("1-D infiltration: lines exact, symbols FV (dz=0.5 cm)")
        ax[0].legend(fontsize=8)
        ax[1].loglog(dz, emax, "o-", label="max |error|")
        ax[1].loglog(dz, erms, "s-", label="RMS error")
        ax[1].loglog(dz, erms[0] * (np.array(dz) / dz[0]) ** 1, "k:", label="slope 1")
        ax[1].loglog(dz, erms[0] * (np.array(dz) / dz[0]) ** 2, "k--", label="slope 2")
        ax[1].set_xlabel("dz [cm]  (dt refined together with dz)")
        ax[1].set_ylabel("pressure-head error [cm]")
        ax[1].set_title("Convergence")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(f"{RESULTS}/v1_infiltration_1d.png", dpi=130)
        plt.close(fig)

    checks = [
        (f"finest-grid max error {emax[-1]:.4f} cm < 0.25% of head range ({0.0025 * h_range:.3f} cm)",
         emax[-1] < 0.0025 * h_range),
        ("error decreases monotonically with refinement", bool(np.all(np.diff(erms) < 0))),
        (f"observed convergence order (RMS) >= 0.9 on last refinement ({order_rms[-1]:.2f})",
         order_rms[-1] >= 0.9),
        ("mass balance ratio within 1e-6 of 1 on all grids",
         all(abs(r_["mb_ratio"] - 1) < 1e-6 for r_ in rows)),
    ]
    ok = report("V1 1-D transient infiltration (exact solution)", checks)
    save_json("v1_infiltration_1d", dict(params=P, rows=rows, order_rms=order_rms,
                                           checks=checks, passed=ok))
    return ok


if __name__ == "__main__":
    run()
