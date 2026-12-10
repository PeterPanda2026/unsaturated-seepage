"""
Verification 2 - 2-D transient and steady unsaturated flow, compared with
an exact series solution (Gardner soil).

Square a x L = 15.24 m x 15.24 m, Gardner soil (alpha = 0.164 1/m,
Ks = 0.1 m/d, theta_s = 0.45, theta_r = 0.15). Initially h = hr = -15.24 m
everywhere; h = hr is held on the base and both sides while the top is
raised to h = (1/alpha) ln[ur + (1-ur) sin(pi x/a)] (saturated at mid-span).

Checks: transient pressure-head error at several times, steady state error
and its spatial convergence order (expected ~2 for the FV scheme).
"""
import time

from common import RESULTS, np, observed_order, plt, report, save_json

from seepage import BC, Gardner, Grid, RichardsSolver
from seepage.analytical import unsaturated_2d, unsaturated_2d_top_head

P = dict(a=15.24, L=15.24, alpha=0.164, Ks=0.1, theta_r=0.15, theta_s=0.45, hr=-15.24)
T_OUT = [1.0, 3.0, 10.0]  # days


def make_solver(n):
    soil = Gardner(P["theta_r"], P["theta_s"], P["alpha"], P["Ks"])
    g = Grid.uniform(P["a"], P["L"], n, n)
    top = BC.head(lambda x, z, t: unsaturated_2d_top_head(x, P["a"], P["alpha"], P["hr"]))
    bcs = {"left": BC.head(P["hr"]), "right": BC.head(P["hr"]),
           "bottom": BC.head(P["hr"]), "top": top}
    return g, RichardsSolver(g, soil, bcs=bcs)


def run(plot=True):
    # ---- transient, dz and dt refined together
    trans = []
    for n, dt in [(10, 0.08), (20, 0.04), (40, 0.02)]:
        t0 = time.time()
        g, s = make_solver(n)
        r = s.run(np.full(g.n, P["hr"]), T_OUT[-1], dt, t_out=T_OUT, dt_max=dt, tol=1e-7)
        e = [np.abs(h - unsaturated_2d(g.x, g.z, t, **P)).max() for t, h in zip(r.times, r.h)]
        rms = np.sqrt(np.mean([(h - unsaturated_2d(g.x, g.z, t, **P)) ** 2
                               for t, h in zip(r.times, r.h)]))
        trans.append(dict(n=n, dx=P["a"] / n, dt=dt, max_err_by_time=e, max_err=max(e),
                          rms_err=rms, mb_ratio=r.mass_balance_ratio, cpu_s=time.time() - t0))
        print(f"  transient {n}x{n} dt={dt}: max|err| by time {np.round(e, 4)} m, rms={rms:.4f} m, "
              f"MB ratio={r.mass_balance_ratio:.8f} ({time.time() - t0:.1f} s)")
        last_trans = (g, r)
    order_t = observed_order([t["rms_err"] for t in trans], [t["dx"] for t in trans])

    # ---- steady state
    steady = []
    for n in [10, 20, 40, 80]:
        t0 = time.time()
        g, s = make_solver(n)
        h, info = s.solve_steady(np.full(g.n, P["hr"]), dt0=0.1)
        err = h - unsaturated_2d(g.x, g.z, None, **P)
        steady.append(dict(n=n, dx=P["a"] / n, max_err=np.abs(err).max(),
                           rms_err=np.sqrt(np.mean(err ** 2)), cpu_s=time.time() - t0))
        print(f"  steady {n}x{n}: max|err|={np.abs(err).max():.5f} m  rms={steady[-1]['rms_err']:.5f} m "
              f"({info['pseudo_steps']} pseudo-steps, {time.time() - t0:.1f} s)")
        last_steady = (g, h)
    order_s = observed_order([s_["rms_err"] for s_ in steady], [s_["dx"] for s_ in steady])
    print(f"  observed order transient (rms): {np.round(order_t, 2)}  steady (rms): {np.round(order_s, 2)}")

    if plot:
        fig, ax = plt.subplots(1, 3, figsize=(16, 5))
        g, h = last_steady
        xf = np.linspace(0, P["a"], 201)
        zf = np.linspace(0, P["L"], 201)
        Xf, Zf = np.meshgrid(xf, zf)
        levels = np.linspace(P["hr"], 0, 11)
        ax[0].contour(Xf, Zf, unsaturated_2d(Xf, Zf, None, **P), levels=levels, colors="k", linewidths=1)
        ax[0].contour(g.xc, g.zc, g.as2d(h), levels=levels, colors="r", linestyles="--", linewidths=1)
        ax[0].set_title("Steady h: black analytical, red dashed FV 80x80")
        ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("z [m]"); ax[0].set_aspect("equal")
        g, r = last_trans
        i_mid = g.nx // 2
        for k, (t, hh) in enumerate(zip(r.times, r.h)):
            ax[1].plot(unsaturated_2d(np.full_like(zf, g.xc[i_mid]), zf, t, **P), zf, f"C{k}-",
                       label=f"analytical t={t:g} d")
            ax[1].plot(g.as2d(hh)[:, i_mid], g.zc, f"C{k}o", mfc="none", ms=4)
        ax[1].set_title(f"Transient h at x={g.xc[i_mid]:.2f} m (symbols FV 40x40)")
        ax[1].set_xlabel("h [m]"); ax[1].set_ylabel("z [m]"); ax[1].legend(fontsize=8)
        ax[2].loglog([s_["dx"] for s_ in steady], [s_["rms_err"] for s_ in steady], "o-", label="steady RMS")
        ax[2].loglog([t["dx"] for t in trans], [t["rms_err"] for t in trans], "s-", label="transient RMS (dt~dx)")
        dxs = np.array([s_["dx"] for s_ in steady])
        ax[2].loglog(dxs, steady[0]["rms_err"] * (dxs / dxs[0]) ** 2, "k--", label="slope 2")
        ax[2].set_xlabel("grid spacing [m]"); ax[2].set_ylabel("h error [m]"); ax[2].legend()
        ax[2].set_title("Convergence")
        fig.tight_layout()
        fig.savefig(f"{RESULTS}/v2_unsaturated_2d.png", dpi=130)
        plt.close(fig)

    hr = abs(P["hr"])
    checks = [
        (f"transient 40x40 max error {trans[-1]['max_err']:.4f} m < 1% of |hr| ({0.01 * hr:.3f} m)",
         trans[-1]["max_err"] < 0.01 * hr),
        (f"steady 80x80 max error {steady[-1]['max_err']:.5f} m < 0.1% of |hr|",
         steady[-1]["max_err"] < 0.001 * hr),
        (f"steady convergence order (RMS) ~ 2 on last refinement ({order_s[-1]:.2f})",
         1.7 <= order_s[-1] <= 2.3),
        ("transient error decreases with refinement",
         bool(np.all(np.diff([t["rms_err"] for t in trans]) < 0))),
        ("transient mass balance ratio within 1e-6 of 1",
         all(abs(t["mb_ratio"] - 1) < 1e-6 for t in trans)),
    ]
    ok = report("V2 2-D unsaturated flow (exact solution)", checks)
    save_json("v2_unsaturated_2d", dict(params=P, transient=trans, steady=steady, order_transient=order_t,
                                  order_steady=order_s, checks=checks, passed=ok))
    return ok


if __name__ == "__main__":
    run()
