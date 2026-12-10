"""
FEM verification 2 - 2-D transient and steady analytical
solution, P1 finite elements. Same problem and checks as v2_unsaturated_2d.py.
"""
import time

from common import RESULTS, np, observed_order, plt, report, save_json

from seepage import BC, FERichardsSolver, Gardner, TriMesh
from seepage.analytical import unsaturated_2d, unsaturated_2d_top_head
from v2_unsaturated_2d import P, T_OUT


def make_solver(n):
    soil = Gardner(P["theta_r"], P["theta_s"], P["alpha"], P["Ks"])
    m = TriMesh.rectangle(P["a"], P["L"], n, n)
    bcs = [BC.head(lambda x, z, t: unsaturated_2d_top_head(x, P["a"], P["alpha"], P["hr"]),
                   where=lambda x, z: np.isclose(z, P["L"])),
           BC.head(P["hr"])]  # remaining boundary (base and sides)
    return m, FERichardsSolver(m, soil, bcs=bcs)


def run(plot=True):
    trans = []
    for n, dt in [(10, 0.08), (20, 0.04), (40, 0.02)]:
        t0 = time.time()
        m, s = make_solver(n)
        r = s.run(np.full(m.n, P["hr"]), T_OUT[-1], dt, t_out=T_OUT, dt_max=dt, tol=1e-7)
        errs = [h - unsaturated_2d(m.x, m.z, t, **P) for t, h in zip(r.times, r.h)]
        e = [np.abs(x).max() for x in errs]
        rms = np.sqrt(np.mean(np.square(errs)))
        trans.append(dict(n=n, dx=P["a"] / n, dt=dt, max_err_by_time=e, max_err=max(e), rms_err=rms,
                          mb_ratio=r.mass_balance_ratio, cpu_s=time.time() - t0))
        print(f"  FE transient {n}x{n}: max|err| by time {np.round(e, 4)} m, rms={rms:.4f} m, "
              f"MB ratio={r.mass_balance_ratio:.8f} ({time.time() - t0:.1f} s)")
        last_trans = (m, r)
    steady = []
    for n in [10, 20, 40, 80]:
        t0 = time.time()
        m, s = make_solver(n)
        h, info = s.solve_steady(np.full(m.n, P["hr"]), dt0=0.1)
        err = h - unsaturated_2d(m.x, m.z, None, **P)
        steady.append(dict(n=n, dx=P["a"] / n, max_err=np.abs(err).max(),
                           rms_err=np.sqrt(np.mean(err ** 2)), cpu_s=time.time() - t0))
        print(f"  FE steady {n}x{n}: max|err|={steady[-1]['max_err']:.5f} m  rms={steady[-1]['rms_err']:.5f} m "
              f"({time.time() - t0:.1f} s)")
        last_steady = (m, h)
    order_t = observed_order([t["rms_err"] for t in trans], [t["dx"] for t in trans])
    order_s = observed_order([s_["rms_err"] for s_ in steady], [s_["dx"] for s_ in steady])
    print(f"  observed order transient: {np.round(order_t, 2)}  steady: {np.round(order_s, 2)}")

    if plot:
        fig, ax = plt.subplots(1, 3, figsize=(16, 5))
        m, h = last_steady
        levels = np.linspace(P["hr"], 0, 11)
        xf = np.linspace(0, P["a"], 201)
        Xf, Zf = np.meshgrid(xf, xf)
        ax[0].contour(Xf, Zf, unsaturated_2d(Xf, Zf, None, **P), levels=levels, colors="k", linewidths=1)
        ax[0].tricontour(m.x, m.z, m.tri, h, levels=levels, colors="r", linestyles="--", linewidths=1)
        ax[0].set_title("Steady h: black analytical, red dashed FEM 80x80")
        ax[0].set_aspect("equal"); ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("z [m]")
        m, r = last_trans
        xm = P["a"] / 2
        col = np.isclose(m.x, xm)
        zf = np.linspace(0, P["L"], 201)
        for k, (t, hh) in enumerate(zip(r.times, r.h)):
            ax[1].plot(unsaturated_2d(np.full_like(zf, xm), zf, t, **P), zf, f"C{k}-", label=f"analytical t={t:g} d")
            ax[1].plot(hh[col], m.z[col], f"C{k}^", mfc="none", ms=4)
        ax[1].set_title("Transient h at mid-span (symbols FEM 40x40)")
        ax[1].set_xlabel("h [m]"); ax[1].set_ylabel("z [m]"); ax[1].legend(fontsize=8)
        dxs = np.array([s_["dx"] for s_ in steady])
        ax[2].loglog(dxs, [s_["rms_err"] for s_ in steady], "o-", label="steady RMS")
        ax[2].loglog([t["dx"] for t in trans], [t["rms_err"] for t in trans], "s-", label="transient RMS")
        ax[2].loglog(dxs, steady[0]["rms_err"] * (dxs / dxs[0]) ** 2, "k--", label="slope 2")
        ax[2].set_xlabel("element size [m]"); ax[2].set_ylabel("h error [m]"); ax[2].legend()
        fig.tight_layout()
        fig.savefig(f"{RESULTS}/fe_v2_unsaturated_2d.png", dpi=130)
        plt.close(fig)

    hr = abs(P["hr"])
    checks = [
        (f"transient 40x40 max error {trans[-1]['max_err']:.4f} m < 1% of |hr|", trans[-1]["max_err"] < 0.01 * hr),
        (f"steady 80x80 max error {steady[-1]['max_err']:.5f} m < 0.1% of |hr|", steady[-1]["max_err"] < 0.001 * hr),
        (f"steady convergence order ~ 2 on last refinement ({order_s[-1]:.2f})", 1.7 <= order_s[-1] <= 2.3),
        ("transient error decreases with refinement", bool(np.all(np.diff([t["rms_err"] for t in trans]) < 0))),
        ("transient mass balance ratio within 1e-6 of 1", all(abs(t["mb_ratio"] - 1) < 1e-6 for t in trans)),
    ]
    ok = report("FE-V2 2-D unsaturated flow, finite elements", checks)
    save_json("fe_v2_unsaturated_2d", dict(transient=trans, steady=steady, order_transient=order_t,
                                     order_steady=order_s, checks=checks, passed=ok))
    return ok


if __name__ == "__main__":
    run()
