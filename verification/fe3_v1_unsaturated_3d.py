"""
3-D FEM verification 1 - transient and steady 3-D unsaturated flow in a box,
compared with the exact series solution (Gardner soil, linearised by
u = exp(alpha h)), linear tetrahedra.

Box 15.24 m x 10 m x 15.24 m (x, y, z). h = hr on the base and the four
vertical sides; on the top h = ln[ur + (1-ur) sin(pi x/a) sin(pi y/b)]/alpha,
which wets the top centre to saturation. Initially h = hr everywhere.
The 3-D counterpart of v2_unsaturated_2d.py (same soil, same hr).

Checks: steady error small and decreasing at close to second order,
transient error small at t = 1, 3, 10 d and decreasing with refinement,
exact global water balance, and the direct and CG linear solvers agree.
"""
import time

from common import RESULTS, np, observed_order, plt, report, save_json

from seepage import BC, FERichardsSolver, Gardner, TetMesh
from seepage.analytical import unsaturated_3d, unsaturated_3d_top_head
from v2_unsaturated_2d import T_OUT

P = dict(a=15.24, b=10.0, L=15.24, alpha=0.164, Ks=0.1, theta_r=0.15, theta_s=0.45, hr=-15.24)


def make_solver(n, linear_solver="auto"):
    soil = Gardner(P["theta_r"], P["theta_s"], P["alpha"], P["Ks"])
    m = TetMesh.box(P["a"], P["b"], P["L"], n, n, n)
    bcs = [BC.head(lambda x, y, z, t: unsaturated_3d_top_head(x, y, P["a"], P["b"], P["alpha"], P["hr"]),
                   where=lambda x, y, z: np.isclose(z, P["L"])),
           BC.head(P["hr"])]  # base and the four sides
    return m, FERichardsSolver(m, soil, bcs=bcs, linear_solver=linear_solver)


def run(plot=True):
    steady = []
    for n in [8, 16, 32]:
        t0 = time.time()
        m, s = make_solver(n)
        h, info = s.solve_steady(np.full(m.n, P["hr"]), dt0=0.1)
        err = h - unsaturated_3d(m.x, m.y, m.z, None, **P)
        steady.append(dict(n=n, nodes=m.n, elements=m.m, dx=P["a"] / n, solver=s.linear_solver,
                           max_err=np.abs(err).max(), rms_err=np.sqrt(np.mean(err ** 2)), cpu_s=time.time() - t0))
        print(f"  steady {n}^3 ({m.n} nodes, {m.m} tets, {s.linear_solver}): max|err|={steady[-1]['max_err']:.4f} m "
              f"rms={steady[-1]['rms_err']:.5f} m ({time.time() - t0:.1f} s)")
        if n == 16:
            m16, h16 = m, h
    order_s = observed_order([r["rms_err"] for r in steady], [r["dx"] for r in steady])

    # direct vs CG on the same problem
    _, s_d = make_solver(16, "direct")
    h_d, _ = s_d.solve_steady(np.full(m16.n, P["hr"]), dt0=0.1)
    solver_diff = np.abs(h_d - h16).max()
    print(f"  direct vs CG (16^3): max|dh| = {solver_diff:.2e} m")

    trans = []
    for n, dt in [(8, 0.08), (16, 0.04), (24, 0.08 / 3)]:
        t0 = time.time()
        m, s = make_solver(n)
        r = s.run(np.full(m.n, P["hr"]), T_OUT[-1], dt, t_out=T_OUT, dt_max=dt, tol=1e-7)
        errs = [h - unsaturated_3d(m.x, m.y, m.z, t, **P) for t, h in zip(r.times, r.h)]
        e = [np.abs(x).max() for x in errs]
        rms = np.sqrt(np.mean(np.square(errs)))
        trans.append(dict(n=n, nodes=m.n, dx=P["a"] / n, dt=dt, max_err_by_time=e, max_err=max(e), rms_err=rms,
                          mb_ratio=r.mass_balance_ratio, cpu_s=time.time() - t0))
        print(f"  transient {n}^3: max|err| by time {np.round(e, 4)} m, rms={rms:.4f} m, "
              f"MB ratio={r.mass_balance_ratio:.8f} ({time.time() - t0:.1f} s)")
        last = (m, r)
    print(f"  observed order steady: {np.round(order_s, 2)}")

    if plot:
        fig, ax = plt.subplots(1, 3, figsize=(16, 5))
        m, h = m16, h16
        sl = np.isclose(m.y, P["b"] / 2)
        xf = np.linspace(0, P["a"], 201)
        Xf, Zf = np.meshgrid(xf, xf)
        levels = np.linspace(P["hr"], 0, 11)
        ax[0].contour(Xf, Zf, unsaturated_3d(Xf, np.full_like(Xf, P["b"] / 2), Zf, None, **P),
                      levels=levels, colors="k", linewidths=1)
        ax[0].tricontour(m.x[sl], m.z[sl], h[sl], levels=levels, colors="r", linestyles="--", linewidths=1)
        ax[0].set_title("Steady h on y = b/2: black exact, red dashed FEM 16^3")
        ax[0].set_aspect("equal"); ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("z [m]")
        m, r = last
        col = np.isclose(m.x, P["a"] / 2) & np.isclose(m.y, P["b"] / 2)
        zf = np.linspace(0, P["L"], 201)
        for k, (t, hh) in enumerate(zip(r.times, r.h)):
            ax[1].plot(unsaturated_3d(np.full_like(zf, P["a"] / 2), np.full_like(zf, P["b"] / 2), zf, t, **P), zf,
                       f"C{k}-", label=f"exact t={t:g} d")
            ax[1].plot(hh[col], m.z[col], f"C{k}^", mfc="none", ms=5)
        ax[1].set_title("Transient h on the box centre line (symbols FEM 24^3)")
        ax[1].set_xlabel("h [m]"); ax[1].set_ylabel("z [m]"); ax[1].legend(fontsize=8)
        dxs = np.array([r_["dx"] for r_ in steady])
        ax[2].loglog(dxs, [r_["rms_err"] for r_ in steady], "o-", label="steady RMS")
        ax[2].loglog([t["dx"] for t in trans], [t["rms_err"] for t in trans], "s-", label="transient RMS")
        ax[2].loglog(dxs, steady[0]["rms_err"] * (dxs / dxs[0]) ** 2, "k--", label="slope 2")
        ax[2].set_xlabel("element size [m]"); ax[2].set_ylabel("h error [m]"); ax[2].legend()
        fig.tight_layout()
        fig.savefig(f"{RESULTS}/fe3_v1_unsaturated_3d.png", dpi=130)
        plt.close(fig)

    hr = abs(P["hr"])
    checks = [
        (f"steady 32^3 max error {steady[-1]['max_err']:.4f} m < 0.5% of |hr|", steady[-1]["max_err"] < 0.005 * hr),
        (f"steady convergence order on last refinement {order_s[-1]:.2f} >= 1.5 (P1 asymptote 2)", order_s[-1] >= 1.5),
        (f"transient 24^3 max error {trans[-1]['max_err']:.4f} m < 2% of |hr|", trans[-1]["max_err"] < 0.02 * hr),
        ("transient error decreases with refinement", bool(np.all(np.diff([t["rms_err"] for t in trans]) < 0))),
        ("transient mass balance ratio within 1e-6 of 1", all(abs(t["mb_ratio"] - 1) < 1e-6 for t in trans)),
        (f"direct and CG linear solvers agree ({solver_diff:.1e} m < 1e-5 m)", solver_diff < 1e-5),
    ]
    ok = report("FE3-V1 3-D unsaturated flow (exact solution), tetrahedra", checks)
    save_json("fe3_v1_unsaturated_3d", dict(steady=steady, transient=trans, order_steady=order_s,
                                            direct_vs_cg=solver_diff, checks=checks, passed=ok))
    return ok


if __name__ == "__main__":
    run()
