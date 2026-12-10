"""
FEM verification 1 - 1-D transient infiltration (exact solution),
solved with the P1 finite element solver (strip of triangles, one element
wide, no-flow sides). Same problem and checks as v1_infiltration_1d.py.
"""
import time

from common import RESULTS, np, observed_order, plt, report, save_json

from seepage import BC, FERichardsSolver, Gardner, TriMesh
from seepage.analytical import infiltration_1d, infiltration_1d_steady
from v1_infiltration_1d import P, T_OUT


def simulate(nz, dt):
    soil = Gardner(P["theta_r"], P["theta_s"], P["alpha"], P["Ks"])
    m = TriMesh.column(P["L"], nz)
    bcs = [BC.head(0.0, where=lambda x, z: np.isclose(z, 0.0)),
           BC.flux(P["qB"], where=lambda x, z: np.isclose(z, P["L"]))]
    s = FERichardsSolver(m, soil, bcs=bcs)
    h0 = infiltration_1d_steady(m.z, P["alpha"], P["Ks"], P["qA"])
    return m, s.run(h0, T_OUT[-1], dt, t_out=T_OUT, dt_max=dt, tol=1e-7)


def run(plot=True):
    rows = []
    for nz, dt in [(25, 0.04), (50, 0.02), (100, 0.01), (200, 0.005)]:
        t0 = time.time()
        m, r = simulate(nz, dt)
        errs = [h - infiltration_1d(m.z, t, **P) for t, h in zip(r.times, r.h)]
        emax = max(np.abs(e).max() for e in errs)
        rms = np.sqrt(np.mean(np.square(errs)))
        rows.append(dict(nz=nz, dz=P["L"] / nz, dt=dt, max_err=emax, rms_err=rms,
                         mb_ratio=r.mass_balance_ratio, cpu_s=time.time() - t0))
        print(f"  FE nz={nz:4d} dt={dt:.4f} h  max|err|={emax:.4f} cm  rms={rms:.4f} cm  "
              f"MB ratio={r.mass_balance_ratio:.8f}  ({time.time() - t0:.1f} s)")
        finest = (m, r)
    dz = [r_["dz"] for r_ in rows]
    erms = [r_["rms_err"] for r_ in rows]
    order = observed_order(erms, dz)
    h_range = abs(infiltration_1d_steady(P["L"], P["alpha"], P["Ks"], P["qA"]))
    print(f"  observed order (rms): {np.round(order, 2)}")

    if plot:
        m, r = finest
        col = np.isclose(m.x, 0.0)
        zf = np.linspace(0, P["L"], 401)
        fig, ax = plt.subplots(figsize=(6, 5))
        for k, (t, h) in enumerate(zip(r.times, r.h)):
            ax.plot(infiltration_1d(zf, t, **P), zf, f"C{k}-", label=f"analytical t={t:g} h")
            ax.plot(h[col][::8], m.z[col][::8], f"C{k}^", mfc="none", ms=5)
        ax.set_xlabel("pressure head h [cm]")
        ax.set_ylabel("elevation above water table z [cm]")
        ax.set_title("FEM vs exact 1-D solution, dz = 0.5 cm")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{RESULTS}/fe_v1_infiltration_1d.png", dpi=130)
        plt.close(fig)

    checks = [
        (f"finest-mesh max error {rows[-1]['max_err']:.4f} cm < 0.25% of head range",
         rows[-1]["max_err"] < 0.0025 * h_range),
        ("error decreases monotonically with refinement", bool(np.all(np.diff(erms) < 0))),
        (f"observed order (RMS) >= 0.9 on last refinement ({order[-1]:.2f})", order[-1] >= 0.9),
        ("mass balance ratio within 1e-6 of 1", all(abs(r_["mb_ratio"] - 1) < 1e-6 for r_ in rows)),
    ]
    ok = report("FE-V1 1-D infiltration, finite elements", checks)
    save_json("fe_v1_infiltration_1d", dict(rows=rows, order_rms=order, checks=checks, passed=ok))
    return ok


if __name__ == "__main__":
    run()
