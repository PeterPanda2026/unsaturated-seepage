"""
FEM verification 4 - rectangular dam with seepage face vs the exact
discharge formula, P1 finite elements. Same problem and checks as
v4_rectangular_dam.py, plus a comparison with the finite volume discharges.
"""
import json
import os
import time

from common import RESULTS, np, plt, report, save_json

from seepage import BC, FERichardsSolver, TriMesh, VanGenuchten
from v4_rectangular_dam import H1, H2, HD, KS, L, Q_EXACT


def solve(alpha, n_vg, nx, nz):
    soil = VanGenuchten(theta_r=0.05, theta_s=0.35, alpha=alpha, n=n_vg, Ks=KS, Ss=1e-4)
    m = TriMesh.rectangle(L, HD, nx, nz)
    bcs = [BC.total_head(H1, where=lambda x, z: np.isclose(x, 0.0) & (z <= H1 + 1e-9)),
           BC.total_head(H2, where=lambda x, z: np.isclose(x, L) & (z <= H2 + 1e-9)),
           BC.seepage(where=lambda x, z: np.isclose(x, L))]
    s = FERichardsSolver(m, soil, bcs=bcs)
    h0 = np.sqrt(H1 ** 2 - (H1 ** 2 - H2 ** 2) * m.x / L) - m.z
    h, info = s.solve_steady(h0, dt0=0.01, tol=1e-6, rtol=1e-5, max_steps=500)
    q = info["bc_flux"]
    seep_nodes = s._dir_nodes[s._seep_mask & s.seep_active]
    exit_z = m.z[seep_nodes].max() if seep_nodes.size else H2
    return m, h, dict(q_in=q[0], q_out=-(q[1] + q[2]), q_seepage=-q[2], exit_height=exit_z)


def run(plot=True):
    fv = None
    fv_json = os.path.join(RESULTS, "v4_rectangular_dam.json")
    if os.path.exists(fv_json):
        with open(fv_json) as f:
            fv = {r["alpha"]: r["q_in"] for r in json.load(f)["soils"]}
    rows, fields = [], {}
    for alpha, n_vg in [(1.0, 2.5), (2.0, 3.0), (5.0, 4.0), (10.0, 5.0)]:
        t0 = time.time()
        m, h, res = solve(alpha, n_vg, 40, 48)
        res.update(alpha=alpha, n=n_vg, rel_diff=res["q_in"] / Q_EXACT - 1, cpu_s=time.time() - t0,
                   q_fv=fv.get(alpha) if fv else None)
        rows.append(res)
        fields[alpha] = (m, h)
        fvtxt = f", FV {res['q_fv']:.4f}" if res["q_fv"] else ""
        print(f"  FE alpha={alpha:5.1f}: q_in={res['q_in']:.4f} q_out={res['q_out']:.4f} "
              f"(exact {Q_EXACT:.4f}, {100 * res['rel_diff']:+.2f}%{fvtxt}) exit z={res['exit_height']:.2f} m "
              f"({res['cpu_s']:.1f} s)")
    grid_rows = []
    for nx, nz in [(20, 24), (40, 48), (80, 96)]:
        t0 = time.time()
        _, _, res = solve(10.0, 5.0, nx, nz)
        res.update(nx=nx, nz=nz, rel_diff=res["q_in"] / Q_EXACT - 1, cpu_s=time.time() - t0)
        grid_rows.append(res)
        print(f"  FE grid {nx}x{nz}: q={res['q_in']:.4f} ({100 * res['rel_diff']:+.2f}%) ({res['cpu_s']:.1f} s)")

    if plot:
        m, h = fields[10.0]
        fig, ax = plt.subplots(figsize=(6.5, 6))
        cs = ax.tricontour(m.x, m.z, m.tri, h + m.z, levels=np.arange(2.5, 10, 0.5), colors="b", linewidths=0.8)
        ax.clabel(cs, fontsize=7, fmt="%.1f")
        ax.tricontour(m.x, m.z, m.tri, h, levels=[0.0], colors="r", linewidths=2)
        xx = np.linspace(0, L, 100)
        ax.plot(xx, np.sqrt(H1 ** 2 - (H1 ** 2 - H2 ** 2) * xx / L), "k--", label="Dupuit parabola")
        ax.plot([], [], "r-", lw=2, label="h = 0 (FEM)")
        ax.set_aspect("equal"); ax.set_xlim(0, L); ax.set_ylim(0, HD); ax.legend(fontsize=8)
        ax.set_title(f"FEM rectangular dam, alpha=10 1/m: q = {rows[-1]['q_in']:.3f} (exact {Q_EXACT:.2f})")
        fig.tight_layout()
        fig.savefig(f"{RESULTS}/fe_v4_rectangular_dam.png", dpi=130)
        plt.close(fig)

    diffs = [r["rel_diff"] for r in rows]
    checks = [
        ("inflow = outflow (< 0.01% of q)", all(abs(r["q_in"] - r["q_out"]) < 1e-4 * Q_EXACT for r in rows)),
        ("discharge >= exact for every soil", all(d > 0 for d in diffs)),
        ("discharge approaches exact monotonically as alpha increases", bool(np.all(np.diff(diffs) < 0))),
        (f"alpha = 10: within 2% of exact ({100 * diffs[-1]:+.2f}%)", abs(diffs[-1]) < 0.02),
        ("alpha = 10: grid-converged (80x96 vs 40x48 < 0.5%)",
         abs(grid_rows[-1]["q_in"] / grid_rows[-2]["q_in"] - 1) < 0.005),
        ("seepage face develops above tailwater", all(r["exit_height"] > H2 for r in rows)),
    ]
    if fv:
        worst = max(abs(r["q_in"] / r["q_fv"] - 1) for r in rows)
        checks.append((f"FE and FV discharges agree within 1% for all soils (max {100 * worst:.2f}%)", worst < 0.01))
    ok = report("FE-V4 Rectangular dam vs exact, finite elements", checks)
    save_json("fe_v4_rectangular_dam", dict(q_exact=Q_EXACT, soils=rows, grids=grid_rows, checks=checks, passed=ok))
    return ok


if __name__ == "__main__":
    run()
