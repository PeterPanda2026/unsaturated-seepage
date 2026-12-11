"""
3-D FEM verification 2 - seepage-face and uncertain (flux/head switching)
boundaries on tetrahedral meshes.

(A) Rectangular dam with a seepage face (the V4 problem) extruded 1 m in y,
    with no-flow end faces. The discharge per metre must equal the exact
    value as closely as in 2-D and must match the 2-D finite element result
    on the same section mesh; inflow must equal outflow.
(B) Heavy rain (q = 3 Ks) on a 3-D soil column with an uncertain surface
    (the V5(b) problem): the surface must pond and the steady infiltration
    must equal Ks.
(C) Water table rising from 2 m to 12 m under a 10 m 3-D column with an
    uncertain surface and no rain (the V5(c) problem): the surface must not
    switch before the base head reaches it, and the final exfiltration must
    equal the exact Ks (H1 - L)/L.
Ponding and switching times are compared with the 2-D finite element runs.
The ponding time depends on the resolution at the surface, so it is compared
in a refinement study (nz = 100, 200, 400, fine time steps): the 3-D/2-D gap
must shrink with refinement.
"""
import json
import os
import time

from common import RESULTS, np, plt, report, save_json

from seepage import BC, FERichardsSolver, TetMesh, TriMesh, VanGenuchten
from v4_rectangular_dam import H1 as D_H1, H2 as D_H2, HD, KS as D_KS, L as D_L, Q_EXACT
from v5_uncertain_boundary import H0, H1, KS, L, NZ, SOIL, base_head

W = 1.0  # width of the extruded dam [m]


def dam_3d(nx=40, ny=2, nz=48):
    soil = VanGenuchten(theta_r=0.05, theta_s=0.35, alpha=10.0, n=5.0, Ks=D_KS, Ss=1e-4)
    m = TetMesh.box(D_L, W, HD, nx, ny, nz)
    bcs = [BC.total_head(D_H1, where=lambda x, y, z: np.isclose(x, 0.0) & (z <= D_H1 + 1e-9)),
           BC.total_head(D_H2, where=lambda x, y, z: np.isclose(x, D_L) & (z <= D_H2 + 1e-9)),
           BC.seepage(where=lambda x, y, z: np.isclose(x, D_L))]
    s = FERichardsSolver(m, soil, bcs=bcs)
    h0 = np.sqrt(D_H1 ** 2 - (D_H1 ** 2 - D_H2 ** 2) * m.x / D_L) - m.z
    h, info = s.solve_steady(h0, dt0=0.01, tol=1e-6, rtol=1e-5, max_steps=500)
    q = info["bc_flux"] / W
    seep = s._dir_nodes[s._seep_mask & s.seep_active]
    return m, h, dict(q_in=q[0], q_out=-(q[1] + q[2]), exit_height=m.z[seep].max() if seep.size else D_H2,
                      nodes=m.n, elements=m.m, solver=s.linear_solver)


def column_3d(q, bottom):
    m = TetMesh.column(L, NZ)
    bottom.where = lambda x, y, z: np.isclose(z, 0.0)
    s = FERichardsSolver(m, SOIL, bcs=[bottom, BC.uncertain(q=q, where=lambda x, y, z: np.isclose(z, L))])
    return m, s


def ponding_time(dim, nz):
    """Ponding time under q = 3 Ks on a 2-D (TriMesh) or 3-D (TetMesh) column."""
    if dim == 2:
        m = TriMesh.column(L, nz)
        bcs = [BC.head(0.0, where=lambda x, z: np.isclose(z, 0.0)),
               BC.uncertain(q=0.3, where=lambda x, z: np.isclose(z, L))]
    else:
        m = TetMesh.column(L, nz)
        bcs = [BC.head(0.0, where=lambda x, y, z: np.isclose(z, 0.0)),
               BC.uncertain(q=0.3, where=lambda x, y, z: np.isclose(z, L))]
    s = FERichardsSolver(m, SOIL, bcs=bcs)
    r = s.run(-m.z, 1.0, 0.0005, dt_max=0.002, tol=1e-7)
    q = r.step_flux[1] / s.flux_boundary_measure(1)
    i = np.flatnonzero(q < 0.3 * (1 - 1e-6))
    return r.step_times[i[0]] if i.size else np.nan


def run(plot=True):
    t0 = time.time()
    m, h, dam = dam_3d()
    fe2 = None
    p = os.path.join(RESULTS, "fe_v4_rectangular_dam.json")
    if os.path.exists(p):
        with open(p) as f:
            fe2 = {r["alpha"]: r["q_in"] for r in json.load(f)["soils"]}.get(10.0)
    dam.update(rel_exact=dam["q_in"] / Q_EXACT - 1, q_fe2d=fe2, cpu_s=time.time() - t0)
    print(f"  (A) dam 3-D ({dam['nodes']} nodes, {dam['solver']}): q_in={dam['q_in']:.5f} q_out={dam['q_out']:.5f} "
          f"per m (exact {Q_EXACT:.3f}, {100 * dam['rel_exact']:+.2f}%; 2-D FE {fe2}) exit z={dam['exit_height']:.2f} m "
          f"({dam['cpu_s']:.0f} s)")
    dam_field = (m, h)

    t0 = time.time()
    m, s = column_3d(0.3, BC.head(0.0))
    r = s.run(-m.z, 60.0, 0.001, dt_max=0.1, tol=1e-6)
    qb = r.step_flux[1] / s.flux_boundary_measure(1)
    ip = np.flatnonzero(qb < 0.3 * (1 - 1e-6))
    t_pond = r.step_times[ip[0]] if ip.size else np.nan
    h_b, _ = s.solve_steady(r.h[-1], dt0=0.1, tol=1e-8, rtol=1e-6)
    q_b = s.boundary_flux(h_b)[0][1] / s.flux_boundary_measure(1)
    col_b = dict(t_pond=t_pond, q_steady=q_b, mb=r.mass_balance_ratio, cpu_s=time.time() - t0)
    curve_b = (r.step_times, qb)
    print(f"  (B) heavy rain: ponding at t={t_pond:.3f} d, steady infiltration={q_b:.5f} (Ks={KS}), "
          f"MB={r.mass_balance_ratio:.7f} ({col_b['cpu_s']:.0f} s)")

    t0 = time.time()
    m, s = column_3d(0.0, BC.total_head(lambda x, y, z, t: base_head(t)))
    r = s.run(H0 - m.z, 150.0, 0.01, dt_max=0.25, tol=1e-6)
    qc = r.step_flux[1] / s.flux_boundary_measure(1)
    ic = np.flatnonzero(qc < -1e-9)
    t_sw = r.step_times[ic[0]] if ic.size else np.nan
    q_exact_c = KS * (H1 - L) / L
    col_c = dict(t_switch=t_sw, H_base_at_switch=base_head(t_sw), q_final=-qc[-1], q_exact=q_exact_c,
                 mb=r.mass_balance_ratio, cpu_s=time.time() - t0)
    curve_c = (r.step_times, qc)
    print(f"  (C) rising water table: exfiltration starts t={t_sw:.2f} d (H_base={col_c['H_base_at_switch']:.3f} m), "
          f"final={-qc[-1]:.5f} (exact {q_exact_c:.5f}), MB={r.mass_balance_ratio:.7f} ({col_c['cpu_s']:.0f} s)")

    fe2_v5 = None
    p = os.path.join(RESULTS, "v5_uncertain_boundary.json")
    if os.path.exists(p):
        with open(p) as f:
            fe2_v5 = json.load(f)["results"]["FE"]

    t0 = time.time()
    pond = []
    for nz in (100, 200, 400):
        t2, t3 = ponding_time(2, nz), ponding_time(3, nz)
        pond.append(dict(nz=nz, t_2d=t2, t_3d=t3, rel_diff=t3 / t2 - 1))
        print(f"  (B) ponding-time refinement nz={nz}: 2-D {t2:.4f} d, 3-D {t3:.4f} d ({100 * (t3 / t2 - 1):+.2f}%)")
    print(f"      ({time.time() - t0:.0f} s)")
    gaps = [abs(p_["rel_diff"]) for p_ in pond]

    if plot:
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
        m, h = dam_field
        sl = np.isclose(m.y, W / 2)
        cs = ax[0].tricontour(m.x[sl], m.z[sl], (h + m.z)[sl], levels=np.arange(2.5, 10, 0.5),
                              colors="b", linewidths=0.8)
        ax[0].clabel(cs, fontsize=7)
        ax[0].tricontour(m.x[sl], m.z[sl], h[sl], levels=[0.0], colors="r", linewidths=2)
        ax[0].set_title(f"(A) 3-D dam, mid-plane y = {W / 2:g} m: total head, red h = 0")
        ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("z [m]"); ax[0].set_aspect("equal")
        ax[1].plot(*curve_b, label="3-D FEM: actual infiltration")
        ax[1].axhline(0.3, color="k", ls=":", label="rainfall q = 0.3 m/d")
        ax[1].axhline(KS, color="r", ls=":", label="Ks (exact steady infiltration)")
        ax[1].set_xlim(0, 5); ax[1].set_xlabel("time [d]"); ax[1].set_ylabel("flux [m/d]")
        ax[1].set_title("(B) heavy rain on a 3-D column"); ax[1].legend(fontsize=8)
        t, q = curve_c
        ax[2].plot(t, -q, label="3-D FEM: exfiltration at surface")
        ax[2].axhline(q_exact_c, color="r", ls=":", label="exact final rate")
        ax[2].axvline(50.0 * (L - H0) / (H1 - H0), color="k", ls=":", label="base head reaches surface")
        ax[2].set_xlabel("time [d]"); ax[2].set_ylabel("flux [m/d]")
        ax[2].set_title("(C) rising water table under a 3-D column"); ax[2].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{RESULTS}/fe3_v2_boundaries_3d.png", dpi=130)
        plt.close(fig)

    checks = [
        (f"(A) dam discharge within 1.5% of exact ({100 * dam['rel_exact']:+.2f}%)", abs(dam["rel_exact"]) < 0.015),
        ("(A) dam inflow = outflow within 1e-4", abs(dam["q_in"] / dam["q_out"] - 1) < 1e-4),
        ("(B) surface ponds and steady infiltration = Ks within 0.5%",
         np.isfinite(t_pond) and abs(q_b / KS - 1) < 0.005),
        ("(C) no switch before base head reaches surface", np.isfinite(t_sw) and col_c["H_base_at_switch"] >= L - 1e-9),
        (f"(C) final exfiltration exact within 0.5% ({col_c['q_final']:.5f})", abs(col_c["q_final"] / q_exact_c - 1) < 0.005),
        ("(B),(C) mass balance ratio within 1e-5 of 1", abs(col_b["mb"] - 1) < 1e-5 and abs(col_c["mb"] - 1) < 1e-5),
    ]
    checks += [
        ("(B) 3-D/2-D ponding-time gap shrinks with refinement (" + ", ".join(f"{100 * g:.2f}%" for g in gaps) + ")",
         bool(np.all(np.diff(gaps) < 0))),
        (f"(B) 3-D and 2-D ponding times agree within 1.5% on the finest column ({100 * gaps[-1]:.2f}%)",
         gaps[-1] < 0.015),
    ]
    if fe2 is not None:
        checks.append((f"(A) 3-D and 2-D FE dam discharges agree within 0.1% ({dam['q_in']:.5f} vs {fe2:.5f})",
                       abs(dam["q_in"] / fe2 - 1) < 1e-3))
    if fe2_v5 is not None:
        checks.append((f"(C) 3-D and 2-D FE switching times agree within 2% ({t_sw:.2f} vs {fe2_v5['t_switch']:.2f} d)",
                       abs(t_sw / fe2_v5["t_switch"] - 1) < 0.02))
    ok = report("FE3-V2 3-D seepage face and uncertain boundaries, tetrahedra", checks)
    save_json("fe3_v2_boundaries_3d", dict(dam=dam, heavy_rain=col_b, ponding_refinement=pond, rising_water_table=col_c,
                                           checks=checks, passed=ok))
    return ok


if __name__ == "__main__":
    run()
