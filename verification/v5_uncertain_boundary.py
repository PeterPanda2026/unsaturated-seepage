"""
Verification 5 - "uncertain" (flux <-> head switching) ground-surface
boundary, finite volume AND finite element solvers.

The surface of a 10 m soil column (Gardner soil, alpha = 1 1/m,
Ks = 0.1 m/d) is an uncertain boundary: prescribed flux q while
unsaturated, h = 0 once the water table reaches it. Three cases with exact
answers:

(a) Rain q = 0.05 m/d < Ks, water table at the base. The surface must stay
    flux-controlled; the steady profile is the exact
    steady solution  u = q/Ks + (1 - q/Ks) exp(-alpha z).
(b) Rain q = 0.3 m/d > Ks, water table at the base. The surface must pond
    (switch to h = 0); at steady state the column is saturated with unit
    gradient, so infiltration = Ks exactly and runoff = q - Ks.
(c) No rain, base total head rising from 2 m to 12 m over 50 days (rising
    groundwater table). The surface may switch to h = 0 only after the
    base head reaches the surface elevation (H decreases upward in upward
    flow, so H_base >= H_surface >= z_surface is required); afterwards
    groundwater exfiltrates, at the final steady rate Ks (12 - 10)/10.
"""
import time

from common import RESULTS, np, plt, report, save_json

from seepage import BC, FERichardsSolver, Gardner, Grid, RichardsSolver, TriMesh
from seepage.analytical import infiltration_1d_steady

L, NZ = 10.0, 100
SOIL = Gardner(theta_r=0.06, theta_s=0.40, alpha=1.0, Ks=0.1, Ss=1e-4)
KS = SOIL.Ks
T_RISE, H0, H1 = 50.0, 2.0, 12.0
base_head = lambda t: H0 + (H1 - H0) * min(t / T_RISE, 1.0)


def build(method, q, bottom):
    """Return (z of unknowns, solver, index/key of the surface BC flux)."""
    if method == "FV":
        g = Grid.column(L, NZ)
        s = RichardsSolver(g, SOIL, bcs={"bottom": bottom, "top": BC.uncertain(q=q)})
        return g.z, s, "top"
    m = TriMesh.column(L, NZ)
    bot = bottom
    bot.where = lambda x, z: np.isclose(z, 0.0)
    s = FERichardsSolver(m, SOIL, bcs=[bot, BC.uncertain(q=q, where=lambda x, z: np.isclose(z, L))])
    return m.z, s, 1


def surface_inflow_steady(method, s, h):
    if method == "FV":
        return s.boundary_flux(h)["top"].sum()
    return s.boundary_flux(h)[0][1]


def run(plot=True):
    out = {}
    curves = {}
    for method in ("FV", "FE"):
        t0 = time.time()
        # (a) light rain, steady
        z, s, key = build(method, 0.05, BC.head(0.0))
        h, _ = s.solve_steady(np.minimum(-z, 0.0), dt0=0.01, tol=1e-8, rtol=1e-6)
        err_a = np.abs(h - infiltration_1d_steady(z, SOIL.alpha, KS, 0.05)).max()
        head_ctrl_a = bool(np.any(s.seep_active[key] if method == "FV" else s.seep_active[s._seep_mask]))
        q_a = surface_inflow_steady(method, s, h)
        # (b) heavy rain: transient to find ponding, then steady
        z, s, key = build(method, 0.3, BC.head(0.0))
        r = s.run(-z, 60.0, 0.001, dt_max=0.1, tol=1e-6)
        qs = r.step_flux[key]
        ip = np.flatnonzero(qs < 0.3 * (1 - 1e-6))
        t_pond = r.step_times[ip[0]] if ip.size else np.nan
        h_b, _ = s.solve_steady(r.h[-1], dt0=0.1, tol=1e-8, rtol=1e-6)
        q_b = surface_inflow_steady(method, s, h_b)
        curves[(method, "b")] = (r.step_times, qs)
        mb_b = r.mass_balance_ratio
        # (c) rising water table, no rain
        z, s, key = build(method, 0.0, BC.total_head(lambda x, zz, t: base_head(t)))
        r = s.run(H0 - z, 150.0, 0.01, dt_max=0.25, tol=1e-6)
        qc = r.step_flux[key]
        ic = np.flatnonzero(qc < -1e-9)
        t_switch = r.step_times[ic[0]] if ic.size else np.nan
        curves[(method, "c")] = (r.step_times, qc)
        out[method] = dict(err_a=err_a, head_ctrl_a=head_ctrl_a, q_a=q_a, t_pond=t_pond, q_b=q_b,
                           mb_b=mb_b, t_switch=t_switch, H_base_at_switch=base_head(t_switch),
                           q_c_final=-qc[-1], mb_c=r.mass_balance_ratio, cpu_s=time.time() - t0)
        o = out[method]
        print(f"  {method}: (a) max|h-h_exact|={err_a:.2e} m, surface head-controlled={head_ctrl_a}, "
              f"inflow={q_a:.5f}\n"
              f"      (b) ponding at t={t_pond:.3f} d, steady infiltration={q_b:.5f} (Ks={KS}), MB={mb_b:.7f}\n"
              f"      (c) exfiltration starts t={t_switch:.2f} d (H_base={o['H_base_at_switch']:.3f} m), "
              f"final exfiltration={o['q_c_final']:.5f} (exact {KS * (H1 - L) / L:.5f}), MB={o['mb_c']:.7f}"
              f"  ({o['cpu_s']:.1f} s)")

    if plot:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for method, ls in (("FV", "-"), ("FE", "--")):
            t, q = curves[(method, "b")]
            ax[0].plot(t, q, ls, label=f"{method}: actual infiltration")
            t, q = curves[(method, "c")]
            ax[1].plot(t, -q, ls, label=f"{method}: exfiltration at surface")
        ax[0].axhline(0.3, color="k", ls=":", label="rainfall q = 0.3 m/d")
        ax[0].axhline(KS, color="r", ls=":", label="Ks (exact steady infiltration)")
        ax[0].set_xlabel("time [d]"); ax[0].set_ylabel("flux [m/d]")
        ax[0].set_title("(b) heavy rain: flux -> head switch (ponding/runoff)"); ax[0].legend(fontsize=8)
        ax[1].axhline(KS * (H1 - L) / L, color="r", ls=":", label="exact final rate")
        tt = np.linspace(0, 150, 300)
        ax[1].axvline(T_RISE * (L - H0) / (H1 - H0), color="k", ls=":", label="base head reaches surface")
        ax[1].set_xlabel("time [d]"); ax[1].set_ylabel("flux [m/d]")
        ax[1].set_title("(c) rising water table: surface becomes a seepage boundary"); ax[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{RESULTS}/v5_uncertain_boundary.png", dpi=130)
        plt.close(fig)

    fv, fe = out["FV"], out["FE"]
    checks = []
    for name, o in out.items():
        checks += [
            (f"{name} (a) surface stays flux-controlled, inflow = q", (not o["head_ctrl_a"]) and abs(o["q_a"] / 0.05 - 1) < 1e-6),
            (f"{name} (a) steady profile matches analytical (max err {o['err_a']:.1e} m < 0.01 m)", o["err_a"] < 0.01),
            (f"{name} (b) ponds and steady infiltration = Ks within 0.5% ({o['q_b']:.5f})",
             np.isfinite(o["t_pond"]) and abs(o["q_b"] / KS - 1) < 0.005),
            (f"{name} (c) no switch before base head reaches surface (H_base={o['H_base_at_switch']:.3f} >= {L})",
             np.isfinite(o["t_switch"]) and o["H_base_at_switch"] >= L - 1e-9),
            (f"{name} (c) final exfiltration exact within 0.5% ({o['q_c_final']:.5f})",
             abs(o["q_c_final"] / (KS * (H1 - L) / L) - 1) < 0.005),
            (f"{name} (b),(c) mass balance ratio within 1e-5 of 1",
             abs(o["mb_b"] - 1) < 1e-5 and abs(o["mb_c"] - 1) < 1e-5),
        ]
    checks += [
        (f"FV and FE ponding times agree within 5% ({fv['t_pond']:.3f} vs {fe['t_pond']:.3f} d)",
         abs(fv["t_pond"] / fe["t_pond"] - 1) < 0.05),
        (f"FV and FE exfiltration start times agree within 5% ({fv['t_switch']:.2f} vs {fe['t_switch']:.2f} d)",
         abs(fv["t_switch"] / fe["t_switch"] - 1) < 0.05),
    ]
    ok = report("V5 Uncertain (flux/head switching) surface boundary, FV and FE", checks)
    save_json("v5_uncertain_boundary", dict(results=out, checks=checks, passed=ok))
    return ok


if __name__ == "__main__":
    run()
