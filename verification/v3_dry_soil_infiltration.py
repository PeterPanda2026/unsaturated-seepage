"""
Verification 3 - classic 1-D infiltration into dry soil (van Genuchten soil).

Column 100 cm, theta_s = 0.368, theta_r = 0.102, alpha = 0.0335 1/cm, n = 2,
Ks = 0.00922 cm/s. Initial h = -1000 cm; h = -75 cm at the surface and
h = -1000 cm at the base; simulated time 1 day.

This benchmark is commonly used to show that the pressure-head form
of the Richards equation loses mass (mass-balance ratio drifting from 1 as dt
grows) while the mixed form with modified Picard iteration is perfectly
mass-conservative. The checks reproduce that finding and verify that the
mixed-form solution on a 1 cm grid agrees with a fine
reference solution (dz = 0.25 cm, dt = 5 s).
"""
import time

from common import RESULTS, np, plt, report, save_json

from seepage import BC, ConvergenceError, Grid, RichardsSolver, VanGenuchten

L, T_END = 100.0, 86400.0
SOIL = VanGenuchten(theta_r=0.102, theta_s=0.368, alpha=0.0335, n=2.0, Ks=0.00922)


def simulate(nz, dt, form):
    g = Grid.column(L, nz)
    # The h-form Picard iteration falls into a 2-cycle at the sharp front in
    # this very dry soil; under-relaxation (0.5) restores convergence without
    # changing the converged discrete solution.
    s = RichardsSolver(g, SOIL, form=form, relax=1.0 if form == "mixed" else 0.5,
                       bcs={"bottom": BC.head(-1000.0), "top": BC.head(-75.0)})
    r = s.run(np.full(g.n, -1000.0), T_END, dt, fixed_dt=True, tol=1e-4, max_iter=200)
    return g, r


def front_elevation(z, h, level=-500.0):
    """Elevation where the wetting front crosses h = level (z upward)."""
    idx = np.flatnonzero(np.diff(np.sign(h - level)) != 0)
    k = idx[-1]
    return z[k] + (level - h[k]) * (z[k + 1] - z[k]) / (h[k + 1] - h[k])


def run(plot=True):
    t0 = time.time()
    g_ref, r_ref = simulate(400, 5.0, "mixed")
    h_ref = r_ref.h[-1]
    zf_ref = front_elevation(g_ref.z, h_ref)
    print(f"  reference (dz=0.25 cm, dt=5 s): front at z={zf_ref:.2f} cm "
          f"(depth {L - zf_ref:.2f} cm), MB ratio={r_ref.mass_balance_ratio:.6f}, "
          f"infiltrated={r_ref.inflow_cum['top']:.4f} cm ({time.time() - t0:.1f} s)")

    rows = []
    profiles = {}
    for form in ("mixed", "h"):
        for dt in (10.0, 30.0, 120.0, 600.0):
            t0 = time.time()
            try:
                g, r = simulate(100, dt, form)
            except ConvergenceError as exc:
                print(f"  {form:5s} dt={dt:5.0f} s: did not converge ({exc})")
                rows.append(dict(form=form, dt=dt, converged=False))
                continue
            h = r.h[-1]
            href = np.interp(g.z, g_ref.z, h_ref)
            zf = front_elevation(g.z, h)
            row = dict(form=form, dt=dt, converged=True, mb_ratio=r.mass_balance_ratio,
                       front_z=zf, front_err=zf - zf_ref, mean_abs_err_h=np.mean(np.abs(h - href)),
                       infiltration=r.inflow_cum["top"], storage=r.storage_change,
                       iterations=r.n_iterations, cpu_s=time.time() - t0)
            rows.append(row)
            profiles[(form, dt)] = (g.z, h)
            print(f"  {form:5s} dt={dt:5.0f} s: MB ratio={row['mb_ratio']:.5f}  front z={zf:6.2f} cm "
                  f"(err {zf - zf_ref:+.2f})  mean|h-h_ref|={row['mean_abs_err_h']:.2f} cm "
                  f"({row['cpu_s']:.1f} s)")

    if plot:
        fig, ax = plt.subplots(1, 2, figsize=(12, 5.5))
        for k, form in enumerate(("mixed", "h")):
            ax[k].plot(h_ref, g_ref.z, "k-", lw=2.5, label="reference (mixed, dz=0.25, dt=5 s)")
            for j, dt in enumerate((10.0, 30.0, 120.0, 600.0)):
                if (form, dt) in profiles:
                    z, h = profiles[(form, dt)]
                    ax[k].plot(h, z, f"C{j}--", label=f"dz=1 cm, dt={dt:g} s")
            ax[k].set_xlabel("pressure head h [cm]")
            ax[k].set_ylabel("elevation z [cm] (surface at 100)")
            ax[k].set_title(f"dry-soil infiltration benchmark problem, t = 1 d: {form}-form")
            ax[k].set_ylim(0, 100)
            ax[k].legend(fontsize=8, loc="lower left")
        fig.tight_layout()
        fig.savefig(f"{RESULTS}/v3_dry_soil_infiltration.png", dpi=130)
        plt.close(fig)

    mixed = [r for r in rows if r["form"] == "mixed" and r["converged"]]
    hform = [r for r in rows if r["form"] == "h" and r["converged"]]
    mixed120 = next(r for r in mixed if r["dt"] == 120.0)
    checks = [
        ("mixed form converged for every dt", len(mixed) == 4),
        ("mixed form mass balance ratio within 1e-4 of 1 for every dt (expected: = 1.00)",
         all(abs(r["mb_ratio"] - 1) < 1e-4 for r in mixed)),
        ("h-form mass balance error grows with dt and exceeds 1% at the largest dt that converged "
         "(expected: h-form loses mass)",
         len(hform) >= 2 and abs(hform[-1]["mb_ratio"] - 1) > abs(hform[0]["mb_ratio"] - 1)
         and abs(hform[-1]["mb_ratio"] - 1) > 0.01),
        (f"mixed form dz=1 cm, dt=120 s: wetting front within 1 cm of reference "
         f"({mixed120['front_err']:+.2f} cm)", abs(mixed120["front_err"]) < 1.0),
        ("reference solution conserves mass (|MB-1| < 1e-4)", abs(r_ref.mass_balance_ratio - 1) < 1e-4),
    ]
    ok = report("V3 dry-soil infiltration benchmark", checks)
    save_json("v3_dry_soil_infiltration", dict(reference=dict(front_z=zf_ref, mb_ratio=r_ref.mass_balance_ratio,
                                                   infiltration=r_ref.inflow_cum["top"]),
                                    rows=rows, checks=checks, passed=ok))
    return ok


if __name__ == "__main__":
    run()
