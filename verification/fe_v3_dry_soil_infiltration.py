"""
FEM verification 3 - dry-soil infiltration benchmark with P1
finite elements and a lumped mass matrix (the setting of the original paper).
Also cross-checks the FEM wetting front against the finite volume reference
(results/v3_dry_soil_infiltration.json, if it exists).
"""
import json
import os
import time

from common import RESULTS, np, plt, report, save_json

from seepage import BC, ConvergenceError, FERichardsSolver, TriMesh
from v3_dry_soil_infiltration import L, SOIL, T_END, front_elevation


def simulate(nz, dt, form):
    m = TriMesh.column(L, nz)
    bcs = [BC.head(-1000.0, where=lambda x, z: np.isclose(z, 0.0)),
           BC.head(-75.0, where=lambda x, z: np.isclose(z, L))]
    s = FERichardsSolver(m, SOIL, bcs=bcs, form=form, relax=1.0 if form == "mixed" else 0.5)
    r = s.run(np.full(m.n, -1000.0), T_END, dt, fixed_dt=True, tol=1e-4, max_iter=200)
    col = np.isclose(m.x, 0.0)
    return m.z[col], r.h[-1][col], r


def run(plot=True):
    t0 = time.time()
    z_ref, h_ref, r_ref = simulate(200, 10.0, "mixed")
    zf_ref = front_elevation(z_ref, h_ref)
    print(f"  FE reference (dz=0.5 cm, dt=10 s): front z={zf_ref:.2f} cm, "
          f"MB ratio={r_ref.mass_balance_ratio:.6f} ({time.time() - t0:.1f} s)")
    fv_front = None
    fv_json = os.path.join(RESULTS, "v3_dry_soil_infiltration.json")
    if os.path.exists(fv_json):
        with open(fv_json) as f:
            fv_front = json.load(f)["reference"]["front_z"]
        print(f"  FV reference front z={fv_front:.2f} cm -> FE-FV difference {zf_ref - fv_front:+.2f} cm")

    rows, profiles = [], {}
    for form in ("mixed", "h"):
        for dt in (30.0, 120.0, 600.0):
            t0 = time.time()
            try:
                z, h, r = simulate(100, dt, form)
            except ConvergenceError as exc:
                print(f"  {form:5s} dt={dt:5.0f} s: did not converge ({exc})")
                rows.append(dict(form=form, dt=dt, converged=False))
                continue
            zf = front_elevation(z, h)
            rows.append(dict(form=form, dt=dt, converged=True, mb_ratio=r.mass_balance_ratio,
                             front_z=zf, front_err=zf - zf_ref, cpu_s=time.time() - t0))
            profiles[(form, dt)] = (z, h)
            print(f"  FE {form:5s} dt={dt:5.0f} s: MB ratio={r.mass_balance_ratio:.5f}  front z={zf:6.2f} cm "
                  f"(err {zf - zf_ref:+.2f}) ({time.time() - t0:.1f} s)")

    if plot:
        fig, ax = plt.subplots(1, 2, figsize=(12, 5.5))
        for k, form in enumerate(("mixed", "h")):
            ax[k].plot(h_ref, z_ref, "k-", lw=2.5, label="FE reference (dz=0.5, dt=10 s)")
            for j, dt in enumerate((30.0, 120.0, 600.0)):
                if (form, dt) in profiles:
                    z, h = profiles[(form, dt)]
                    ax[k].plot(h, z, f"C{j}--", label=f"dz=1 cm, dt={dt:g} s")
            ax[k].set_xlabel("pressure head h [cm]"); ax[k].set_ylabel("elevation z [cm]")
            ax[k].set_title(f"FEM, dry-soil infiltration benchmark, t = 1 d: {form}-form")
            ax[k].legend(fontsize=8, loc="lower left")
        fig.tight_layout()
        fig.savefig(f"{RESULTS}/fe_v3_dry_soil_infiltration.png", dpi=130)
        plt.close(fig)

    mixed = [r for r in rows if r["form"] == "mixed" and r["converged"]]
    hform = [r for r in rows if r["form"] == "h" and r["converged"]]
    m120 = next(r for r in mixed if r["dt"] == 120.0)
    checks = [
        ("mixed form converged for every dt", len(mixed) == 3),
        ("mixed form mass balance ratio within 1e-4 of 1", all(abs(r["mb_ratio"] - 1) < 1e-4 for r in mixed)),
        ("h-form mass balance error grows with dt and exceeds 1%",
         len(hform) >= 2 and abs(hform[-1]["mb_ratio"] - 1) > abs(hform[0]["mb_ratio"] - 1)
         and abs(hform[-1]["mb_ratio"] - 1) > 0.01),
        (f"mixed dz=1 cm, dt=120 s front within 1 cm of FE reference ({m120['front_err']:+.2f} cm)",
         abs(m120["front_err"]) < 1.0),
    ]
    if fv_front is not None:
        checks.append((f"FE and FV reference wetting fronts agree within 1 cm ({zf_ref - fv_front:+.2f} cm)",
                       abs(zf_ref - fv_front) < 1.0))
    ok = report("FE-V3 dry-soil infiltration benchmark, finite elements", checks)
    save_json("fe_v3_dry_soil_infiltration", dict(reference=dict(front_z=zf_ref, mb_ratio=r_ref.mass_balance_ratio),
                                       fv_reference_front=fv_front, rows=rows, checks=checks, passed=ok))
    return ok


if __name__ == "__main__":
    run()
