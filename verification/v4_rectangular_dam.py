"""
Verification 4 - steady saturated-unsaturated seepage through a rectangular
dam with a seepage face, compared with the exact discharge formula
(the Dupuit formula, which is exact for a rectangular dam):

        q = K (H1^2 - H2^2) / (2 L)

The formula is exact for the classical free-surface (saturated-only) problem,
including the seepage face. In a variably saturated model, extra water
flows through the capillary zone above the phreatic line, so the computed
discharge must be slightly larger than the exact value and must approach it as the
capillary rise shrinks (large van Genuchten alpha). That limit is the test.

Dam: L = 10 m long, 12 m high, upstream pool H1 = 10 m, tailwater H2 = 2 m,
Ks = 1 m/d. Upstream face below the pool: total head H1; downstream face
below the tailwater: total head H2; downstream face above the tailwater:
seepage face; crest and base: no flow.
"""
import time

from common import RESULTS, np, plt, report, save_json

from seepage import BC, Grid, RichardsSolver, VanGenuchten
from seepage.analytical import dam_discharge_exact

L, HD, H1, H2, KS = 10.0, 12.0, 10.0, 2.0, 1.0
Q_EXACT = dam_discharge_exact(KS, H1, H2, L)


def solve(alpha, n_vg, nx, nz):
    soil = VanGenuchten(theta_r=0.05, theta_s=0.35, alpha=alpha, n=n_vg, Ks=KS, Ss=1e-4)
    g = Grid.uniform(L, HD, nx, nz)
    bcs = {"left": [BC.total_head(H1, where=lambda x, z: z < H1)],
           "right": [BC.total_head(H2, where=lambda x, z: z < H2), BC.seepage()]}
    s = RichardsSolver(g, soil, bcs=bcs)
    H_dupuit = np.sqrt(H1 ** 2 - (H1 ** 2 - H2 ** 2) * g.x / L)  # initial guess
    h, info = s.solve_steady(H_dupuit - g.z, dt0=0.01, tol=1e-6, rtol=1e-5, max_steps=500)
    bf = info["boundary_flux"]
    act = s.seep_active["right"]
    exit_z = g.ze[1:][act].max() if act is not None and act.any() else H2
    return g, h, dict(q_in=bf["left"].sum(), q_out=-bf["right"].sum(), exit_height=exit_z,
                      seepage_outflow=-bf["right"][g.zc >= H2].sum())


def run(plot=True):
    soil_rows = []
    fields = {}
    for alpha, n_vg in [(1.0, 2.5), (2.0, 3.0), (5.0, 4.0), (10.0, 5.0)]:
        t0 = time.time()
        g, h, res = solve(alpha, n_vg, 40, 48)
        res.update(alpha=alpha, n=n_vg, rel_diff=res["q_in"] / Q_EXACT - 1.0, cpu_s=time.time() - t0)
        soil_rows.append(res)
        fields[alpha] = (g, h)
        print(f"  alpha={alpha:5.1f}/m n={n_vg}: q_in={res['q_in']:.4f} q_out={res['q_out']:.4f} m2/d "
              f"(exact {Q_EXACT:.4f}, diff {100 * res['rel_diff']:+.2f}%), "
              f"seepage face top z={res['exit_height']:.2f} m ({res['cpu_s']:.1f} s)")

    grid_rows = []
    for nx, nz in [(20, 24), (40, 48), (80, 96)]:
        t0 = time.time()
        _, _, res = solve(10.0, 5.0, nx, nz)
        res.update(nx=nx, nz=nz, rel_diff=res["q_in"] / Q_EXACT - 1.0, cpu_s=time.time() - t0)
        grid_rows.append(res)
        print(f"  grid {nx}x{nz} (alpha=10): q={res['q_in']:.4f} ({100 * res['rel_diff']:+.2f}%) "
              f"({res['cpu_s']:.1f} s)")

    if plot:
        fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
        g, h = fields[10.0]
        H = g.as2d(h + g.z)
        cs = ax[0].contour(g.xc, g.zc, H, levels=np.arange(2.5, 10, 0.5), colors="b", linewidths=0.8)
        ax[0].clabel(cs, fontsize=7, fmt="%.1f")
        ax[0].contour(g.xc, g.zc, g.as2d(h), levels=[0.0], colors="r", linewidths=2)
        xx = np.linspace(0, L, 100)
        ax[0].plot(xx, np.sqrt(H1 ** 2 - (H1 ** 2 - H2 ** 2) * xx / L), "k--", label="Dupuit parabola")
        ax[0].plot([], [], "r-", lw=2, label="h = 0 (phreatic surface, FV)")
        ax[0].plot([], [], "b-", lw=0.8, label="total head [m]")
        ax[0].set_xlim(0, L); ax[0].set_ylim(0, HD); ax[0].set_aspect("equal")
        ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("z [m]")
        ax[0].set_title("Rectangular dam, alpha = 10 1/m (40x48)")
        ax[0].legend(fontsize=8, loc="upper right")
        a = [r["alpha"] for r in soil_rows]
        ax[1].semilogx(a, [r["q_in"] for r in soil_rows], "o-", label="FV saturated-unsaturated")
        ax[1].axhline(Q_EXACT, color="k", ls="--", label="exact (no capillarity)")
        ax[1].set_xlabel("van Genuchten alpha [1/m] (larger = thinner capillary zone)")
        ax[1].set_ylabel("discharge q [m$^2$/d]")
        ax[1].set_title("Discharge -> exact as capillarity vanishes")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(f"{RESULTS}/v4_rectangular_dam.png", dpi=130)
        plt.close(fig)

    diffs = [r["rel_diff"] for r in soil_rows]
    checks = [
        ("inflow = outflow at steady state (|q_in - q_out| < 0.01% of q) for all soils",
         all(abs(r["q_in"] - r["q_out"]) < 1e-4 * Q_EXACT for r in soil_rows)),
        ("variably saturated discharge >= exact for every soil (capillary flow adds discharge)",
         all(d > 0 for d in diffs)),
        ("discharge approaches exact monotonically as alpha increases", bool(np.all(np.diff(diffs) < 0))),
        (f"alpha = 10 1/m: discharge within 2% of exact ({100 * diffs[-1]:+.2f}%)", abs(diffs[-1]) < 0.02),
        ("alpha = 10 1/m: grid-converged (80x96 vs 40x48 differ by < 0.5%)",
         abs(grid_rows[-1]["q_in"] / grid_rows[-2]["q_in"] - 1) < 0.005),
        ("a seepage face develops above the tailwater (exit point > H2)",
         all(r["exit_height"] > H2 for r in soil_rows)),
    ]
    ok = report("V4 Rectangular dam vs exact discharge", checks)
    save_json("v4_rectangular_dam", dict(q_exact=Q_EXACT, soils=soil_rows, grids=grid_rows,
                                         checks=checks, passed=ok))
    return ok


if __name__ == "__main__":
    run()
