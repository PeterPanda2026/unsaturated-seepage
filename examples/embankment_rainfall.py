"""
Example (FEM): homogeneous earth embankment with sloping faces.

Geometry: base 44 m, height 10 m, 1V:2H slopes, crest 4 m wide, on an
impervious foundation. Reservoir level 8 m against the upstream slope.
The crest and downstream slope form one *uncertain* boundary
(BC.uncertain): rainfall flux where the soil surface is unsaturated, h = 0
where the rising water table reaches the surface (seepage / runoff).

1) steady seepage under the reservoir;
2) 10 days of rainfall (20 mm/day) on the crest and the downstream slope,
   then 20 days of drying: transient rise and fall of the phreatic surface.

This geometry cannot be represented exactly on the rectangular finite
volume grid, which is the reason for using the finite element solver.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from seepage import BC, FERichardsSolver, TriMesh, VanGenuchten  # noqa: E402

B, HGT, SLOPE, HRES = 44.0, 10.0, 2.0, 8.0          # m
RAIN, T_RAIN, T_END = 0.02, 10.0, 30.0              # m/d, d, d
x_up = lambda z: SLOPE * z                          # upstream face
x_dn = lambda z: B - SLOPE * z                      # downstream face

soil = VanGenuchten(theta_r=0.06, theta_s=0.40, alpha=2.0, n=2.0, Ks=0.5, Ss=1e-4)  # m, day
mesh = TriMesh.trapezoid(nx=88, nz=40, z_base=0.0, z_top=HGT, x_left=x_up, x_right=x_dn)

on_up = lambda x, z: np.isclose(x, x_up(z)) & (z > 1e-9)
on_dn = lambda x, z: np.isclose(x, x_dn(z)) & (z > 1e-9)
on_crest = lambda x, z: np.isclose(z, HGT)
rain = lambda x, z, t: np.where(t <= T_RAIN, RAIN, 0.0)

bcs = [BC.total_head(HRES, where=lambda x, z: on_up(x, z) & (z <= HRES + 1e-9)),   # 0 reservoir
       BC.uncertain(q=rain, where=lambda x, z: on_crest(x, z) | on_dn(x, z)
                    | (np.isclose(z, 0) & np.isclose(x, B)))]                         # 1 crest + slope
solver = FERichardsSolver(mesh, soil, bcs=bcs)

# 1) steady state (rain BC is evaluated at t = 20 d, i.e. no rain)
h0 = np.minimum(HRES - mesh.z, 0.0) - 0.5
h_ss, info = solver.solve_steady(h0, dt0=0.01, t=20.0, rtol=1e-5)
q0 = info["bc_flux"]
print(f"steady: reservoir inflow {q0[0]:.4f} m2/d, seepage-face outflow {-q0[1]:.4f} m2/d")

# 2) rainfall and drying
t_out = [0.0, 5.0, 10.0, 15.0, 30.0]
res = solver.run(h_ss, T_END, dt0=0.01, t_out=t_out, dt_max=0.25, tol=1e-5)
print(f"transient: {res.n_steps} steps, mass balance ratio {res.mass_balance_ratio:.6f}")
print(f"  cumulative inflow: reservoir {res.inflow_cum[0]:.3f}, crest+slope (rain - seepage) "
      f"{res.inflow_cum[1]:.3f} m3/m; storage change {res.storage_change:.3f} m3/m")
seep_len = float(np.sum(mesh.edge_lengths(solver._flux_edges)))
print(f"  rainfall supplied {RAIN * T_RAIN * seep_len:.3f} m3/m on {seep_len:.1f} m of surface")

fig, ax = plt.subplots(2, 1, figsize=(11, 8))
ax[0].fill([0, B, x_dn(HGT), x_up(HGT)], [0, 0, HGT, HGT], color="0.92")
for k, (t, h) in enumerate(zip(res.times, res.h)):
    ax[0].tricontour(mesh.x, mesh.z, mesh.tri, h, levels=[0.0], colors=[f"C{k}"], linewidths=1.8)
    ax[0].plot([], [], f"C{k}-", label=f"phreatic surface t={t:g} d")
ax[0].plot([0, x_up(HRES)], [HRES, HRES], "b-", lw=3, label="reservoir")
ax[0].set_aspect("equal"); ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("z [m]")
ax[0].legend(fontsize=8, loc="upper right")
ax[0].set_title("FEM: embankment, reservoir + rainfall on an uncertain (flux/seepage) boundary")
ax[1].plot(res.step_times, res.step_flux[0], label="reservoir inflow")
ax[1].plot(res.step_times, res.step_flux[1], label="net inflow through crest + slope (uncertain BC)")
ax[1].axhline(0, color="0.5", lw=0.8)
ax[1].axvline(T_RAIN, color="k", ls=":")
ax[1].set_xlabel("time [d]"); ax[1].set_ylabel("flow [m$^2$/d]"); ax[1].legend()
fig.tight_layout()
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "results", "example_embankment_rainfall.png"), dpi=130)
print("figure: results/example_embankment_rainfall.png")
