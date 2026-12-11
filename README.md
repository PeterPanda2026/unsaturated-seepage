# Saturated–unsaturated seepage solver (Richards equation)

Python solvers for variably saturated groundwater flow (seepage) in a 1-D soil column, a
2-D vertical section or a 3-D domain, in two independent discretisations:

* **Finite volume (FV):** `RichardsSolver`, cell-centred, on a structured rectangular grid
  (1-D and 2-D).
* **Finite element (FEM):** `FERichardsSolver`, Galerkin with linear (P1) elements on
  unstructured meshes: triangles in 2-D (`TriMesh`) and tetrahedra in 3-D (`TetMesh`), so
  sloping faces and irregular geometry are represented exactly.

Both solvers share the soil models and boundary-condition objects. Both are verified against
the same exact analytical solutions and benchmark problems, and against each other.

## Contents

```
unsaturated_seepage/
├── seepage/                 solver package
│   ├── soil.py              SWCC/K models: van Genuchten–Mualem, Gardner, Haverkamp,
│   │                        Brooks–Corey, Fredlund–Xing (+ Fredlund–Xing K)
│   ├── mesh.py              structured x–z grid (1-D column = one cell wide)
│   ├── solver.py            FV Richards solver, boundary conditions, steady/transient drivers
│   ├── fem.py               FEM Richards solver (2-D and 3-D) + meshes (TriMesh, TetMesh)
│   └── analytical.py        analytical solutions used for verification
├── verification/
│   ├── v1_infiltration_1d.py         1-D transient infiltration (exact solution)
│   ├── v2_unsaturated_2d.py          2-D transient + steady flow (exact solution)
│   ├── v3_dry_soil_infiltration.py   infiltration into dry soil (mass-balance benchmark)
│   ├── v4_rectangular_dam.py         dam with seepage face vs exact discharge
│   ├── fe_v1 … fe_v4_*.py        the same four cases with the FEM solver (+ FE-vs-FV checks)
│   ├── v5_uncertain_boundary.py      uncertain boundary, FV + FEM (exact answers)
│   ├── v6_swcc_models.py             SWCC models, FV + FEM
│   ├── fe3_v1_unsaturated_3d.py      3-D FEM vs exact 3-D solution
│   ├── fe3_v2_boundaries_3d.py       3-D FEM seepage face and uncertain boundary
│   └── run_all.py                runs everything (or `fv` / `fe` / `3d` only), writes results/summary*.md
├── examples/
│   └── embankment_rainfall.py    FEM: sloped embankment, reservoir + rainfall (transient)
└── results/                 figures (*.png), metrics (*.json), summary.md, run_all.log
```

Requirements: Python 3.9+, numpy, scipy, matplotlib (`pip install -r requirements.txt`).

```powershell
cd verification; python run_all.py
```

`python run_all.py fe` runs only the finite element cases (2-D and 3-D), `python run_all.py fv`
only the finite volume cases, and `python run_all.py 3d` only the 3-D cases. The full suite
takes about 25 minutes on a desktop PC.

## Method

Mixed form of the Richards equation, with z positive upward and total head H = h + z:

    ∂θ(h)/∂t + Ss·Sw·∂h/∂t = ∇·[K(h) ∇(h + z)]

* **Space, FV:** cell-centred finite volumes with two-point fluxes on a structured grid. Face
  conductivity uses the arithmetic mean by default (harmonic or geometric optional).
  Heterogeneous soils are handled per cell through a material index array.
* **Space, FEM:** Galerkin P1 triangles (2-D) or tetrahedra (3-D) with nodal unknowns.
  Element conductivity is the mean of K at the element's nodes; gravity enters through the
  total head H = h + z, with z always the last (vertical) coordinate. The mass matrix is
  **lumped**, which prevents spurious oscillations at sharp
  wetting fronts in dry soil. Fluxes through prescribed-head and seepage nodes are the
  consistent nodal reactions, so the global water balance closes. Soils are assigned per
  element. `TriMesh` and `TetMesh` can be built from any node/element arrays (e.g. from an
  external mesher) or with the built-in generators: rectangle, column and mapped trapezoid in
  2-D; box, column, structured (curvilinear) grid and extruded cross-section in 3-D (each
  hexahedron split into 6 conforming tetrahedra).
* **Linear solver, FEM:** the Picard matrix is symmetric positive definite. 2-D meshes and
  small 3-D meshes use SciPy's direct sparse solver; 3-D meshes above 3000 nodes use
  Jacobi-preconditioned conjugate gradients (`linear_solver="auto"`, or force `"direct"` /
  `"cg"`). A 36,000-node 3-D steady problem solves in about a minute.
* **Time:** backward Euler with adaptive steps driven by the iteration count, or a fixed dt.
* **Nonlinearity:** modified Picard iteration in mixed form. The
  storage term is kept in θ form, so the scheme conserves mass exactly. A pure pressure-head
  form (`form="h"`) is included for comparison, and optional under-relaxation (`relax`) helps
  with very dry soils.
* **Soil-water characteristic curves (SWCC) and conductivity functions:** see the table
  below. Different soils can be combined in one model (material index per cell or element).
* **Boundary conditions** (any mix along each side): prescribed flux, pressure head, total
  head, **seepage face**, and **uncertain boundary** (see below).

### SWCC models (`seepage/soil.py`)

| Class | Retention curve θ(h) | Conductivity K(h) | Parameters |
|---|---|---|---|
| `VanGenuchten` | van Genuchten | Mualem | θr, θs, α, n, Ks, l = 0.5 |
| `Gardner` | exponential, Gardner | exponential | θr, θs, α, Ks |
| `Haverkamp` | Haverkamp | Haverkamp | θr, θs, A, B, Ks, Ak, γ |
| `BrooksCorey` | Brooks–Corey, air-entry head hb | Burdine, Ks·Se^(3+2/λ) (default), or Mualem | θr, θs, hb, λ, Ks |
| `FredlundXing` | Fredlund–Xing, with correction factor C(ψ) | Fredlund–Xing integral, computed numerically from the SWCC once and tabulated | θs, a, n, m, Ks, ψr, ψmax (10⁶ kPa in model length units), ψaev |

All models provide θ(h), K(h) and the analytic capacity C(h) = dθ/dh. For `FredlundXing`,
θ → 0 at ψmax, so θr = 0. The lower limit of the FXH integral, `psi_aev`, defaults to
10⁻³·a; set it to the measured air-entry value if you have one.

### Uncertain boundary (`BC.uncertain(q, h_max=0)`)

Some boundaries change type during the simulation, and which type applies at each point is
part of the solution. A typical case is a ground surface or slope face whose groundwater
table rises over time:

| State | Condition imposed | Switches to the other state when |
|---|---|---|
| flux-controlled (unsaturated surface) | inflow = q(x, z, t): rain > 0, evaporation < 0 | the boundary pressure would exceed `h_max`, i.e. the water table or a perched saturated zone reaches the surface |
| head-controlled (saturated surface) | h = `h_max` (0 = no ponding; > 0 = allowed ponding depth). The actual flux is computed: infiltration limited by the soil (excess rain becomes runoff), or groundwater exfiltration | the soil could absorb more than the supply q (head-controlled inflow > q) |

The state is resolved per face (FV) or per node (FEM) inside every time step. In FV, both
switching tests use the same quantity: the flux the face would admit if head-controlled.
Because that flux is monotonic in the boundary pressure, the two states are complementary
and cannot flip back and forth. The seepage face is the special case `q = 0`. Actual
boundary fluxes, including runoff and seepage, appear in the flux bookkeeping, and the
water balance closes.

```python
rain = lambda x, z, t: np.where(t < 10.0, 0.02, 0.0)          # m/d
bcs = {"top": BC.uncertain(q=rain),                           # FV: rain / ponding / seepage
       "bottom": BC.total_head(lambda x, z, t: 2.0 + 0.2 * t)}  # rising groundwater
# FEM: BC.uncertain(q=rain, where=lambda x, z: on_slope(x, z)) in the BC list
```
* **Steady state:** pseudo-transient continuation with dt growing until the cell imbalance
  is negligible.
* **Mass balance:** the solver tracks cumulative boundary inflow per side and the change in
  storage, and reports the mass-balance ratio (storage change / net boundary inflow).

### Example (finite volume)

```python
import numpy as np
from seepage import Grid, VanGenuchten, RichardsSolver, BC

soil = VanGenuchten(theta_r=0.05, theta_s=0.35, alpha=2.0, n=3.0, Ks=1.0)   # m, day
g = Grid.uniform(Lx=10.0, Lz=12.0, nx=40, nz=48)
bcs = {"left":  BC.total_head(10.0, where=lambda x, z: z < 10.0),
       "right": [BC.total_head(2.0, where=lambda x, z: z < 2.0), BC.seepage()],
       "top":   BC.flux(0.01)}                    # 1 cm/day of rainfall infiltration
solver = RichardsSolver(g, soil, bcs=bcs)

h_ss, info = solver.solve_steady(np.full(g.n, 2.0) - g.z, dt0=0.01)            # steady state
res = solver.run(h_ss, t_end=30.0, dt0=0.01, t_out=[1, 10, 30])                 # transient
print(res.mass_balance_ratio, info["boundary_flux"]["left"].sum())
```

### Example (finite element)

FEM boundary conditions are a **list** of `BC` objects, each with a `where(x, z)` selector.
Head and seepage BCs select boundary nodes; flux BCs select boundary edges by their midpoint.
The first match wins, and unmatched boundary is no-flow. Fluxes are reported per BC index.

```python
from seepage import TriMesh, FERichardsSolver, BC, VanGenuchten
import numpy as np

soil = VanGenuchten(theta_r=0.06, theta_s=0.40, alpha=2.0, n=2.0, Ks=0.5)
mesh = TriMesh.trapezoid(nx=88, nz=40, z_base=0, z_top=10,
                         x_left=lambda z: 2 * z, x_right=lambda z: 44 - 2 * z)   # 1V:2H slopes
up = lambda x, z: np.isclose(x, 2 * z) & (z > 0)
dn = lambda x, z: np.isclose(x, 44 - 2 * z) & (z > 0)
bcs = [BC.total_head(8.0, where=lambda x, z: up(x, z) & (z <= 8.0)),   # reservoir
       BC.seepage(where=dn)]                                           # downstream slope
fe = FERichardsSolver(mesh, soil, bcs=bcs)
h, info = fe.solve_steady(np.minimum(8.0 - mesh.z, 0) - 0.5, dt0=0.01)
print("discharge", info["bc_flux"][0])
```

### Example (3-D finite element)

In 3-D the `where` selectors take `(x, y, z)` and value callables take `(x, y, z, t)`; flux
BCs select boundary triangles by their centroid.

```python
from seepage import TetMesh, FERichardsSolver, BC, VanGenuchten
import numpy as np

# 20 m x 10 m x 6 m block, water table at z = 2 m, rain on a 4 m x 4 m patch
soil = VanGenuchten(theta_r=0.06, theta_s=0.40, alpha=2.0, n=2.0, Ks=0.5)
mesh = TetMesh.box(20, 10, 6, nx=20, ny=10, nz=12)
patch = lambda x, y, z: np.isclose(z, 6) & (abs(x - 10) <= 2) & (abs(y - 5) <= 2)
bcs = [BC.total_head(2.0, where=lambda x, y, z: np.isclose(z, 0)),  # water table
       BC.uncertain(q=0.3, where=patch)]                             # rain, may pond
fe = FERichardsSolver(mesh, soil, bcs=bcs)
r = fe.run(2.0 - mesh.z, t_end=5.0, dt0=0.01)
print("mass balance", r.mass_balance_ratio)            # 1.0000000
```

`examples/embankment_rainfall.py` extends the 2-D case: it adds 10 days of rainfall on the crest
and downstream slope, then 20 days of drying. The crest and slope are one **uncertain
boundary**: rain where the surface is unsaturated, seepage where the water table reaches it. The phreatic surface and the seepage-face
outflow rise and then recede, and the mass-balance ratio is 1.000000
(`results/example_embankment_rainfall.png`). In that example the rainfall flux is applied
per unit length of slope.

## Verification

Every case runs with `python run_all.py`. Results from the runs on this machine:

### Finite volume solver

| # | Case | Reference | Key result | Status |
|---|------|-----------|------------|--------|
| V1 | 1-D transient infiltration above a water table (Gardner soil, flux raised from 0.1 to 0.9 cm/h) | exact series solution | Max head error 0.021 cm on a 23 cm head range at dz = 0.5 cm. The error drops steadily as dz and dt are refined together (observed order 1.3–1.6). Mass-balance ratio is 1.00000000. | PASS |
| V2 | 2-D square, dry initial state, partly saturated top boundary | exact series solution (transient and steady) | Steady error at 80×80 is 7.8 mm (0.05 % of \|hr\|), with observed spatial order 1.5 → 1.8 (tending to 2). At 40×40 the transient error is at most 0.10 m and is largest at early time. Mass-balance ratio is 1.00000000. | PASS |
| V3 | Infiltration into dry van Genuchten soil, 1 day | dry-soil infiltration benchmark | Mixed form: mass-balance ratio 1.0000 for dt = 10–600 s, and the front is within 0.6 cm of a fine reference (dz = 0.25 cm). Pressure-head form: mass-balance ratio falls as dt grows (0.980, 0.959, 0.903 and 0.766 for dt = 10, 30, 120 and 600 s). At 600 s the front is 2.9 cm off. This reproduces the known mass loss of the pressure-head form. | PASS |
| V4 | Rectangular dam (L = 10 m, H1 = 10 m, H2 = 2 m) with a seepage face | exact discharge q = K(H1²−H2²)/2L = 4.80 m²/d | Discharge falls monotonically toward the exact value as capillarity is reduced (+5.3 %, +3.3 %, +1.6 %, +0.9 % for α = 1, 2, 5, 10 m⁻¹). The answer is grid-converged (80×96 and 40×48 differ by 0.02 %), inflow equals outflow, and a seepage face forms up to z ≈ 4.3 m. | PASS |

### Finite element solver (same cases)

| # | Key result | Status |
|---|------------|--------|
| FE-V1 | Max head error 0.019 cm at dz = 0.5 cm. The error drops steadily with refinement (observed order 1.2–1.5). Mass-balance ratio is 1.00000000. | PASS |
| FE-V2 | Steady error at 80×80 is 11.9 mm (0.08 % of \|hr\|), with observed order 1.58 → 1.81 → **1.93**. At 40×40 the transient error is at most 0.14 m. Mass-balance ratio is 1.00000000. | PASS |
| FE-V3 | Mixed form: mass-balance ratio 1.0000 for dt = 30–600 s, and the front is within 0.5 cm of the FE reference. The FE and FV reference fronts differ by 0.17 cm. Pressure-head form: ratio 0.87, 0.83 and 0.73 for dt = 30, 120 and 600 s. | PASS |
| FE-V4 | Discharge is +5.4 %, +3.3 %, +1.7 % and +0.9 % above the exact value for α = 1, 2, 5, 10 m⁻¹ and is grid-converged. FE and FV discharges agree within **0.07 %**. | PASS |

### Uncertain boundary (V5, both solvers)

`verification/v5_uncertain_boundary.py` uses a 10 m column of Gardner soil (Ks = 0.1 m/d)
whose surface is an uncertain boundary. All three sub-cases have exact answers.

| Sub-case | Exact answer | FV | FEM |
|---|---|---|---|
| (a) rain 0.05 m/d < Ks, water table at base | surface stays flux-controlled; steady profile = exact steady solution | never switches, max error 0.2 mm | never switches, max error 0.7 mm |
| (b) rain 0.3 m/d > Ks | surface ponds; steady infiltration = Ks, runoff = q − Ks | ponds at 0.408 d, infiltration 0.10000 | ponds at 0.401 d, infiltration 0.10000 |
| (c) no rain, base head rising 2 → 12 m over 50 d | switch only once base head ≥ surface elevation; final exfiltration Ks·(12−10)/10 = 0.02 m/d | switches at 61.35 d, 0.02000 m/d | switches at 61.35 d, 0.02000 m/d |

Mass-balance ratios are 1.0000001 or better. FV and FEM agree on the switching times (within
2 % for ponding; identical for exfiltration). Figure: `results/v5_uncertain_boundary.png`.

### SWCC models (V6, both solvers)

`verification/v6_swcc_models.py`:

* **Consistency of all five models:** analytic C(h) equals dθ/dh (largest error 1.5×10⁻⁸ of
  the peak capacity), θ(0) = θs, K(0) = Ks, and both θ and K are monotonic. For Fredlund–Xing,
  θ(ψmax) = 0 exactly.
* **Fredlund–Xing integral:** for a Brooks–Corey SWCC the FXH integral has the closed
  form Kr = Se^(2+2/λ). The numerical routine reproduces it to 5×10⁻¹⁵.
* **Solver test:** Brooks–Corey (R² = 0.994) and Fredlund–Xing (R² = 0.999) were fitted to
  the van Genuchten SWCC of the dry-soil benchmark (V3). That infiltration problem was then
  solved with each model by both solvers. Water balance closes in every run, and the FV and
  FEM wetting fronts agree within 0.1 cm for all three models.
* **Model sensitivity:** the three retention curves are nearly identical over the fitted
  range, yet the computed wetting fronts differ strongly: z = 42.9 cm (vG), 34.9 cm (BC)
  and 1.3 cm (FX, reaching the column base). The cause is the conductivity functions. The
  FXH conductivity decreases far more slowly with suction than Mualem or Burdine (figure
  `results/v6_swcc_models.png`). Choosing the K function matters as much as fitting the
  SWCC.

The FV and FEM solvers share no discretisation code. Their agreement with each other, as well
as with the analytical solutions, is an independent cross-check.

Figures: `results/v1_infiltration_1d.png`, `v2_unsaturated_2d.png`, `v3_dry_soil_infiltration.png`,
`v4_rectangular_dam.png` and the matching `fe_*.png` files. Detailed metrics are in the
matching `.json` files.

### 3-D finite element solver (FE3-V1, FE3-V2)

| # | Case | Reference | Key result | Status |
|---|------|-----------|------------|--------|
| FE3-V1 | 15.24 × 10 × 15.24 m box, dry initial state, top wetted to saturation at its centre (3-D version of V2) | exact 3-D series solution (transient and steady) | Steady error on 32³ (35,937 nodes) is 61 mm (0.4 % of \|hr\|); observed order 1.29 → 1.68 (tending to 2). Transient error on 24³ is at most 0.24 m, largest at t = 1 d, and falls with refinement (0.14 → 0.055 → 0.030 m RMS). Mass-balance ratio is 1.00000000. Direct and CG linear solvers agree to 2×10⁻¹⁴ m. | PASS |
| FE3-V2 (A) | V4 dam extruded 1 m in y, no-flow end faces | exact discharge, 2-D FEM | Discharge +0.93 % above exact, the same as 2-D; it matches the 2-D FEM discharge on the same section mesh to 1×10⁻⁶ relative. Inflow equals outflow. | PASS |
| FE3-V2 (B) | V5(b), heavy rain on a 3-D column with an uncertain surface | Ks, 2-D FEM | Ponds; steady infiltration 0.10000 = Ks. The ponding time converges toward the 2-D value with refinement (gap 3.6 % → 1.1 % → 0.95 % for nz = 100, 200, 400). | PASS |
| FE3-V2 (C) | V5(c), water table rising under a 3-D column | exact final exfiltration, 2-D FEM | Switches at 61.35 d (same as 2-D), final exfiltration 0.02000 m/d (exact). Mass-balance ratio 1.0000000. | PASS |

Figures: `results/fe3_v1_unsaturated_3d.png`, `results/fe3_v2_boundaries_3d.png`.

### Notes on the benchmarks

* **V1 and V2** use the Gardner exponential soil model. With it, the transform u = e^{αh}
  turns the Richards equation into a linear equation, so exact series solutions exist; they
  are implemented in `seepage/analytical.py`. V1 uses α = 0.1 cm⁻¹, Ks = 1 cm/h,
  θs = 0.40, θr = 0.06 and L = 100 cm. V2 uses a 15.24 m square with αL = 2.5 and
  hr = −15.24 m. The analytical series were checked independently. They reproduce their own
  initial and final steady states and boundary values, and they converge as more terms are
  added (at t = 0 the series converges slowly at the top boundary, as expected).
* **V3** has no closed-form solution. It is checked with a fine-grid reference and with the
  well-known mass-balance behaviour of the mixed and pressure-head forms.
* **V4:** the discharge formula (Dupuit's, which is exact for a rectangular dam) holds
  exactly for the saturated-only free-surface problem. A variably
  saturated model must give slightly more discharge because water also flows through the
  capillary zone. The test therefore checks the limit as the capillary zone thins.

### Limitations

* The FV solver uses structured rectangular grids only, so sloping surfaces must be stepped.
  Use the FEM solver for irregular geometry.
* 3-D is available in the FEM solver only; the FV solver is 1-D/2-D.
* There is no built-in unstructured mesh *generator*. `TriMesh` and `TetMesh` accept any
  external mesh (e.g. from gmsh) and have mapped generators for simple shapes.
* 2-D meshes always use the direct sparse solver, so very large 2-D problems (above ~10⁵
  unknowns) are slow; pass `linear_solver="cg"` for those. Large 3-D problems (above ~10⁵
  nodes) would benefit from a multigrid preconditioner.
* Boundary selectors (`where`) are fixed in time; time-varying values are supported. A
  moving reservoir level against a slope must currently be expressed with time-dependent
  values (e.g. an uncertain boundary) rather than a moving `where`.
* Ponded water on an uncertain boundary is not stored or routed. Excess rain is reported as
  runoff, and `h_max` caps the ponding depth.
* The Picard iteration converges linearly. Newton linearisation would be faster for very
  stiff soils.
* Hysteresis, evaporation/ponding switching at the surface, and transport are not included.

## License

MIT. See [LICENSE](LICENSE).
