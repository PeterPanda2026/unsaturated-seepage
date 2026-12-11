"""
Variably saturated (saturated-unsaturated) seepage solver based on the
Richards equation, 1-D column or 2-D vertical section.

Governing equation (mixed form, z positive upward, H = h + z):

    d theta(h)/dt + Ss Sw dh/dt = div( K(h) grad(h + z) )

Discretisation
--------------
* Cell-centred finite volumes on a structured grid (two-point flux).
  Face conductivity = arithmetic (default), harmonic or geometric mean of
  the two neighbouring cells.
* Backward-Euler in time.
* Modified Picard iteration in mixed form: the storage
  term is written in the mixed (theta-based) form, which makes the scheme
  mass-conservative. A pure pressure-head form (C dh/dt) is also provided
  (``form="h"``) for comparison.
* Adaptive time stepping driven by the Picard iteration count.
* Boundary conditions per side and per face: prescribed flux, prescribed
  pressure/total head, and seepage faces (h = 0 where water exits, no-flow
  elsewhere, determined iteratively).
* Steady state is obtained by pseudo-transient continuation.

Sign convention for boundary fluxes: positive = INTO the domain.
All fluxes are per unit thickness in y (L^2/T for 2-D, L/T * width for 1-D).
"""
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

FLUX, HEAD, SEEPAGE, UNCERTAIN = 0, 1, 2, 3
SWITCHING = (SEEPAGE, UNCERTAIN)
SIDES = ("left", "right", "bottom", "top")


# --------------------------------------------------------------------------
# Boundary conditions
# --------------------------------------------------------------------------
class BC:
    """A boundary condition on (part of) one side of the domain.

    value: number or callable f(x, z, t) -> array (3-D FEM: f(x, y, z, t)),
           evaluated at face centres / boundary nodes.
    where: optional callable f(x, z) -> bool mask (3-D FEM: f(x, y, z)).
    A side may be given a list of BCs; the first one whose ``where`` matches
    a face wins. Faces not covered by any BC are no-flow.
    """

    def __init__(self, kind, value=0.0, where=None, total_head=False, h_max=0.0):
        self.kind = kind
        self.value = value
        self.where = where
        self.total_head = total_head
        self.h_max = float(h_max)

    @classmethod
    def flux(cls, q, where=None):
        """Prescribed flux q into the domain (per unit face area)."""
        return cls(FLUX, q, where)

    @classmethod
    def no_flow(cls, where=None):
        return cls(FLUX, 0.0, where)

    @classmethod
    def head(cls, h, where=None):
        """Prescribed pressure head h."""
        return cls(HEAD, h, where)

    @classmethod
    def total_head(cls, H, where=None):
        """Prescribed total (hydraulic) head H = h + z."""
        return cls(HEAD, H, where, total_head=True)

    @classmethod
    def seepage(cls, where=None):
        """Seepage face: h = 0 where water exits, no-flow where h < 0."""
        return cls(SEEPAGE, 0.0, where)

    @classmethod
    def uncertain(cls, q=0.0, h_max=0.0, where=None):
        """Uncertain (switching) boundary, e.g. ground surface or slope face
        under rainfall while the water table rises.

        * flux-controlled: inflow = q(x, z, t) (rainfall > 0, evaporation < 0)
          as long as the pressure head at the boundary stays below h_max;
        * head-controlled: h = h_max (0 = no ponding, > 0 = allowed ponding
          depth) once the boundary saturates; the actual flux is then
          computed - infiltration limited by the soil (the excess q is
          runoff) or exfiltration of groundwater (seepage);
        * switches back to flux control when the head-controlled inflow
          would exceed the supply q.
        A seepage face is the special case q = 0, h_max = 0.
        """
        return cls(UNCERTAIN, q, where, h_max=h_max)

    def values(self, *args):
        """Evaluate at points: values(x, z, t) in 2-D, values(x, y, z, t) in 3-D.
        The last coordinate is always the elevation z."""
        *coords, t = args
        shape = np.shape(coords[0])
        v = self.value(*coords, t) if callable(self.value) else np.full(shape, float(self.value))
        v = np.broadcast_to(np.asarray(v, dtype=float), shape).copy()
        if self.total_head:
            v = v - coords[-1]
        return v


def _evaluate_side(spec, x, z, t):
    """kinds, values (flux or pressure head) and h_max for each face."""
    kinds = np.full(x.shape, FLUX, dtype=int)
    vals = np.zeros(x.shape)
    hmax = np.zeros(x.shape)
    if spec is None:
        return kinds, vals, hmax
    specs = spec if isinstance(spec, (list, tuple)) else [spec]
    assigned = np.zeros(x.shape, dtype=bool)
    for bc in specs:
        m = ~assigned
        if bc.where is not None:
            m &= np.asarray(bc.where(x, z), dtype=bool)
        if m.any():
            kinds[m] = bc.kind
            vals[m] = bc.values(x, z, t)[m]
            hmax[m] = bc.h_max
            assigned |= m
    return kinds, vals, hmax


# --------------------------------------------------------------------------
# Results container
# --------------------------------------------------------------------------
@dataclass
class SimulationResult:
    times: np.ndarray                 # output times
    h: np.ndarray                     # pressure head, shape (n_out, n_cells)
    step_times: np.ndarray            # end time of each accepted step
    step_flux: dict                   # side -> net inflow rate at each step
    inflow_cum: dict                  # side -> cumulative inflow volume
    storage_change: float             # change of stored water volume
    n_steps: int = 0
    n_iterations: int = 0
    n_failures: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def net_inflow(self):
        return sum(self.inflow_cum.values())

    @property
    def mass_balance_ratio(self):
        """Mass-balance ratio: storage change / net boundary inflow."""
        return self.storage_change / self.net_inflow if self.net_inflow != 0 else np.nan

    @property
    def mass_balance_error(self):
        """Absolute volume error (storage change - net inflow)."""
        return self.storage_change - self.net_inflow


class ConvergenceError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------
class RichardsSolver:
    """Finite-volume Richards-equation solver.

    Parameters
    ----------
    grid : seepage.mesh.Grid
    soils : soil model or list of soil models
    material : int array (n_cells or (nz, nx)), index into ``soils``
    bcs : dict side -> BC or list of BC, sides: left, right, bottom, top
    form : "mixed" (mass conservative, default) or "h" (pressure-head form)
    k_mean : "arithmetic" | "harmonic" | "geometric" face averaging of K
    relax : Picard under-relaxation factor in (0, 1] (h <- h + relax*delta);
            only affects convergence of the iteration, not the converged result.
    """

    def __init__(self, grid, soils, material=None, bcs=None, form="mixed", k_mean="arithmetic",
                 relax=1.0):
        self.g = grid
        self.soils = list(soils) if isinstance(soils, (list, tuple)) else [soils]
        if material is None:
            material = np.zeros(grid.n, dtype=int)
        self.mat = np.asarray(material, dtype=int).ravel()
        if self.mat.size != grid.n:
            raise ValueError("material array size does not match the grid")
        self._groups = [np.flatnonzero(self.mat == m) for m in range(len(self.soils))]
        self.Ss = np.array([self.soils[m].Ss for m in self.mat])
        self.theta_s = np.array([self.soils[m].theta_s for m in self.mat])
        self.bcs = dict(bcs or {})
        unknown = set(self.bcs) - set(SIDES)
        if unknown:
            raise ValueError(f"unknown boundary side(s): {unknown}")
        if form not in ("mixed", "h"):
            raise ValueError("form must be 'mixed' or 'h'")
        self.form = form
        if k_mean not in ("arithmetic", "harmonic", "geometric"):
            raise ValueError("bad k_mean")
        self.k_mean = k_mean
        if not 0.0 < relax <= 1.0:
            raise ValueError("relax must be in (0, 1]")
        self.relax = float(relax)
        self._build_connectivity()
        self.seep_active = {s: None for s in SIDES}

    # ---------------------------------------------------------------- setup
    def _build_connectivity(self):
        g = self.g
        nx, nz = g.nx, g.nz
        idx = np.arange(g.n).reshape(nz, nx)
        ca, cb, cT = [], [], []
        if nx > 1:  # horizontal connections
            ca.append(idx[:, :-1].ravel())
            cb.append(idx[:, 1:].ravel())
            cT.append((g.dz[:, None] / np.diff(g.xc)[None, :]).ravel())
        if nz > 1:  # vertical connections
            ca.append(idx[:-1, :].ravel())
            cb.append(idx[1:, :].ravel())
            cT.append((g.dx[None, :] / np.diff(g.zc)[:, None]).ravel())
        self.ca = np.concatenate(ca) if ca else np.zeros(0, int)
        self.cb = np.concatenate(cb) if cb else np.zeros(0, int)
        self.cT = np.concatenate(cT) if cT else np.zeros(0)

        self.bfaces = {
            "left": dict(cell=idx[:, 0], x=np.full(nz, g.xe[0]), z=g.zc.copy(),
                         area=g.dz.copy(), T=g.dz / (g.xc[0] - g.xe[0])),
            "right": dict(cell=idx[:, -1], x=np.full(nz, g.xe[-1]), z=g.zc.copy(),
                          area=g.dz.copy(), T=g.dz / (g.xe[-1] - g.xc[-1])),
            "bottom": dict(cell=idx[0, :], x=g.xc.copy(), z=np.full(nx, g.ze[0]),
                           area=g.dx.copy(), T=g.dx / (g.zc[0] - g.ze[0])),
            "top": dict(cell=idx[-1, :], x=g.xc.copy(), z=np.full(nx, g.ze[-1]),
                        area=g.dx.copy(), T=g.dx / (g.ze[-1] - g.zc[-1])),
        }

    # ----------------------------------------------------------- properties
    def props(self, h):
        """theta, K, C for every cell."""
        th = np.empty_like(h)
        K = np.empty_like(h)
        C = np.empty_like(h)
        for soil, ix in zip(self.soils, self._groups):
            if ix.size:
                hi = h[ix]
                th[ix] = soil.theta(hi)
                K[ix] = soil.K(hi)
                C[ix] = soil.C(hi)
        return th, K, C

    def _K_of_cells_soil(self, cells, h):
        out = np.empty_like(h)
        mats = self.mat[cells]
        for m, soil in enumerate(self.soils):
            sel = mats == m
            if sel.any():
                out[sel] = soil.K(h[sel])
        return out

    def _mean(self, a, b):
        if self.k_mean == "arithmetic":
            return 0.5 * (a + b)
        if self.k_mean == "harmonic":
            s = a + b
            return np.where(s > 0, 2.0 * a * b / np.where(s > 0, s, 1.0), 0.0)
        return np.sqrt(a * b)

    # --------------------------------------------------- boundary handling
    def _boundary_state(self, t):
        state = {}
        for s in SIDES:
            f = self.bfaces[s]
            kinds, vals, hmax = _evaluate_side(self.bcs.get(s), f["x"], f["z"], t)
            seep = np.isin(kinds, SWITCHING)
            supply = np.where(kinds == UNCERTAIN, vals, 0.0)  # q while flux-controlled
            if seep.any():
                act = self.seep_active[s]
                if act is None or act.shape != seep.shape:
                    act = np.ones(seep.shape, dtype=bool)
                    self.seep_active[s] = act
                on, off = seep & act, seep & ~act
                kinds[on], vals[on] = HEAD, hmax[on]
                kinds[off], vals[off] = FLUX, supply[off]
            state[s] = (kinds, vals, seep, supply, hmax)
        return state

    def _init_seepage(self, h, t):
        """Initial state of switching faces: head-controlled where the face
        pressure (hydrostatic extrapolation from the cell) reaches h_max."""
        for s in SIDES:
            f = self.bfaces[s]
            kinds, _, hmax = _evaluate_side(self.bcs.get(s), f["x"], f["z"], t)
            if np.any(np.isin(kinds, SWITCHING)):
                c = f["cell"]
                self.seep_active[s] = h[c] + self.g.z[c] - f["z"] >= hmax
            else:
                self.seep_active[s] = None

    def _update_seepage(self, h, K, bflux, state):
        """Switch seepage / uncertain faces (Signorini-type conditions):
        head-controlled faces whose inflow exceeds the supply q -> flux control;
        flux-controlled faces whose pressure exceeds h_max -> head control.
        Returns True if anything changed."""
        changed = False
        scale = max(max((np.abs(v).max() if v.size else 0.0) for v in bflux.values()), 1e-300)
        for s in SIDES:
            act = self.seep_active[s]
            if act is None:
                continue
            _, _, seep, supply, hmax = state[s]
            f = self.bfaces[s]
            c = f["cell"]
            # Inflow the face would admit if head-controlled (h_f = h_max), with
            # exactly the discretisation used for head faces. Since this flux
            # increases monotonically with h_f, "q > Q_hmax" is equivalent to
            # "the flux-controlled face pressure exceeds h_max", so both
            # switching tests use the same quantity (no flip-flopping).
            Q_hmax = (self._mean(self._K_of_cells_soil(c, hmax), K[c]) * f["T"]
                      * (hmax + f["z"] - h[c] - self.g.z[c]))
            supply_vol = supply * f["area"]
            eps = 1e-10 * scale
            new = act.copy()
            new[seep & act & (Q_hmax > supply_vol + eps)] = False
            new[seep & ~act & (supply_vol > Q_hmax + eps)] = True
            if np.any(new != act):
                self.seep_active[s] = new
                changed = True
        return changed

    # ------------------------------------------------------------ assembly
    def _assemble(self, h, K, state):
        """Return conductance matrix A, net inflow per cell `fin`, and the
        boundary inflow per face. With K frozen, fin(h) = -A h + const."""
        n = self.g.n
        H = h + self.g.z
        ca, cb = self.ca, self.cb
        w = self._mean(K[ca], K[cb]) * self.cT
        q = w * (H[cb] - H[ca])  # flow from cell b into cell a
        fin = np.bincount(ca, q, n) - np.bincount(cb, q, n)
        diag = np.bincount(ca, w, n) + np.bincount(cb, w, n)
        bflux = {}
        for s in SIDES:
            f = self.bfaces[s]
            kinds, vals = state[s][0], state[s][1]
            cells = f["cell"]
            fb = np.zeros(cells.size)
            hd = kinds == HEAD
            if hd.any():
                c = cells[hd]
                hb = vals[hd]
                wb = self._mean(self._K_of_cells_soil(c, hb), K[c]) * f["T"][hd]
                fb[hd] = wb * (hb + f["z"][hd] - H[c])
                diag += np.bincount(c, wb, n)
            fl = kinds == FLUX
            fb[fl] = vals[fl] * f["area"][fl]
            fin += np.bincount(cells, fb, n)
            bflux[s] = fb
        rows = np.concatenate([np.arange(n), ca, cb])
        cols = np.concatenate([np.arange(n), cb, ca])
        data = np.concatenate([diag, -w, -w])
        A = sp.csr_matrix((data, (rows, cols)), shape=(n, n))
        return A, fin, bflux

    # ----------------------------------------------------------- one step
    def _step(self, h_old, th_old, t_new, dt, tol, max_iter, max_seep_rounds=20):
        """Advance one backward-Euler step (dt=None -> pure steady state).
        Returns (h_new, iterations) or None if Picard did not converge."""
        V = self.g.vol
        h = h_old.copy()
        iters = 0
        for _ in range(max_seep_rounds):
            state = self._boundary_state(t_new)
            converged = False
            for _ in range(max_iter):
                th, K, C = self.props(h)
                A, fin, _ = self._assemble(h, K, state)
                if dt is None:
                    R = -fin
                    J = A
                else:
                    S = self.Ss * th / self.theta_s
                    dh = h - h_old
                    if self.form == "mixed":
                        R = V * ((th - th_old) + S * dh) / dt - fin
                    else:
                        R = V * (C + S) * dh / dt - fin
                    J = A + sp.diags(V * (C + S) / dt)
                try:
                    delta = spla.spsolve(J.tocsc(), -R)
                except Exception:
                    return None
                iters += 1
                if not np.all(np.isfinite(delta)):
                    return None
                h = h + self.relax * delta
                if np.max(np.abs(delta)) < tol:
                    converged = True
                    break
            if not converged:
                return None
            if all(a is None for a in self.seep_active.values()):
                break
            th, K, _ = self.props(h)
            _, _, bflux = self._assemble(h, K, state)
            if not self._update_seepage(h, K, bflux, state):
                break
        return h, iters

    # ------------------------------------------------------------ public
    def boundary_flux(self, h, t=0.0):
        """Inflow per boundary face for a given head field: dict side -> array."""
        _, K, _ = self.props(h)
        _, _, bflux = self._assemble(h, K, self._boundary_state(t))
        return bflux

    def run(self, h0, t_end, dt0, t0=0.0, t_out=None, dt_min=None, dt_max=None,
            tol=1e-5, max_iter=30, fixed_dt=False, grow=1.25, iter_fast=5, iter_slow=12,
            verbose=False):
        """Transient simulation from t0 to t_end.

        t_out : times at which the head field is stored (t_end always included).
        fixed_dt : use dt0 for every step (no adaptivity).
        tol : Picard convergence tolerance on max |delta h|.
        """
        dt_min = dt0 * 1e-6 if dt_min is None else dt_min
        dt_max = (t_end - t0) if dt_max is None else dt_max
        h = np.asarray(h0, dtype=float).copy()
        if h.size != self.g.n:
            raise ValueError("initial condition size does not match the grid")
        self._init_seepage(h, t0)
        th = self.props(h)[0]
        outs = sorted(set([float(t) for t in (t_out if t_out is not None else [])]
                          + [float(t_end)]))
        outs = [t for t in outs if t0 - 1e-12 <= t <= t_end + 1e-12]
        out_times, out_h = [], []
        if outs and abs(outs[0] - t0) < 1e-12 * max(1.0, abs(t_end)):
            out_times.append(t0)
            out_h.append(h.copy())
            outs.pop(0)

        V = self.g.vol
        inflow = {s: 0.0 for s in SIDES}
        storage = 0.0
        step_t, step_q = [], {s: [] for s in SIDES}
        t, dt = t0, float(dt0)
        n_steps = n_iter = n_fail = 0
        eps_t = 1e-10 * max(1.0, abs(t_end - t0))
        while t < t_end - eps_t:
            target = outs[0] if outs else t_end
            dt_try = min(dt, target - t)
            res = self._step(h, th, t + dt_try, dt_try, tol, max_iter)
            if res is None:
                n_fail += 1
                if fixed_dt:
                    raise ConvergenceError(f"Picard failed at t={t:g} with fixed dt={dt_try:g}")
                dt = dt_try * 0.5
                if dt < dt_min:
                    raise ConvergenceError(f"time step fell below dt_min at t={t:g}")
                continue
            h_new, nit = res
            th_new, K, _ = self.props(h_new)
            _, _, bflux = self._assemble(h_new, K, self._boundary_state(t + dt_try))
            S_new = self.Ss * th_new / self.theta_s
            storage += np.sum(V * (th_new - th)) + np.sum(V * S_new * (h_new - h))
            for s in SIDES:
                qs = float(np.sum(bflux[s]))
                inflow[s] += dt_try * qs
                step_q[s].append(qs)
            t += dt_try
            step_t.append(t)
            h, th = h_new, th_new
            n_steps += 1
            n_iter += nit
            if outs and abs(t - outs[0]) <= eps_t:
                out_times.append(outs.pop(0))
                out_h.append(h.copy())
            if not fixed_dt:
                if nit <= iter_fast:
                    dt = min(dt * grow, dt_max)
                elif nit >= iter_slow:
                    dt = max(dt * 0.7, dt_min)
            if verbose and n_steps % 100 == 0:
                print(f"  t={t:.5g} dt={dt:.3g} iters={nit}")
        return SimulationResult(
            times=np.array(out_times), h=np.array(out_h),
            step_times=np.array(step_t), step_flux={s: np.array(v) for s, v in step_q.items()},
            inflow_cum=inflow, storage_change=storage,
            n_steps=n_steps, n_iterations=n_iter, n_failures=n_fail)

    def solve_steady(self, h0, dt0, t=0.0, tol=1e-6, rtol=1e-7, max_steps=2000,
                     max_iter=40, grow=2.0, dt_max=1e30, verbose=False):
        """Steady state by pseudo-transient continuation (implicit steps with
        growing dt). Converged when the net cell imbalance, relative to the
        boundary throughput, drops below ``rtol``.
        Returns (h, info dict with boundary fluxes)."""
        h = np.asarray(h0, dtype=float).copy()
        self._init_seepage(h, t)
        th = self.props(h)[0]
        dt = float(dt0)
        rel = np.inf
        for k in range(max_steps):
            res = self._step(h, th, t, dt, tol, max_iter)
            if res is None:
                dt *= 0.5
                if dt < dt0 * 1e-8:
                    raise ConvergenceError("pseudo-transient steady solve failed")
                continue
            h, nit = res
            th, K, _ = self.props(h)
            _, fin, bflux = self._assemble(h, K, self._boundary_state(t))
            through = sum(np.abs(v).sum() for v in bflux.values())
            # floor for no-flow equilibria (zero throughput): conductance x domain height
            floor = 1e-8 * np.sum(self._mean(K[self.ca], K[self.cb]) * self.cT) * max(np.ptp(self.g.z), 1e-300)
            rel = np.abs(fin).sum() / max(through, floor, 1e-300)
            if verbose:
                print(f"  pseudo step {k}: dt={dt:.3g} iters={nit} imbalance={rel:.2e}")
            if rel < rtol:
                break
            if nit <= max_iter // 2:
                dt = min(dt * grow, dt_max)
        else:
            raise ConvergenceError(f"steady state not reached (imbalance {rel:.2e})")
        return h, dict(boundary_flux=bflux, imbalance=rel, pseudo_steps=k + 1)


def hydrostatic(grid, water_table):
    """Pressure head for hydrostatic equilibrium with a water table at elevation z_wt."""
    return water_table - grid.z
