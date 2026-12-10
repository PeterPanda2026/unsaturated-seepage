"""
Galerkin finite element solver for saturated-unsaturated seepage
(Richards equation) on unstructured linear-triangle (P1) meshes.

    d theta(h)/dt + Ss Sw dh/dt = div( K(h) grad(h + z) ),   z upward

Discretisation
--------------
* Nodal unknowns h_i, linear (P1) triangles. Weak form:
      sum_e K_e int_e grad(phi_i) . grad(H) dA  + storage_i = boundary flux_i
  with H = h + z (gravity enters through the total head).
* Element conductivity K_e = mean of K(h) at the element's three nodes.
* Lumped (diagonal) mass matrix: it removes the
  non-physical oscillations a consistent mass matrix produces at sharp
  wetting fronts in dry soil.
* Mixed-form modified Picard iteration (mass conservative), backward
  Euler, adaptive dt; pressure-head form ("h") kept for comparison.
* Seepage faces and uncertain (flux <-> head switching) boundaries are
  resolved iteratively at the nodes.
* Boundary conditions use the same ``BC`` objects as the finite volume
  solver, but are given as a *list* (the FE mesh has no fixed "sides");
  each BC's ``where(x, z)`` selects boundary nodes (head / seepage) or
  boundary edges by their midpoint (flux). The first matching BC wins;
  boundary edges/nodes matched by none are no-flow.
* Fluxes through Dirichlet and seepage nodes are the consistent nodal
  reactions, so the global water balance closes to the Picard tolerance.

Interfaces between materials: storage at a node is the sum of the lumped
contributions of the surrounding elements, each with its own soil.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .solver import (BC, FLUX, HEAD, SEEPAGE, SWITCHING, UNCERTAIN,  # noqa: F401
                     ConvergenceError, SimulationResult)


# --------------------------------------------------------------------------
# Mesh
# --------------------------------------------------------------------------
class TriMesh:
    """Linear-triangle mesh. nodes: (N, 2) array of (x, z); tri: (M, 3) node indices."""

    def __init__(self, nodes, tri):
        self.nodes = np.asarray(nodes, dtype=float)
        tri = np.asarray(tri, dtype=int).copy()
        x, z = self.nodes[:, 0], self.nodes[:, 1]
        # orient all triangles counter-clockwise
        a2 = ((x[tri[:, 1]] - x[tri[:, 0]]) * (z[tri[:, 2]] - z[tri[:, 0]])
              - (x[tri[:, 2]] - x[tri[:, 0]]) * (z[tri[:, 1]] - z[tri[:, 0]]))
        if np.any(np.abs(a2) < 1e-14 * max(np.ptp(x), np.ptp(z)) ** 2):
            raise ValueError("degenerate triangle in mesh")
        neg = a2 < 0
        tri[neg] = tri[neg][:, [0, 2, 1]]
        self.tri = tri
        self.x, self.z = x, z
        self.n = x.size
        self.m = tri.shape[0]
        x1, x2, x3 = x[tri[:, 0]], x[tri[:, 1]], x[tri[:, 2]]
        z1, z2, z3 = z[tri[:, 0]], z[tri[:, 1]], z[tri[:, 2]]
        self.area = 0.5 * np.abs(a2)
        b = np.stack([z2 - z3, z3 - z1, z1 - z2], axis=1) / (2 * self.area[:, None])  # dphi/dx
        c = np.stack([x3 - x2, x1 - x3, x2 - x1], axis=1) / (2 * self.area[:, None])  # dphi/dz
        self.grad_x, self.grad_z = b, c
        # element geometric stiffness  G_e[i,j] = area * grad(phi_i).grad(phi_j)
        self.G = self.area[:, None, None] * (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :])
        self.lumped = np.bincount(tri.ravel(), np.repeat(self.area / 3.0, 3), self.n)
        # boundary edges = edges belonging to exactly one triangle
        e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        es = np.sort(e, axis=1)
        _, inv, cnt = np.unique(es, axis=0, return_inverse=True, return_counts=True)
        self.bedges = e[cnt[inv.ravel()] == 1]
        self.bnodes = np.unique(self.bedges)

    # ------------------------------------------------------------ builders
    @classmethod
    def structured(cls, X, Z):
        """Triangulate a logically rectangular grid of node coordinates
        X, Z of shape (nz+1, nx+1) (rows = layers from the bottom). Each
        quadrilateral is split into two triangles."""
        X, Z = np.asarray(X, float), np.asarray(Z, float)
        nz1, nx1 = X.shape
        idx = np.arange(nz1 * nx1).reshape(nz1, nx1)
        n00, n10 = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
        n01, n11 = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
        tri = np.concatenate([np.stack([n00, n10, n11], 1), np.stack([n00, n11, n01], 1)])
        mesh = cls(np.column_stack([X.ravel(), Z.ravel()]), tri)
        mesh.shape = (nz1, nx1)
        return mesh

    @classmethod
    def rectangle(cls, Lx, Lz, nx, nz, x0=0.0, z0=0.0):
        X, Z = np.meshgrid(np.linspace(x0, x0 + Lx, nx + 1), np.linspace(z0, z0 + Lz, nz + 1))
        return cls.structured(X, Z)

    @classmethod
    def column(cls, Lz, nz, width=1.0, z0=0.0):
        return cls.rectangle(width, Lz, 1, nz, 0.0, z0)

    @classmethod
    def trapezoid(cls, nx, nz, z_base, z_top, x_left, x_right):
        """Mapped mesh between two vertical-coordinate limits; x_left/x_right
        are functions of z giving the lateral extent at each elevation
        (e.g. sloping faces of an embankment)."""
        s = np.linspace(0.0, 1.0, nx + 1)
        zz = np.linspace(z_base, z_top, nz + 1)
        xl = np.array([x_left(v) for v in zz])
        xr = np.array([x_right(v) for v in zz])
        X = xl[:, None] + (xr - xl)[:, None] * s[None, :]
        Z = np.repeat(zz[:, None], nx + 1, axis=1)
        return cls.structured(X, Z)

    def edge_midpoints(self, edges=None):
        e = self.bedges if edges is None else edges
        return 0.5 * (self.x[e[:, 0]] + self.x[e[:, 1]]), 0.5 * (self.z[e[:, 0]] + self.z[e[:, 1]])

    def edge_lengths(self, edges=None):
        e = self.bedges if edges is None else edges
        return np.hypot(self.x[e[:, 1]] - self.x[e[:, 0]], self.z[e[:, 1]] - self.z[e[:, 0]])


# --------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------
class FERichardsSolver:
    """P1 finite element Richards solver.

    Parameters
    ----------
    mesh : TriMesh
    soils : soil model or list of soil models
    material : int array of length mesh.m (per element), index into ``soils``
    bcs : list of BC (see module docstring); the list index is the BC id used
          in the flux bookkeeping (``SimulationResult.inflow_cum[k]``)
    form : "mixed" (default, mass conservative) or "h"
    relax : Picard under-relaxation factor in (0, 1]
    """

    def __init__(self, mesh, soils, material=None, bcs=None, form="mixed", relax=1.0):
        self.mesh = mesh
        self.soils = list(soils) if isinstance(soils, (list, tuple)) else [soils]
        material = np.zeros(mesh.m, dtype=int) if material is None else np.asarray(material, int).ravel()
        if material.size != mesh.m:
            raise ValueError("material must have one entry per element")
        self.mat = material
        if form not in ("mixed", "h"):
            raise ValueError("form must be 'mixed' or 'h'")
        self.form = form
        if not 0.0 < relax <= 1.0:
            raise ValueError("relax must be in (0, 1]")
        self.relax = float(relax)
        self.bcs = list(bcs or [])
        tri = mesh.tri
        # per-material lumped nodal mass and element lists
        self._elems = [np.flatnonzero(material == k) for k in range(len(self.soils))]
        self._Mm = [np.bincount(tri[e].ravel(), np.repeat(mesh.area[e] / 3.0, 3), mesh.n)
                    for e in self._elems]
        self._Mnodes = [np.flatnonzero(M > 0) for M in self._Mm]
        # sparse pattern (CSC), computed once; element entries are scattered
        # straight into its data array at every iteration
        n = mesh.n
        rows = np.repeat(tri, 3, axis=1).ravel()
        cols = np.tile(tri, (1, 3)).ravel()
        keys = cols.astype(np.int64) * n + rows
        pkeys = np.unique(np.concatenate([keys, np.arange(n, dtype=np.int64) * (n + 1)]))
        self._pos = np.searchsorted(pkeys, keys)
        self._diag_pos = np.searchsorted(pkeys, np.arange(n, dtype=np.int64) * (n + 1))
        self._prow = (pkeys % n).astype(np.int32)
        self._pcol = (pkeys // n).astype(np.int32)
        self._indptr = np.searchsorted(self._pcol, np.arange(n + 1)).astype(np.int32)
        self._nnz = pkeys.size
        self._Gflat = mesh.G.ravel()
        self._classify_boundary()
        self.seep_active = None

    # ------------------------------------------------------------ boundary
    def _classify_boundary(self):
        """Static assignment of boundary nodes/edges to BCs (first match wins)."""
        mesh = self.mesh
        bn = mesh.bnodes
        self.node_bc = np.full(bn.size, -1)
        self.edge_bc = np.full(len(mesh.bedges), -1)
        xm, zm = mesh.edge_midpoints()
        for k, bc in enumerate(self.bcs):
            if bc.kind in (HEAD, SEEPAGE, UNCERTAIN):
                free = self.node_bc < 0
                sel = free & (np.ones(bn.size, bool) if bc.where is None
                              else np.asarray(bc.where(mesh.x[bn], mesh.z[bn]), bool))
                self.node_bc[sel] = k
            free_e = self.edge_bc < 0
            sel_e = free_e & (np.ones(xm.size, bool) if bc.where is None
                              else np.asarray(bc.where(xm, zm), bool))
            self.edge_bc[sel_e] = k
        self._dir_nodes = bn[self.node_bc >= 0]
        self._dir_bc = self.node_bc[self.node_bc >= 0]
        self._seep_mask = np.array([self.bcs[k].kind in SWITCHING for k in self._dir_bc], dtype=bool)
        self._dir_hmax = np.array([self.bcs[k].h_max for k in self._dir_bc], dtype=float)
        # uncertain boundaries always carry their supply q on their edges; at
        # head-controlled nodes it is absorbed into the nodal reaction
        fl = np.array([k >= 0 and self.bcs[k].kind in (FLUX, UNCERTAIN) for k in self.edge_bc], dtype=bool)
        self._flux_edges = mesh.bedges[fl]
        self._flux_bc = self.edge_bc[fl]
        self._flux_len = mesh.edge_lengths(self._flux_edges)
        self._flux_mid = mesh.edge_midpoints(self._flux_edges)

    def _bc_state(self, t):
        """Dirichlet nodes/values (with active seepage nodes) and Neumann load."""
        mesh = self.mesh
        nodes, bcid = self._dir_nodes, self._dir_bc
        vals = np.zeros(nodes.size)
        for k in np.unique(bcid):
            sel = bcid == k
            if self.bcs[k].kind == HEAD:
                vals[sel] = self.bcs[k].values(mesh.x[nodes[sel]], mesh.z[nodes[sel]], t)
            else:  # seepage / uncertain node when head-controlled
                vals[sel] = self.bcs[k].h_max
        active = ~self._seep_mask | self.seep_active
        F = np.zeros(mesh.n)
        Fbc = np.zeros(len(self.bcs))
        if self._flux_edges.size:
            q = np.zeros(self._flux_bc.size)
            for k in np.unique(self._flux_bc):
                sel = self._flux_bc == k
                q[sel] = self.bcs[k].values(self._flux_mid[0][sel], self._flux_mid[1][sel], t)
            load = 0.5 * q * self._flux_len
            F += np.bincount(self._flux_edges[:, 0], load, mesh.n)
            F += np.bincount(self._flux_edges[:, 1], load, mesh.n)
            Fbc += np.bincount(self._flux_bc, 2 * load, len(self.bcs))
        return dict(nodes=nodes[active], vals=vals[active], bc=bcid[active], F=F, Fbc=Fbc)

    def _init_seepage(self, h):
        self.seep_active = h[self._dir_nodes] >= self._dir_hmax
        self.seep_active[~self._seep_mask] = True

    # ---------------------------------------------------------- properties
    def props(self, h):
        """Nodal water volume W, capacity Cw, storage-coefficient Sw (all
        already multiplied by the lumped nodal area) and element K."""
        mesh = self.mesh
        W = np.zeros(mesh.n)
        Cw = np.zeros(mesh.n)
        Sw = np.zeros(mesh.n)
        Ke = np.empty(mesh.m)
        for soil, el, M, nd in zip(self.soils, self._elems, self._Mm, self._Mnodes):
            if el.size == 0:
                continue
            hn = h[nd]
            th = soil.theta(hn)
            W[nd] += M[nd] * th
            Cw[nd] += M[nd] * soil.C(hn)
            Sw[nd] += M[nd] * soil.Ss * th / soil.theta_s
            Ke[el] = soil.K(h[mesh.tri[el]]).mean(axis=1)
        return W, Cw, Sw, Ke

    def _stiffness(self, Ke):
        """Conductance (stiffness) matrix data in the fixed CSC pattern."""
        return np.bincount(self._pos, np.repeat(Ke, 9) * self._Gflat, self._nnz)

    def _matvec(self, data, v):
        return np.bincount(self._prow, data * v[self._pcol], self.mesh.n)

    def _residual(self, h, h_old, W_old, dt, Ke_W):
        W, Cw, Sw, Ke = Ke_W
        A = self._stiffness(Ke)
        R = self._matvec(A, h + self.mesh.z)
        if dt is not None:
            dh = h - h_old
            if self.form == "mixed":
                R = R + (W - W_old + Sw * dh) / dt
            else:
                R = R + (Cw + Sw) * dh / dt
        return R, A, Cw, Sw

    # ------------------------------------------------------------ one step
    def _step(self, h_old, W_old, t_new, dt, tol, max_iter, max_seep_rounds=20):
        n = self.mesh.n
        h = h_old.copy()
        iters = 0
        for _ in range(max_seep_rounds):
            st = self._bc_state(t_new)
            dn = st["nodes"]
            h[dn] = st["vals"]
            free = np.ones(n, float)
            free[dn] = 0.0
            mask = free[self._prow] * free[self._pcol]
            converged = False
            for _ in range(max_iter):
                R, A, Cw, Sw = self._residual(h, h_old, W_old, dt, self.props(h))
                R = (R - st["F"]) * free
                J = A.copy()
                if dt is not None:
                    J[self._diag_pos] += (Cw + Sw) / dt
                # Dirichlet rows/columns replaced by identity (delta = 0 there)
                J *= mask
                J[self._diag_pos] += 1.0 - free
                Jm = sp.csc_matrix((J, self._prow, self._indptr), shape=(n, n))
                try:
                    d = spla.spsolve(Jm, -R)
                except Exception:
                    return None
                iters += 1
                if not np.all(np.isfinite(d)):
                    return None
                h += self.relax * d
                if np.max(np.abs(d)) < tol:
                    converged = True
                    break
            if not converged:
                return None
            if not self._seep_mask.any():
                break
            Q = self._reactions(h, h_old, W_old, dt, st)
            if not self._update_seepage(h, Q):
                break
        return h, iters

    def _reactions(self, h, h_old, W_old, dt, st):
        """Nodal inflow at every node (non-zero only at Dirichlet nodes, up to tol)."""
        R, _, _, _ = self._residual(h, h_old, W_old, dt, self.props(h))
        R = R - st["F"]
        Q = np.zeros(self.mesh.n)
        Q[st["nodes"]] = R[st["nodes"]]
        return Q

    def _update_seepage(self, h, Q):
        """Switch seepage / uncertain nodes: a head-controlled node needing
        extra inflow beyond its supply (Q > 0) -> flux control; a
        flux-controlled node whose pressure exceeds h_max -> head control."""
        nodes = self._dir_nodes
        act = self.seep_active.copy()
        scale = max(np.abs(Q).max(), 1e-300)
        sm = self._seep_mask
        act[sm & self.seep_active & (Q[nodes] > 1e-10 * scale)] = False
        act[sm & ~self.seep_active & (h[nodes] > self._dir_hmax)] = True
        changed = np.any(act != self.seep_active)
        self.seep_active = act
        return changed

    def _bc_totals(self, Q, st):
        tot = st["Fbc"].copy()
        if st["nodes"].size:
            tot += np.bincount(st["bc"], Q[st["nodes"]], len(self.bcs))
        return tot

    # ------------------------------------------------------------- public
    def boundary_flux(self, h, t=0.0, h_old=None, dt=None):
        """Inflow per BC (array indexed like ``bcs``) and nodal reactions.
        Without h_old/dt the steady-state (no storage) reactions are returned."""
        st = self._bc_state(t)
        W_old = self.props(h_old)[0] if h_old is not None else None
        Q = self._reactions(h, h_old, W_old, dt, st)
        return self._bc_totals(Q, st), Q

    def run(self, h0, t_end, dt0, t0=0.0, t_out=None, dt_min=None, dt_max=None, tol=1e-5,
            max_iter=30, fixed_dt=False, grow=1.25, iter_fast=5, iter_slow=12, verbose=False):
        """Transient simulation; same arguments and result type as
        RichardsSolver.run. inflow_cum / step_flux are keyed by BC index."""
        dt_min = dt0 * 1e-6 if dt_min is None else dt_min
        dt_max = (t_end - t0) if dt_max is None else dt_max
        h = np.asarray(h0, dtype=float).copy()
        if h.size != self.mesh.n:
            raise ValueError("initial condition size does not match the mesh")
        self._init_seepage(h)
        W = self.props(h)[0]
        outs = sorted(set([float(t) for t in (t_out if t_out is not None else [])] + [float(t_end)]))
        outs = [t for t in outs if t0 - 1e-12 <= t <= t_end + 1e-12]
        out_times, out_h = [], []
        if outs and abs(outs[0] - t0) < 1e-12 * max(1.0, abs(t_end)):
            out_times.append(t0)
            out_h.append(h.copy())
            outs.pop(0)
        nb = len(self.bcs)
        inflow = np.zeros(nb)
        storage = 0.0
        step_t, step_q = [], []
        t, dt = t0, float(dt0)
        n_steps = n_iter = n_fail = 0
        eps_t = 1e-10 * max(1.0, abs(t_end - t0))
        while t < t_end - eps_t:
            target = outs[0] if outs else t_end
            dt_try = min(dt, target - t)
            res = self._step(h, W, t + dt_try, dt_try, tol, max_iter)
            if res is None:
                n_fail += 1
                if fixed_dt:
                    raise ConvergenceError(f"Picard failed at t={t:g} with fixed dt={dt_try:g}")
                dt = dt_try * 0.5
                if dt < dt_min:
                    raise ConvergenceError(f"time step fell below dt_min at t={t:g}")
                continue
            h_new, nit = res
            st = self._bc_state(t + dt_try)
            Q = self._reactions(h_new, h, W, dt_try, st)
            q_bc = self._bc_totals(Q, st)
            W_new, _, Sw_new, _ = self.props(h_new)
            storage += np.sum(W_new - W) + np.sum(Sw_new * (h_new - h))
            inflow += dt_try * q_bc
            step_q.append(q_bc)
            t += dt_try
            step_t.append(t)
            h, W = h_new, W_new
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
        sq = np.array(step_q).reshape(-1, nb)
        return SimulationResult(
            times=np.array(out_times), h=np.array(out_h), step_times=np.array(step_t),
            step_flux={k: sq[:, k] for k in range(nb)},
            inflow_cum={k: inflow[k] for k in range(nb)}, storage_change=storage,
            n_steps=n_steps, n_iterations=n_iter, n_failures=n_fail)

    def solve_steady(self, h0, dt0, t=0.0, tol=1e-6, rtol=1e-6, max_steps=2000, max_iter=40,
                     grow=2.0, dt_max=1e30, verbose=False):
        """Steady state by pseudo-transient continuation. Converged when the
        storage rate (relative to boundary throughput) drops below rtol.
        Returns (h, info) with info['bc_flux'] = steady inflow per BC."""
        h = np.asarray(h0, dtype=float).copy()
        self._init_seepage(h)
        W = self.props(h)[0]
        dt = float(dt0)
        rel = np.inf
        for k in range(max_steps):
            res = self._step(h, W, t, dt, tol, max_iter)
            if res is None:
                dt *= 0.5
                if dt < dt0 * 1e-8:
                    raise ConvergenceError("pseudo-transient steady solve failed")
                continue
            h, nit = res
            W = self.props(h)[0]
            # steady-state residual (no storage term) at the free nodes
            st = self._bc_state(t)
            R = self._residual(h, None, None, None, self.props(h))[0] - st["F"]
            free = np.ones(self.mesh.n, bool)
            free[st["nodes"]] = False
            through = np.abs(R[~free]).sum() + np.abs(st["F"]).sum()
            rel = np.abs(R[free]).sum() / max(through, 1e-300)
            if verbose:
                print(f"  pseudo step {k}: dt={dt:.3g} iters={nit} imbalance={rel:.2e}")
            if rel < rtol and k > 0:
                break
            if nit <= max_iter // 2:
                dt = min(dt * grow, dt_max)
        else:
            raise ConvergenceError(f"steady state not reached ({rel:.2e})")
        q_bc, Q = self.boundary_flux(h, t)
        return h, dict(bc_flux=q_bc, reactions=Q, imbalance=rel, pseudo_steps=k + 1)
