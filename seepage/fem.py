"""
Galerkin finite element solver for saturated-unsaturated seepage
(Richards equation) in 2-D (linear triangles, TriMesh) and 3-D (linear
tetrahedra, TetMesh).

    d theta(h)/dt + Ss Sw dh/dt = div( K(h) grad(h + z) ),   z upward

Discretisation
--------------
* Nodal unknowns h_i, linear (P1) simplices. Weak form:
      sum_e K_e int_e grad(phi_i) . grad(H) dV  + storage_i = boundary flux_i
  with H = h + z (gravity enters through the total head; z is the LAST
  coordinate: (x, z) in 2-D, (x, y, z) in 3-D).
* Element conductivity K_e = mean of K(h) at the element's nodes.
* Lumped (diagonal) mass matrix: it removes the
  non-physical oscillations a consistent mass matrix produces at sharp
  wetting fronts in dry soil.
* Mixed-form modified Picard iteration (mass conservative), backward
  Euler, adaptive dt; pressure-head form ("h") kept for comparison.
* Seepage faces and uncertain (flux <-> head switching) boundaries are
  resolved iteratively at the nodes.
* Boundary conditions use the same ``BC`` objects as the finite volume
  solver, but are given as a *list* (the FE mesh has no fixed "sides");
  each BC's ``where(x, z)`` (3-D: ``where(x, y, z)``) selects boundary
  nodes (head / seepage / uncertain) and boundary facets - edges in 2-D,
  triangles in 3-D - by their centroid (flux). The first matching BC
  wins; boundary facets/nodes matched by none are no-flow. Value
  callables receive (x, z, t) in 2-D and (x, y, z, t) in 3-D.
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
        # generic (dimension-independent) interface used by the solver
        self.dim = 2
        self.elems = self.tri
        self.measure = self.area
        self.bfacets = self.bedges
        self.coords = (self.x, self.z)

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

    facet_centroids = edge_midpoints
    facet_measures = edge_lengths


class TetMesh:
    """Linear-tetrahedron mesh for 3-D problems.

    nodes: (N, 3) array of (x, y, z) with z the elevation (upward);
    tets: (M, 4) node indices. Any conforming tetrahedral mesh can be used
    (e.g. from an external mesher); structured builders are provided.
    """

    # Kuhn split of a hexahedron into 6 tetrahedra along its main diagonal;
    # corner c = i + 2 j + 4 k (i, j, k = x, y, z offsets). Conforming
    # between neighbouring hexahedra.
    _KUHN = np.array([[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7],
                      [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]])

    def __init__(self, nodes, tets):
        self.nodes = np.asarray(nodes, dtype=float)
        tets = np.asarray(tets, dtype=int).copy()
        self.x, self.y, self.z = self.nodes[:, 0], self.nodes[:, 1], self.nodes[:, 2]
        D = self.nodes[tets[:, 1:]] - self.nodes[tets[:, [0]]]          # (M, 3, 3) edge vectors
        det = np.linalg.det(D)
        scale = max(np.ptp(self.x), np.ptp(self.y), np.ptp(self.z))
        if np.any(np.abs(det) < 1e-14 * scale ** 3):
            raise ValueError("degenerate tetrahedron in mesh")
        neg = det < 0
        tets[neg] = tets[neg][:, [0, 2, 1, 3]]
        D[neg] = D[neg][:, [1, 0, 2]]
        self.tets = tets
        self.n = self.x.size
        self.m = tets.shape[0]
        self.vol = np.abs(det) / 6.0
        # gradients of the barycentric shape functions: x - x0 = D^T xi
        g = np.transpose(np.linalg.inv(D), (0, 2, 1))                   # rows: grad phi_1..3
        grads = np.concatenate([-g.sum(axis=1, keepdims=True), g], axis=1)  # (M, 4, 3)
        self.grads = grads
        self.G = self.vol[:, None, None] * np.einsum("mid,mjd->mij", grads, grads)
        self.lumped = np.bincount(tets.ravel(), np.repeat(self.vol / 4.0, 4), self.n)
        # boundary facets = triangles belonging to exactly one tetrahedron
        f = np.concatenate([tets[:, [1, 2, 3]], tets[:, [0, 2, 3]], tets[:, [0, 1, 3]], tets[:, [0, 1, 2]]])
        fs = np.sort(f, axis=1)
        _, inv, cnt = np.unique(fs, axis=0, return_inverse=True, return_counts=True)
        self.bfacets = f[cnt[inv.ravel()] == 1]
        self.bnodes = np.unique(self.bfacets)
        self.dim = 3
        self.elems = self.tets
        self.measure = self.vol
        self.coords = (self.x, self.y, self.z)

    # ------------------------------------------------------------ builders
    @classmethod
    def structured(cls, X, Y, Z):
        """Tetrahedralise a logically structured (possibly curvilinear) grid
        of node coordinates X, Y, Z with shape (nz+1, ny+1, nx+1); every
        hexahedral cell is split into 6 tetrahedra."""
        X, Y, Z = (np.asarray(a, float) for a in (X, Y, Z))
        nz1, ny1, nx1 = X.shape
        idx = np.arange(X.size).reshape(nz1, ny1, nx1)
        corners = [idx[k:nz1 - 1 + k, j:ny1 - 1 + j, i:nx1 - 1 + i].ravel()
                   for k in (0, 1) for j in (0, 1) for i in (0, 1)]       # c = i + 2j + 4k
        C = np.stack(corners, axis=1)                                      # (cells, 8)
        tets = C[:, cls._KUHN].reshape(-1, 4)
        mesh = cls(np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]), tets)
        mesh.shape = (nz1, ny1, nx1)
        return mesh

    @classmethod
    def box(cls, Lx, Ly, Lz, nx, ny, nz, x0=0.0, y0=0.0, z0=0.0):
        Z, Y, X = np.meshgrid(np.linspace(z0, z0 + Lz, nz + 1), np.linspace(y0, y0 + Ly, ny + 1),
                              np.linspace(x0, x0 + Lx, nx + 1), indexing="ij")
        return cls.structured(X, Y, Z)

    @classmethod
    def column(cls, Lz, nz, width=1.0, z0=0.0):
        """1-D soil column as a single stack of hexahedra."""
        return cls.box(width, width, Lz, 1, 1, nz, z0=z0)

    @classmethod
    def extrude(cls, nx, ny, nz, z_base, z_top, x_left, x_right, y_coords):
        """3-D version of TriMesh.trapezoid: cross-section between
        x_left(z, y) and x_right(z, y), extruded over y_coords (lets the
        section vary along y, e.g. an embankment with a changing slope)."""
        s = np.linspace(0.0, 1.0, nx + 1)
        zz = np.linspace(z_base, z_top, nz + 1)
        yy = np.asarray(y_coords, float)
        Z, Y, S = np.meshgrid(zz, yy, s, indexing="ij")
        XL = np.vectorize(x_left)(Z, Y)
        XR = np.vectorize(x_right)(Z, Y)
        return cls.structured(XL + (XR - XL) * S, Y, Z)

    def facet_centroids(self, facets=None):
        f = self.bfacets if facets is None else facets
        return tuple(c[f].mean(axis=1) for c in self.coords)

    def facet_measures(self, facets=None):
        f = self.bfacets if facets is None else facets
        p = self.nodes[f]
        return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)


# --------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------
class FERichardsSolver:
    """P1 finite element Richards solver.

    Parameters
    ----------
    mesh : TriMesh (2-D) or TetMesh (3-D)
    soils : soil model or list of soil models
    material : int array of length mesh.m (per element), index into ``soils``
    bcs : list of BC (see module docstring); the list index is the BC id used
          in the flux bookkeeping (``SimulationResult.inflow_cum[k]``)
    form : "mixed" (default, mass conservative) or "h"
    relax : Picard under-relaxation factor in (0, 1]
    linear_solver : "auto" (default), "direct" or "cg". The Picard matrix is
          symmetric positive definite; "cg" uses conjugate gradients with a
          Jacobi preconditioner (ILU as fallback), which scales far better
          than a direct factorisation on 3-D meshes. "auto" picks "cg" for 3-D meshes
          with more than 3000 nodes, "direct" otherwise.
    """

    def __init__(self, mesh, soils, material=None, bcs=None, form="mixed", relax=1.0,
                 linear_solver="auto"):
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
        if linear_solver not in ("auto", "direct", "cg"):
            raise ValueError("linear_solver must be 'auto', 'direct' or 'cg'")
        if linear_solver == "auto":
            linear_solver = "cg" if (getattr(mesh, "dim", 2) == 3 and mesh.n > 3000) else "direct"
        self.linear_solver = linear_solver
        self.bcs = list(bcs or [])
        el = mesh.elems
        self._k = el.shape[1]  # nodes per element: 3 (triangle) or 4 (tetrahedron)
        k = self._k
        # per-material lumped nodal mass and element lists
        self._elems = [np.flatnonzero(material == i) for i in range(len(self.soils))]
        self._Mm = [np.bincount(el[e].ravel(), np.repeat(mesh.measure[e] / k, k), mesh.n)
                    for e in self._elems]
        self._Mnodes = [np.flatnonzero(M > 0) for M in self._Mm]
        # sparse pattern (CSC), computed once; element entries are scattered
        # straight into its data array at every iteration
        n = mesh.n
        rows = np.repeat(el, k, axis=1).ravel()
        cols = np.tile(el, (1, k)).ravel()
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
        """Static assignment of boundary nodes/facets to BCs (first match wins)."""
        mesh = self.mesh
        bn = mesh.bnodes
        self.node_bc = np.full(bn.size, -1)
        self.edge_bc = np.full(len(mesh.bfacets), -1)
        cn = self._node_coords(bn)
        cf = mesh.facet_centroids()
        for k, bc in enumerate(self.bcs):
            if bc.kind in (HEAD, SEEPAGE, UNCERTAIN):
                free = self.node_bc < 0
                sel = free & (np.ones(bn.size, bool) if bc.where is None
                              else np.asarray(bc.where(*cn), bool))
                self.node_bc[sel] = k
            free_e = self.edge_bc < 0
            sel_e = free_e & (np.ones(cf[0].size, bool) if bc.where is None
                              else np.asarray(bc.where(*cf), bool))
            self.edge_bc[sel_e] = k
        self._dir_nodes = bn[self.node_bc >= 0]
        self._dir_bc = self.node_bc[self.node_bc >= 0]
        self._seep_mask = np.array([self.bcs[k].kind in SWITCHING for k in self._dir_bc], dtype=bool)
        self._dir_hmax = np.array([self.bcs[k].h_max for k in self._dir_bc], dtype=float)
        # uncertain boundaries always carry their supply q on their edges; at
        # head-controlled nodes it is absorbed into the nodal reaction
        fl = np.array([k >= 0 and self.bcs[k].kind in (FLUX, UNCERTAIN) for k in self.edge_bc], dtype=bool)
        self._flux_facets = mesh.bfacets[fl]
        self._flux_bc = self.edge_bc[fl]
        self._flux_meas = mesh.facet_measures(self._flux_facets)
        self._flux_cent = mesh.facet_centroids(self._flux_facets)

    def _node_coords(self, idx):
        return tuple(c[idx] for c in self.mesh.coords)

    def flux_boundary_measure(self, bc_index):
        """Total length (2-D) or area (3-D) of the boundary facets carrying
        the flux / uncertain BC with the given index."""
        return float(self._flux_meas[self._flux_bc == bc_index].sum())

    def _bc_state(self, t):
        """Dirichlet nodes/values (with active seepage nodes) and Neumann load."""
        mesh = self.mesh
        nodes, bcid = self._dir_nodes, self._dir_bc
        vals = np.zeros(nodes.size)
        for k in np.unique(bcid):
            sel = bcid == k
            if self.bcs[k].kind == HEAD:
                vals[sel] = self.bcs[k].values(*self._node_coords(nodes[sel]), t)
            else:  # seepage / uncertain node when head-controlled
                vals[sel] = self.bcs[k].h_max
        active = ~self._seep_mask | self.seep_active
        F = np.zeros(mesh.n)
        Fbc = np.zeros(len(self.bcs))
        if self._flux_facets.size:
            q = np.zeros(self._flux_bc.size)
            for k in np.unique(self._flux_bc):
                sel = self._flux_bc == k
                q[sel] = self.bcs[k].values(*(c[sel] for c in self._flux_cent), t)
            total = q * self._flux_meas
            nf = self._flux_facets.shape[1]  # nodes per facet: 2 (edge) or 3 (triangle)
            for j in range(nf):  # constant flux shared equally by the facet nodes
                F += np.bincount(self._flux_facets[:, j], total / nf, mesh.n)
            Fbc += np.bincount(self._flux_bc, total, len(self.bcs))
        return dict(nodes=nodes[active], vals=vals[active], bc=bcid[active], F=F, Fbc=Fbc)

    def _init_seepage(self, h):
        self.seep_active = h[self._dir_nodes] >= self._dir_hmax
        self.seep_active[~self._seep_mask] = True

    # ---------------------------------------------------------- properties
    def props(self, h):
        """Nodal water volume W, capacity Cw, storage-coefficient Sw (all
        already multiplied by the lumped nodal area/volume) and element K."""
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
            Ke[el] = soil.K(h[mesh.elems[el]]).mean(axis=1)
        return W, Cw, Sw, Ke

    def _stiffness(self, Ke):
        """Conductance (stiffness) matrix data in the fixed CSC pattern."""
        return np.bincount(self._pos, np.repeat(Ke, self._k * self._k) * self._Gflat, self._nnz)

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
                    d = self._linsolve(Jm, -R)
                except Exception:
                    return None
                if d is None:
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

    def _linsolve(self, Jm, b):
        if self.linear_solver == "direct":
            return spla.spsolve(Jm, b)
        if not np.any(b):
            return np.zeros_like(b)
        A = Jm.tocsr()
        # Jacobi-preconditioned CG: with lumped mass and P1 elements the
        # Picard matrix is well conditioned enough that this beats an ILU
        # factorisation by a wide margin, even for the steady (huge dt) matrix.
        dinv = 1.0 / A.diagonal()
        M = spla.LinearOperator(A.shape, lambda v: dinv * v)
        d, info = spla.cg(A, b, rtol=1e-11, atol=0.0, maxiter=5000, M=M)
        if info == 0:
            return d
        # fallback: ILU preconditioner
        ilu = spla.spilu(Jm, drop_tol=1e-4, fill_factor=10)
        d, info = spla.cg(A, b, rtol=1e-11, atol=0.0, maxiter=500,
                          M=spla.LinearOperator(A.shape, ilu.solve))
        return d if info == 0 else None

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
            R, A = self._residual(h, None, None, None, self.props(h))[:2]
            R = R - st["F"]
            free = np.ones(self.mesh.n, bool)
            free[st["nodes"]] = False
            through = np.abs(R[~free]).sum() + np.abs(st["F"]).sum()
            # floor for no-flow equilibria (zero throughput): conductance x domain height
            floor = 1e-8 * A[self._diag_pos].sum() * max(np.ptp(self.mesh.z), 1e-300)
            rel = np.abs(R[free]).sum() / max(through, floor, 1e-300)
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
