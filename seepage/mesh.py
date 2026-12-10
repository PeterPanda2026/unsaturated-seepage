"""Structured (tensor-product) cell-centred grid in the x-z plane.

z is the vertical coordinate, positive upward (elevation). A 1-D soil column
is simply a grid with one cell in x. Cells are numbered row by row from the
bottom: p = k*nx + i, with i the column (x) and k the layer (z) index.
"""
import numpy as np


class Grid:
    def __init__(self, x_edges, z_edges):
        self.xe = np.asarray(x_edges, dtype=float)
        self.ze = np.asarray(z_edges, dtype=float)
        if np.any(np.diff(self.xe) <= 0) or np.any(np.diff(self.ze) <= 0):
            raise ValueError("grid edges must be strictly increasing")
        self.nx = self.xe.size - 1
        self.nz = self.ze.size - 1
        self.n = self.nx * self.nz
        self.xc = 0.5 * (self.xe[1:] + self.xe[:-1])
        self.zc = 0.5 * (self.ze[1:] + self.ze[:-1])
        self.dx = np.diff(self.xe)
        self.dz = np.diff(self.ze)
        Z, X = np.meshgrid(self.zc, self.xc, indexing="ij")  # shape (nz, nx)
        self.x = X.ravel()
        self.z = Z.ravel()
        self.vol = np.outer(self.dz, self.dx).ravel()  # per unit thickness (y)

    @classmethod
    def uniform(cls, Lx, Lz, nx, nz, x0=0.0, z0=0.0):
        return cls(np.linspace(x0, x0 + Lx, nx + 1), np.linspace(z0, z0 + Lz, nz + 1))

    @classmethod
    def column(cls, Lz, nz, z0=0.0, width=1.0):
        """1-D vertical column (one cell wide)."""
        return cls(np.array([0.0, width]), np.linspace(z0, z0 + Lz, nz + 1))

    def as2d(self, a):
        """Reshape a cell array to (nz, nx) for plotting."""
        return np.asarray(a).reshape(self.nz, self.nx)
