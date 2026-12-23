"""Planar deformations driven by a regular grid of control points.

The plane is covered by a grid of square cells. Each grid node carries a
displacement (the optimization variable), and a point inside a cell moves by
the bilinear interpolation of the displacements of the cell's four corners.
The map stays continuous, and it is injective inside a cell as long as the
deformed cell stays a convex quadrilateral with its original orientation,
which the corner determinants measure.

Node `(i, j)` (column `i` along x, row `j` along y) has flat index
`j * (nx + 1) + i`; displacement arrays have shape `(n_nodes, 2)`.
"""

from dataclasses import dataclass

import numpy as np
from jax import numpy as jnp

# Corner order of a cell, counterclockwise: (di, dj) offsets from its
# lower-left node.
_CORNER_OFFSETS = ((0, 0), (1, 0), (1, 1), (0, 1))


@dataclass(frozen=True)
class Grid:
    """A regular grid of square cells.

    Attributes:
        origin: Lower-left corner `(x, y)`.
        cell_size: Side length of a cell.
        nx: Number of cells along x.
        ny: Number of cells along y.
    """

    origin: tuple[float, float]
    cell_size: float
    nx: int
    ny: int

    @classmethod
    def covering(cls, points, n_cells: int, margin: float = 0.1) -> "Grid":
        """The grid covering the bounding box of points, plus a margin.

        Args:
            points: Points to cover, shape `(m, 2)`.
            n_cells: Number of cells along the longer side of the padded box.
            margin: Padding on each side, as a fraction of the longer side of
                the points' bounding box.

        Returns:
            A grid whose cells are as close as possible to `n_cells` along the
            longer side.
        """
        points = np.asarray(points, dtype=np.float64)
        lo, hi = points.min(axis=0), points.max(axis=0)
        extent = float(max((hi - lo).max(), 1e-12))
        lo = lo - margin * extent
        hi = hi + margin * extent
        cell_size = float((hi - lo).max()) / n_cells
        nx, ny = (int(np.ceil(s / cell_size - 1e-9)) for s in hi - lo)
        center = (lo + hi) / 2
        origin = center - np.array([nx, ny]) * cell_size / 2
        return cls((float(origin[0]), float(origin[1])), cell_size, nx, ny)

    @property
    def n_nodes(self) -> int:
        """Number of grid nodes."""
        return (self.nx + 1) * (self.ny + 1)

    def node_xys(self) -> np.ndarray:
        """Undeformed node positions, shape `(n_nodes, 2)`."""
        i, j = np.meshgrid(np.arange(self.nx + 1), np.arange(self.ny + 1))
        xy = np.stack([i.ravel(), j.ravel()], axis=1) * self.cell_size
        return xy + np.asarray(self.origin)

    def cell_corners(self) -> np.ndarray:
        """Node indices of each cell's corners, counterclockwise from its
        lower-left node, shape `(nx * ny, 4)`."""
        i, j = np.meshgrid(np.arange(self.nx), np.arange(self.ny))
        i, j = i.ravel(), j.ravel()
        return np.stack(
            [(j + dj) * (self.nx + 1) + (i + di) for di, dj in _CORNER_OFFSETS],
            axis=1,
        ).astype(np.int32)

    def bilinear_weights(self, points) -> tuple[np.ndarray, np.ndarray]:
        """Interpolation stencil of points in their (undeformed) cells.

        Points outside the grid are extrapolated from the nearest border cell.

        Args:
            points: Points, shape `(m, 2)`.

        Returns:
            Node indices and weights, both of shape `(m, 4)`.
        """
        local = (np.asarray(points, dtype=np.float64) - self.origin) / self.cell_size
        i = np.clip(np.floor(local[:, 0]).astype(int), 0, self.nx - 1)
        j = np.clip(np.floor(local[:, 1]).astype(int), 0, self.ny - 1)
        u, v = local[:, 0] - i, local[:, 1] - j
        indices = np.stack(
            [(j + dj) * (self.nx + 1) + (i + di) for di, dj in _CORNER_OFFSETS],
            axis=1,
        )
        weights = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], axis=1)
        return indices.astype(np.int32), weights.astype(np.float32)


def deform_points(displacements, points, indices, weights):
    """Move points by the interpolated grid displacements.

    Args:
        displacements: Node displacements, shape `(n_nodes, 2)`.
        points: Undeformed points, shape `(m, 2)`.
        indices: Stencil node indices from Grid.bilinear_weights, `(m, 4)`.
        weights: Stencil weights from Grid.bilinear_weights, `(m, 4)`.

    Returns:
        Deformed points, shape `(m, 2)`.
    """
    return points + jnp.sum(weights[..., None] * displacements[indices], axis=1)


def _cell_edges(displacements, corners, cell_size):
    """Deformed edge vectors of each cell, counterclockwise, `(n_cells, 4, 2)`.

    Computed from displacement differences, so that the result does not
    suffer from the cancellation of large absolute coordinates.
    """
    base = cell_size * jnp.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    d = displacements[corners]  # (n_cells, 4, 2)
    return base + jnp.roll(d, -1, axis=1) - d


def corner_determinants(displacements, corners, cell_size):
    """Orientation of each deformed cell at its four corners.

    Args:
        displacements: Node displacements, shape `(n_nodes, 2)`.
        corners: Cell corners from Grid.cell_corners, `(n_cells, 4)`.
        cell_size: Undeformed cell side length.

    Returns:
        Cross products of the two edges leaving each corner, relative to the
        undeformed cell area, shape `(n_cells, 4)`. All are 1 for the
        undeformed grid; all positive means the bilinear map is injective on
        the cell.
    """
    edges = _cell_edges(displacements, corners, cell_size)
    a = edges  # from corner k to corner k + 1
    b = -jnp.roll(edges, 1, axis=1)  # from corner k to corner k - 1
    cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return cross / cell_size**2


def cell_jacobians(displacements, corners, cell_size):
    """Average Jacobian of the deformation on each cell.

    Args:
        displacements: Node displacements, shape `(n_nodes, 2)`.
        corners: Cell corners from Grid.cell_corners, `(n_cells, 4)`.
        cell_size: Undeformed cell side length.

    Returns:
        Jacobian matrices, shape `(n_cells, 2, 2)`; the identity for the
        undeformed grid.
    """
    edges = _cell_edges(displacements, corners, cell_size)
    d_dx = (edges[:, 0] - edges[:, 2]) / (2 * cell_size)  # bottom and top edges
    d_dy = (edges[:, 1] - edges[:, 3]) / (2 * cell_size)  # right and left edges
    return jnp.stack([d_dx, d_dy], axis=-1)


def conformal_distortion(jacobians):
    """How far each Jacobian is from a similarity (rotation plus scaling).

    Args:
        jacobians: Matrices, shape `(..., 2, 2)`.

    Returns:
        Scale-invariant distortion in `[0, 1]`: 0 for a similarity, 1 for a
        reflection-like or degenerate map.
    """
    a, b = jacobians[..., 0, 0], jacobians[..., 0, 1]
    c, d = jacobians[..., 1, 0], jacobians[..., 1, 1]
    anti = (a - d) ** 2 + (b + c) ** 2
    return anti / (anti + (a + d) ** 2 + (b - c) ** 2 + 1e-12)


def displacement_laplacian(displacements, grid: Grid):
    """Discrete Laplacian of the displacement field at interior nodes.

    Args:
        displacements: Node displacements, shape `(n_nodes, 2)`.
        grid: The grid.

    Returns:
        Laplacians in units of the cell size, shape
        `(ny - 1, nx - 1, 2)`.
    """
    d = displacements.reshape(grid.ny + 1, grid.nx + 1, 2) / grid.cell_size
    return d[2:, 1:-1] + d[:-2, 1:-1] + d[1:-1, 2:] + d[1:-1, :-2] - 4 * d[1:-1, 1:-1]
