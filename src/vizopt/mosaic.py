"""Mosaic cartograms: regions drawn as connected groups of equal square tiles.

The mosaic is derived from a guiding map whose region areas are already roughly
right (e.g. the output of `ContinuousCartogramOptimizer`), by combinatorial
steps rather than gradient descent, in the spirit of Cano et al., "Mosaic
Drawings and Cartograms" (2015):

1. rasterize the guiding map, one tile per grid cell,
2. repair it, so that every region is one connected, non-empty group of tiles,
3. fix the tile counts, by passing tiles between adjacent regions along
   cheapest paths from regions with too many tiles to regions with too few.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np

from .templates.cartogram import (
    _prepare_rings,
    _ring_segments,
    _signed_distances,
    _validate_regions,
)

EMPTY = -1
"""Label of the cells that belong to no region."""


@dataclass(frozen=True)
class MosaicCartogram:
    """A grid of square tiles, each belonging to a region or empty.

    Attributes:
        labels: Region index of each cell, `EMPTY` outside all regions, shape
            `(rows, columns)`. Rows go up along y.
        origin: Lower left corner of cell `(0, 0)`, in input coordinates.
        tile_size: Side length of a tile, in input coordinates.
        tile_value: Value represented by one tile.
        names: Label per region.
        colors: CSS fill color per region.
    """

    labels: np.ndarray
    origin: np.ndarray
    tile_size: float
    tile_value: float
    names: list[str]
    colors: list[str]

    @property
    def tile_counts(self) -> np.ndarray:
        """Number of tiles of each region, shape `(n,)`."""
        return _count_tiles(self.labels, len(self.names))

    @property
    def neighbor_pairs(self) -> np.ndarray:
        """Pairs `(i, j)`, `i < j`, of regions sharing a tile edge, shape `(k, 2)`.

        Compare with `region_neighbors` of the original map to see which
        adjacencies were lost or added.
        """
        pairs = np.concatenate(
            [
                np.stack([self.labels[1:].ravel(), self.labels[:-1].ravel()], axis=1),
                np.stack(
                    [self.labels[:, 1:].ravel(), self.labels[:, :-1].ravel()], axis=1
                ),
            ]
        )
        pairs = np.sort(pairs, axis=1)
        return np.unique(
            pairs[(pairs[:, 0] != EMPTY) & (pairs[:, 0] != pairs[:, 1])], axis=0
        )

    def plot(self, ax=None):
        """Draw the tiles, with an outline around each region.

        Args:
            ax: Matplotlib axes to draw on; a new figure by default.

        Returns:
            The matplotlib axes.
        """
        from matplotlib import pyplot as plt
        from matplotlib.collections import LineCollection, PatchCollection
        from matplotlib.patches import Rectangle

        if ax is None:
            _, ax = plt.subplots(figsize=(9, 9))
        size = self.tile_size
        rows, columns = np.nonzero(self.labels != EMPTY)
        corners = self.origin + size * np.stack([columns, rows], axis=1)
        ax.add_collection(
            PatchCollection(
                [Rectangle((x, y), size, size) for x, y in corners],
                facecolor=[self.colors[k] for k in self.labels[rows, columns]],
                edgecolor="white",
                linewidth=0.3,
                alpha=0.85,
            )
        )

        padded = np.pad(self.labels, 1, constant_values=EMPTY)
        r, c = np.nonzero(padded[1:-1, 1:] != padded[1:-1, :-1])
        vertical = np.stack([np.stack([c, r], 1), np.stack([c, r + 1], 1)], axis=1)
        r, c = np.nonzero(padded[1:, 1:-1] != padded[:-1, 1:-1])
        horizontal = np.stack([np.stack([c, r], 1), np.stack([c + 1, r], 1)], axis=1)
        ax.add_collection(
            LineCollection(
                list(self.origin + size * np.concatenate([vertical, horizontal])),
                colors="black",
                linewidths=0.8,
                capstyle="round",
            )
        )

        for k, name in enumerate(self.names):
            cells = np.argwhere(self.labels == k)
            if len(cells) == 0:
                continue
            # The tile closest to the centroid, so labels stay on their region.
            nearest = np.argmin(np.sum((cells - cells.mean(axis=0)) ** 2, axis=1))
            y, x = self.origin[::-1] + size * (cells[nearest] + 0.5)
            ax.text(x, y, name, ha="center", va="center", fontsize=7)
        ax.set_xlim(corners[:, 0].min() - size, corners[:, 0].max() + 2 * size)
        ax.set_ylim(corners[:, 1].min() - size, corners[:, 1].max() + 2 * size)
        ax.set_aspect("equal")
        ax.axis("off")
        return ax


def mosaic_cartogram(
    regions,
    values: Sequence[float] | np.ndarray,
    tile_value: float,
    *,
    names: Sequence[str] | None = None,
    colors: Sequence[str] | None = None,
    compactness: float = 0.5,
) -> MosaicCartogram:
    """Turn a map into a mosaic cartogram with exact tile counts.

    Each region with a positive value gets `max(1, round(value / tile_value))`
    tiles, forming one edge-connected group. Regions with value 0 get no tile:
    their place is left empty or taken by their neighbors. For a count (e.g.
    medals per country), `tile_value=1` makes every tile one item. Detached parts of a region (e.g. islands) are
    therefore dropped: their tiles are added to the largest part instead.
    Adjacencies between regions are not enforced, see
    `MosaicCartogram.neighbor_pairs`.

    Args:
        regions: The guiding map: one entry per region, a list of polygons,
            each a list of rings (outer ring first, then holes), each ring an
            `(m, 2)` array of vertices. Region areas should be roughly
            proportional to the values, as in
            `ContinuousCartogramOptimizer.polygons_`; the further off they
            are, the more the shapes get distorted.
        values: Non-negative value per region, e.g. population.
        tile_value: Value represented by one tile.
        names: Optional label per region, defaults to `"0"`, `"1"`, ...
        colors: Optional CSS fill color per region.
        compactness: How strongly to prefer short region outlines over
            closeness to the guiding map, when choosing which tile to move:
            the distance, in tiles, that is worth one tile edge of outline.

    Returns:
        The mosaic cartogram.
    """
    n = len(regions)
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Values must be finite.")
    present = np.flatnonzero(values != 0)
    # Zeros are fine here; everything else must be positive.
    _, names, colors = _validate_regions(
        n, np.where(values == 0, 1.0, values), names, colors
    )
    if len(present) == 0:
        raise ValueError("At least one region needs a positive value.")
    if tile_value <= 0:
        raise ValueError("tile_value must be positive.")
    # From here on, regions without tiles are left out.
    counts = np.maximum(1, np.rint(values[present] / tile_value)).astype(int)
    n = len(present)

    rings = _prepare_rings([regions[k] for k in present])
    if set(rings["ring_region"]) != set(range(n)):
        raise ValueError("Every region needs at least one polygon.")
    vertices = rings["vertices"]
    signed_areas = np.where(rings["ring_outer"], 1, -1) * rings["ring_areas"]
    # The guiding map covers as much area as the tiles will.
    tile_size = float(np.sqrt(signed_areas.sum() / counts.sum()))
    # Room to grow outwards.
    margin = 2 + int(np.ceil(np.sqrt(counts.sum()) / 4))
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    n_columns, n_rows = np.ceil((upper - lower) / tile_size).astype(int) + 2 * margin
    origin = (lower + upper - tile_size * np.array([n_columns, n_rows])) / 2

    rows, columns = np.divmod(np.arange(n_rows * n_columns), n_columns)
    centers = origin + tile_size * (np.stack([columns, rows], axis=1) + 0.5)
    distances = np.empty((n, n_rows, n_columns))
    for k in range(n):
        segments = _ring_segments(
            rings, np.flatnonzero(rings["ring_region"] == k), vertices
        )
        distances[k] = (
            np.concatenate(
                [
                    # In chunks, as this builds a (points, segments) matrix.
                    _signed_distances(chunk, *segments)
                    for chunk in np.array_split(centers, len(centers) // 256 + 1)
                ]
            ).reshape(n_rows, n_columns)
            / tile_size
        )

    labels = np.where(distances.min(axis=0) < 0, distances.argmin(axis=0), EMPTY)
    labels = _repair(labels, distances)
    labels = _fix_tile_counts(labels, counts, distances, compactness)
    labels = np.where(labels == EMPTY, EMPTY, present[labels])
    return MosaicCartogram(labels, origin, tile_size, float(tile_value), names, colors)


def _count_tiles(labels, n) -> np.ndarray:
    return np.bincount(labels[labels != EMPTY], minlength=n)


def _region_graph(labels, region) -> nx.Graph:
    """Edge-adjacency graph of a region's cells, as `(row, column)` nodes."""
    cells = set(map(tuple, np.argwhere(labels == region).tolist()))
    graph = nx.Graph()
    graph.add_nodes_from(cells)
    for r, c in cells:
        graph.add_edges_from(
            ((r, c), other) for other in ((r + 1, c), (r, c + 1)) if other in cells
        )
    return graph


def _is_cut_cell(labels, region) -> np.ndarray:
    """Mask of the cells whose removal would disconnect the region."""
    mask = np.zeros(labels.shape, dtype=bool)
    for cell in nx.articulation_points(_region_graph(labels, region)):
        mask[cell] = True
    return mask


def _repair(labels, distances) -> np.ndarray:
    """Make every region one connected, non-empty group of cells.

    Only the largest connected part of a region is kept, the rest becomes
    empty. Regions without any cell get the one closest to them that can be
    taken without breaking another region.

    Args:
        labels: Region index or `EMPTY` per cell, shape `(rows, columns)`.
        distances: Signed distance of each cell to each region of the guiding
            map, negative inside, shape `(n, rows, columns)`.

    Returns:
        The repaired labels.
    """
    labels = labels.copy()
    n = len(distances)
    for k in range(n):
        parts = sorted(nx.connected_components(_region_graph(labels, k)), key=len)
        for part in parts[:-1]:
            labels[tuple(np.array(list(part)).T)] = EMPTY

    for k in np.flatnonzero(_count_tiles(labels, n) == 0):
        counts = _count_tiles(labels, n)
        takeable = labels == EMPTY
        for other in np.flatnonzero(counts > 1):
            takeable |= (labels == other) & ~_is_cut_cell(labels, other)
        if not takeable.any():
            raise ValueError("Not enough cells for all regions.")
        cost = np.where(takeable, distances[k], np.inf)
        labels[np.unravel_index(np.argmin(cost), labels.shape)] = k
    return labels


class _TileMoves:
    """Labels under modification, with the cost of handing over each tile.

    Empty space is treated like a region with index `n`, except that it may be
    disconnected and has no tile count.
    """

    def __init__(self, labels, distances, compactness):
        self.n = len(distances)
        self.labels = np.where(labels == EMPTY, self.n, labels)
        # Empty space wants the cells outside every region.
        self.distances = np.concatenate([distances, -distances.min(axis=0)[None]])
        self.compactness = compactness
        self.cut = np.zeros(labels.shape, dtype=bool)
        for k in range(self.n):
            self.cut |= _is_cut_cell(self.labels, k)

    def cheapest(self) -> dict[tuple[int, int], tuple[float, tuple[int, int]]]:
        """Cheapest tile to hand over, for each pair of adjacent regions.

        Returns:
            Dict from `(giver, receiver)` to the cost and the cell. Tiles whose
            loss would disconnect the giver are excluded.
        """
        # Labels of the 4 neighbors of each cell, -1 beyond the grid.
        padded = np.pad(self.labels, 1, constant_values=-1)
        around = np.stack(
            [
                padded[:-2, 1:-1],
                padded[2:, 1:-1],
                padded[1:-1, :-2],
                padded[1:-1, 2:],
            ]
        )
        side, r, c = np.nonzero((around != self.labels) & (around >= 0) & ~self.cut)
        giver, receiver = self.labels[r, c], around[side, r, c]
        displacement = self.distances[receiver, r, c] - self.distances[giver, r, c]
        extra_outline = np.sum(around[:, r, c] == giver, axis=0) - np.sum(
            around[:, r, c] == receiver, axis=0
        )
        costs = displacement + self.compactness * extra_outline
        moves = {}
        for i in np.argsort(costs, kind="stable"):
            pair = (int(giver[i]), int(receiver[i]))
            if pair not in moves:
                moves[pair] = (float(costs[i]), (int(r[i]), int(c[i])))
        return moves

    def apply(self, cell, receiver):
        giver = self.labels[cell]
        self.labels[cell] = receiver
        self.cut[cell] = False
        for k in (giver, receiver):
            if k != self.n:
                region = self.labels == k
                self.cut[region] = _is_cut_cell(self.labels, k)[region]

    def pass_along(self, path) -> tuple[int, int] | None:
        """Pass one tile from each region of the path to the next one.

        Every region on the path but the first and last receives a tile before
        it gives one, so its count is unchanged and it never becomes empty.

        Returns:
            None on success. Otherwise the pair of regions between which no
            tile could be handed over; the labels are then left unchanged.
        """
        saved = self.labels.copy(), self.cut.copy()
        for giver, receiver in zip(path, path[1:]):
            move = self.cheapest().get((giver, receiver))
            if move is None:
                self.labels, self.cut = saved
                return giver, receiver
            self.apply(move[1], receiver)
        return None


def _fix_tile_counts(labels, counts, distances, compactness=0.5) -> np.ndarray:
    """Move tiles between adjacent regions until all counts are exact.

    Every step passes one tile along the cheapest path of adjacent regions
    that ends in a region with too few tiles, starting from one with too many
    or from empty space. Once no region lacks tiles, the remaining extra ones
    are passed on to empty space. Each step brings the total error down by at
    least one, and keeps regions connected.

    Args:
        labels: Region index or `EMPTY` per cell, shape `(rows, columns)`, with
            every region connected and non-empty (see `_repair`).
        counts: Positive target number of tiles per region, shape `(n,)`.
        distances: Signed distance, in tiles, of each cell to each region of
            the guiding map, negative inside, shape `(n, rows, columns)`.
        compactness: Distance worth one tile edge of region outline.

    Returns:
        The corrected labels.
    """
    n = len(counts)
    state = _TileMoves(labels, distances, compactness)
    blocked: set[tuple[int, int]] = set()
    lengths: Any  # networkx's annotations also cover single-target calls
    paths: Any
    while True:
        excess = np.bincount(state.labels.ravel(), minlength=n + 1)[:n] - counts
        if not excess.any():
            return np.where(state.labels == n, EMPTY, state.labels)

        graph = nx.DiGraph()
        graph.add_nodes_from(range(n + 1))
        for (giver, receiver), (cost, _) in state.cheapest().items():
            if (giver, receiver) not in blocked:
                # Positive weights, with a fee per move that favors short paths.
                graph.add_edge(giver, receiver, weight=1.0 + max(cost, 0.0))
        surplus = np.flatnonzero(excess > 0).tolist()
        lengths, paths = nx.multi_source_dijkstra(graph, {n, *surplus})
        ends = [k for k in np.flatnonzero(excess < 0).tolist() if k in paths]
        if not ends and surplus:
            lengths, paths = nx.multi_source_dijkstra(graph, set(surplus))
            ends = [n] if n in paths else []
        if not ends:
            raise ValueError(
                "Could not reach the requested tile counts without disconnecting "
                "a region; try a smaller tile_value."
            )
        failed = state.pass_along(paths[min(ends, key=lambda k: lengths[k])])
        if failed is None:
            blocked.clear()
        else:
            blocked.add(failed)
