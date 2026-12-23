"""Mosaic cartograms: regions drawn as connected groups of equal tiles.

Tiles are squares or hexagons. The mosaic is derived from a guiding map whose region areas are already roughly
right (e.g. the output of `ContinuousCartogramOptimizer`), by combinatorial
steps rather than gradient descent, in the spirit of Cano et al., "Mosaic
Drawings and Cartograms" (2015):

1. rasterize the guiding map, one tile per grid cell,
2. repair it, so that every region is one connected, non-empty group of tiles,
3. fix the tile counts, by passing tiles between adjacent regions along
   cheapest paths from regions with too many tiles to regions with too few,
4. optionally, repair the borders between regions: connect those that should
   touch and separate those that should not, where this is worth the distortion.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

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

TileShape = Literal["square", "hexagon"]


class _Tiling:
    """Geometry of a grid of equal tiles, stored as a `(rows, columns)` array.

    Tiles have area 1. Every other row may be shifted to the right, so the
    neighbors of a cell depend on whether its row is even or odd.

    Attributes:
        corners: Corners of a tile around its center, shape `(k, 2)`.
        edge_length: Length of each of the `k` tile edges.
        pitch: Distance between adjacent columns and between adjacent rows.
        shift: Distance by which odd rows are shifted to the right.
        offsets: Row and column offsets of the neighbor across each edge, for
            cells in even and odd rows, shape `(2, k, 2)`.
        edges: End points of each edge around the center, shape `(k, 2, 2)`,
            in the order of `offsets`.
    """

    def __init__(self, corners, pitch, shift, offsets):
        self.corners = np.array(corners)
        self.pitch = np.array(pitch)
        self.shift = shift
        self.offsets = np.array(offsets)
        self.edge_length = float(np.linalg.norm(self.corners[1] - self.corners[0]))
        # The edge towards a neighbor is the one whose middle is closest to it.
        ends = np.stack([self.corners, np.roll(self.corners, -1, axis=0)], axis=1)
        towards = self.offsets[0][:, ::-1] * self.pitch
        towards[:, 0] += shift * (self.offsets[0][:, 0] % 2)
        self.edges = ends[np.argmax(towards @ ends.mean(axis=1).T, axis=1)]

    def centers(self, shape) -> np.ndarray:
        """Tile centers, relative to the lower left corner of the grid's
        bounding box, shape `(rows, columns, 2)`."""
        rows, columns = np.indices(shape)
        x = columns * self.pitch[0] + self.shift * (rows % 2)
        return np.stack([x, rows * self.pitch[1]], axis=-1) - self.corners.min(axis=0)

    def shape_covering(self, extent) -> tuple[int, int]:
        """Number of rows and columns whose tiles cover a `(width, height)`."""
        columns, rows = np.ceil(np.asarray(extent) / self.pitch).astype(int)
        return int(rows), int(columns)

    def extent(self, shape) -> np.ndarray:
        """Width and height of the bounding box of a grid."""
        rows, columns = shape
        size = np.ptp(self.corners, axis=0)
        return size + [
            (columns - 1) * self.pitch[0] + (self.shift if rows > 1 else 0.0),
            (rows - 1) * self.pitch[1],
        ]

    def around(self, labels, fill) -> np.ndarray:
        """Labels of the neighbors of each cell, shape `(k, rows, columns)`.

        Args:
            labels: Array of shape `(rows, columns)`.
            fill: Label to assume beyond the grid.
        """
        n_rows, n_columns = labels.shape
        padded = np.pad(labels, 1, constant_values=fill)
        around = np.empty((len(self.edges), n_rows, n_columns), dtype=labels.dtype)
        for parity, offsets in enumerate(self.offsets):
            for side, (dr, dc) in enumerate(offsets):
                around[side, parity::2] = padded[
                    1 + dr + parity : 1 + dr + n_rows : 2, 1 + dc : 1 + dc + n_columns
                ]
        return around


_S = 0.5
_SQUARE_OFFSETS = [[-1, 0], [1, 0], [0, -1], [0, 1]]
_SQUARE = _Tiling(
    corners=[[-_S, -_S], [_S, -_S], [_S, _S], [-_S, _S]],
    pitch=[1.0, 1.0],
    shift=0.0,
    offsets=[_SQUARE_OFFSETS, _SQUARE_OFFSETS],
)
_A = np.sqrt(2 / (3 * np.sqrt(3)))  # edge length of a hexagon of area 1
_H = _A * np.sqrt(3) / 2  # distance from its center to its edges
_HEXAGON = _Tiling(
    corners=[
        [_H, -_A / 2],
        [_H, _A / 2],
        [0, _A],
        [-_H, _A / 2],
        [-_H, -_A / 2],
        [0, -_A],
    ],
    pitch=[2 * _H, 1.5 * _A],
    shift=_H,
    offsets=[
        [[-1, -1], [-1, 0], [1, -1], [1, 0], [0, -1], [0, 1]],
        [[-1, 0], [-1, 1], [1, 0], [1, 1], [0, -1], [0, 1]],
    ],
)
_TILINGS = {"square": _SQUARE, "hexagon": _HEXAGON}


@dataclass(frozen=True)
class MosaicCartogram:
    """A grid of equal tiles, each belonging to a region or empty.

    Attributes:
        labels: Region index of each cell, `EMPTY` outside all regions, shape
            `(rows, columns)`. Rows go up along y. With hexagons, odd rows are
            shifted to the right by half a tile.
        origin: Lower left corner of the grid's bounding box, in input
            coordinates.
        tile_size: Square root of the area of a tile, in input coordinates,
            i.e. the side length of a square tile.
        tile_value: Value represented by one tile.
        names: Label per region.
        colors: CSS fill color per region.
        tile_shape: Shape of the tiles.
    """

    labels: np.ndarray
    origin: np.ndarray
    tile_size: float
    tile_value: float
    names: list[str]
    colors: list[str]
    tile_shape: TileShape = "square"

    @property
    def tile_centers(self) -> np.ndarray:
        """Center of each cell, in input coordinates, shape `(rows, columns, 2)`."""
        centers = _TILINGS[self.tile_shape].centers(self.labels.shape)
        return self.origin + self.tile_size * centers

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
        around = _TILINGS[self.tile_shape].around(self.labels, EMPTY)
        pairs = np.stack([np.broadcast_to(self.labels, around.shape), around], axis=-1)
        pairs = pairs[(pairs[..., 0] != EMPTY) & (pairs[..., 0] < pairs[..., 1])]
        return np.unique(pairs, axis=0)

    def plot(self, ax=None):
        """Draw the tiles, with an outline around each region.

        Args:
            ax: Matplotlib axes to draw on; a new figure by default.

        Returns:
            The matplotlib axes.
        """
        from matplotlib import pyplot as plt
        from matplotlib.collections import LineCollection, PolyCollection

        if ax is None:
            _, ax = plt.subplots(figsize=(9, 9))
        size = self.tile_size
        tiling = _TILINGS[self.tile_shape]
        centers = self.tile_centers
        filled = self.labels != EMPTY
        ax.add_collection(
            PolyCollection(
                list(centers[filled][:, None] + size * tiling.corners),
                facecolor=[self.colors[k] for k in self.labels[filled]],
                edgecolor="white",
                linewidth=0.3,
                alpha=0.85,
            )
        )

        # Every edge between two labels once, from the side of the larger one.
        side, r, c = np.nonzero(tiling.around(self.labels, EMPTY) < self.labels)
        ax.add_collection(
            LineCollection(
                list(centers[r, c][:, None] + size * tiling.edges[side]),
                colors="black",
                linewidths=0.8,
                capstyle="round",
            )
        )

        for k, name in enumerate(self.names):
            cells = centers[self.labels == k]
            if len(cells) == 0:
                continue
            # The tile closest to the centroid, so labels stay on their region.
            nearest = np.argmin(np.sum((cells - cells.mean(axis=0)) ** 2, axis=1))
            x, y = cells[nearest]
            ax.text(x, y, name, ha="center", va="center", fontsize=7)
        lower, upper = centers[filled].min(axis=0), centers[filled].max(axis=0)
        ax.set_xlim(lower[0] - 1.5 * size, upper[0] + 1.5 * size)
        ax.set_ylim(lower[1] - 1.5 * size, upper[1] + 1.5 * size)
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
    tile_shape: TileShape = "square",
    compactness: float = 0.5,
    neighbor_pairs=None,
    border_weight: float = 10.0,
) -> MosaicCartogram:
    """Turn a map into a mosaic cartogram with exact tile counts.

    Each region with a positive value gets `max(1, round(value / tile_value))`
    tiles, forming one edge-connected group. Regions with value 0 get no tile:
    their place is left empty or taken by their neighbors. For a count (e.g.
    medals per country), `tile_value=1` makes every tile one item. Detached
    parts of a region (e.g. islands) are dropped: their tiles are added to the
    largest part instead.

    With `neighbor_pairs`, tiles are moved such that the regions that touch are
    those that should, as far as possible: a border is given up when keeping it
    would distort the map too much (see `border_weight`). Compare with
    `MosaicCartogram.neighbor_pairs` to see which ones differ.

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
        tile_shape: `"square"` or `"hexagon"`. Hexagons have six neighbors
            instead of four, all across an edge.
        compactness: How strongly to prefer short region outlines over
            closeness to the guiding map, when choosing which tile to move:
            the distance that is worth an equally long piece of outline.
        neighbor_pairs: Optional `(k, 2)` index pairs of regions that should
            touch, while all others should not, e.g. `region_neighbors` of the
            original map. By default, borders are ignored.
        border_weight: How strongly to prefer correct borders over closeness
            to the guiding map: the distance, in tiles and summed over all
            moved tiles, that is worth one missing or unwanted border.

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
    if tile_shape not in _TILINGS:
        raise ValueError(f"tile_shape must be one of {list(_TILINGS)}.")
    tiling = _TILINGS[tile_shape]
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
    n_rows, n_columns = tiling.shape_covering((upper - lower) / tile_size)
    shape = (n_rows + 2 * margin, n_columns + 2 * margin)
    origin = (lower + upper - tile_size * tiling.extent(shape)) / 2
    centers = (origin + tile_size * tiling.centers(shape)).reshape(-1, 2)
    distances = np.empty((n, *shape))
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
            ).reshape(shape)
            / tile_size
        )

    labels = np.where(distances.min(axis=0) < 0, distances.argmin(axis=0), EMPTY)
    labels = _repair(labels, distances, tiling)
    if neighbor_pairs is not None:
        pairs = np.asarray(neighbor_pairs, dtype=int).reshape(-1, 2)
        if np.any((pairs < 0) | (pairs >= len(values))):
            raise ValueError("neighbor_pairs refers to regions that do not exist.")
        pairs = pairs[np.isin(pairs, present).all(axis=1)]
        neighbor_pairs = np.searchsorted(present, pairs)
    labels = _fix_tile_counts(
        labels, counts, distances, compactness, neighbor_pairs, border_weight, tiling
    )
    labels = np.where(labels == EMPTY, EMPTY, present[labels])
    return MosaicCartogram(
        labels, origin, tile_size, float(tile_value), names, colors, tile_shape
    )


def _count_tiles(labels, n) -> np.ndarray:
    return np.bincount(labels[labels != EMPTY], minlength=n)


def _region_graph(labels, region, tiling=_SQUARE) -> nx.Graph:
    """Edge-adjacency graph of a region's cells, as `(row, column)` nodes."""
    cells = set(map(tuple, np.argwhere(labels == region).tolist()))
    offsets = tiling.offsets.tolist()
    graph = nx.Graph()
    graph.add_nodes_from(cells)
    for r, c in cells:
        graph.add_edges_from(
            ((r, c), other)
            for dr, dc in offsets[r % 2]
            if (other := (r + dr, c + dc)) in cells
        )
    return graph


def _is_cut_cell(labels, region, tiling=_SQUARE) -> np.ndarray:
    """Mask of the cells whose removal would disconnect the region."""
    mask = np.zeros(labels.shape, dtype=bool)
    for cell in nx.articulation_points(_region_graph(labels, region, tiling)):
        mask[cell] = True
    return mask


def _repair(labels, distances, tiling=_SQUARE) -> np.ndarray:
    """Make every region one connected, non-empty group of cells.

    Only the largest connected part of a region is kept, the rest becomes
    empty. Regions without any cell get the one closest to them that can be
    taken without breaking another region.

    Args:
        labels: Region index or `EMPTY` per cell, shape `(rows, columns)`.
        distances: Signed distance of each cell to each region of the guiding
            map, negative inside, shape `(n, rows, columns)`.
        tiling: Geometry of the tiles.

    Returns:
        The repaired labels.
    """
    labels = labels.copy()
    n = len(distances)
    for k in range(n):
        graph = _region_graph(labels, k, tiling)
        parts = sorted(nx.connected_components(graph), key=len)
        for part in parts[:-1]:
            labels[tuple(np.array(list(part)).T)] = EMPTY

    for k in np.flatnonzero(_count_tiles(labels, n) == 0):
        counts = _count_tiles(labels, n)
        takeable = labels == EMPTY
        for other in np.flatnonzero(counts > 1):
            takeable |= (labels == other) & ~_is_cut_cell(labels, other, tiling)
        if not takeable.any():
            raise ValueError("Not enough cells for all regions.")
        cost = np.where(takeable, distances[k], np.inf)
        labels[np.unravel_index(np.argmin(cost), labels.shape)] = k
    return labels


class _Mosaic:
    """Labels under modification, scored by an energy to minimize.

    The energy adds up, in tiles:

    - the signed distance of every tile to the region it belongs to on the
      guiding map,
    - `compactness` times the length of all edges between different labels,
    - `border_weight` per pair of regions that touch but should not, or that
      should but do not.

    Empty space is treated like a region with index `n`, except that it may be
    disconnected, has no tile count and no wanted or unwanted borders. All
    modifications keep regions connected and non-empty.
    """

    def __init__(
        self,
        labels,
        counts,
        distances,
        compactness,
        neighbor_pairs,
        border_weight,
        tiling=_SQUARE,
    ):
        self.tiling = tiling
        self.n = len(distances)
        self.counts = np.asarray(counts)
        self.labels = np.where(labels == EMPTY, self.n, labels)
        # Empty space wants the cells outside every region.
        self.distances = np.concatenate([distances, -distances.min(axis=0)[None]])
        self.edge_cost = compactness * tiling.edge_length
        self.border_weight = 0.0 if neighbor_pairs is None else border_weight
        self.wanted = np.zeros((self.n + 1, self.n + 1), dtype=bool)
        if neighbor_pairs is not None:
            i, j = np.asarray(neighbor_pairs, dtype=int).reshape(-1, 2).T
            self.wanted[i, j] = self.wanted[j, i] = True
        self.cut = np.zeros(labels.shape, dtype=bool)
        for k in range(self.n):
            self.cut |= _is_cut_cell(self.labels, k, tiling)

    def save(self):
        return self.labels.copy(), self.cut.copy()

    def restore(self, saved):
        self.labels, self.cut = saved[0].copy(), saved[1].copy()

    def excess(self) -> np.ndarray:
        """Number of tiles of each region above its target."""
        return (
            np.bincount(self.labels.ravel(), minlength=self.n + 1)[: self.n]
            - self.counts
        )

    def contacts(self) -> np.ndarray:
        """Number of tile edges shared by each pair of labels, symmetric, with
        a zero diagonal."""
        size = self.n + 1
        around = self.tiling.around(self.labels, -1)
        codes = (self.labels * size + around)[around >= 0]
        contacts = np.bincount(codes, minlength=size * size).reshape(size, size)
        np.fill_diagonal(contacts, 0)
        return contacts

    def wrong_borders(self) -> list[tuple[int, int]]:
        """Pairs `(i, j)`, `i < j`, of regions whose border is missing or unwanted."""
        wrong = (self.contacts() > 0) != self.wanted
        i, j = np.nonzero(np.triu(wrong[: self.n, : self.n], 1))
        return list(zip(i.tolist(), j.tolist()))

    def energy(self) -> float:
        rows, columns = np.indices(self.labels.shape)
        energy = self.distances[self.labels, rows, columns].sum()
        energy += self.edge_cost * self.contacts().sum() / 2
        if self.border_weight:
            energy += self.border_weight * len(self.wrong_borders())
        return float(energy)

    def moves(self):
        """All ways to hand a tile over to an adjacent region.

        Tiles whose loss would disconnect the giver are excluded; the last
        tile of a region is not.

        Returns:
            Arrays with one entry per move: giver, receiver, row, column, and
            the change of energy.
        """
        around = self.tiling.around(self.labels, -1)
        side, r, c = np.nonzero((around != self.labels) & (around >= 0) & ~self.cut)
        giver, receiver, around = self.labels[r, c], around[side, r, c], around[:, r, c]
        costs = (
            self.distances[receiver, r, c]
            - self.distances[giver, r, c]
            + self.edge_cost
            * (np.sum(around == giver, axis=0) - np.sum(around == receiver, axis=0))
        )
        if self.border_weight:
            costs = costs + self.border_weight * self._extra_wrong_borders(
                giver, receiver, around
            )
        return giver, receiver, r, c, costs

    def _extra_wrong_borders(self, giver, receiver, around) -> np.ndarray:
        """Change in the number of wrong borders caused by each move.

        Args:
            giver: Label losing the cell, shape `(m,)`.
            receiver: Label getting the cell, shape `(m,)`.
            around: Labels of the cell's neighbors, shape `(k, m)`.
        """
        n, m = self.n, len(giver)
        index = np.arange(m)
        # Tile edges between the cell and each label; the last column collects
        # the sides beyond the grid (label -1) and is dropped.
        touching = np.zeros((m, n + 2), dtype=int)
        for labels in around:
            touching[index, labels] += 1
        touching = touching[:, : n + 1]
        contacts = self.contacts()

        def extra(region, change):
            before, wanted = contacts[region], self.wanted[region]
            result = ((before + change > 0) != wanted).astype(int)
            result -= (before > 0) != wanted
            # Neither empty space nor the two labels themselves.
            result[:, n] = 0
            result[index, giver] = 0
            result[index, receiver] = 0
            return np.where(region == n, 0, result.sum(axis=1))

        before, wanted = contacts[giver, receiver], self.wanted[giver, receiver]
        after = before + touching[index, giver] - touching[index, receiver]
        between = ((after > 0) != wanted).astype(int) - ((before > 0) != wanted)
        between[(giver == n) | (receiver == n)] = 0
        return extra(giver, -touching) + extra(receiver, touching) + between

    def cheapest(self) -> dict[tuple[int, int], tuple[float, tuple[int, int]]]:
        """Cheapest tile to hand over, for each pair of adjacent regions.

        Returns:
            Dict from `(giver, receiver)` to the cost and the cell.
        """
        giver, receiver, r, c, costs = self.moves()
        order = np.argsort(costs, kind="stable")
        _, first = np.unique(
            (giver * (self.n + 1) + receiver)[order], return_index=True
        )
        return {
            (int(giver[i]), int(receiver[i])): (float(costs[i]), (int(r[i]), int(c[i])))
            for i in order[first]
        }

    def apply(self, cell, receiver):
        giver = self.labels[cell]
        self.labels[cell] = receiver
        self.cut[cell] = False
        for k in (giver, receiver):
            if k != self.n:
                region = self.labels == k
                self.cut[region] = _is_cut_cell(self.labels, k, self.tiling)[region]

    def pass_along(self, path) -> tuple[int, int] | None:
        """Pass one tile from each region of the path to the next one.

        Every region on the path but the first and last receives a tile before
        it gives one, so its count is unchanged and it never becomes empty.

        Returns:
            None on success. Otherwise the pair of regions between which no
            tile could be handed over; the labels are then left unchanged.
        """
        saved = self.save()
        for giver, receiver in zip(path, path[1:]):
            move = self.cheapest().get((giver, receiver))
            if move is None:
                self.restore(saved)
                return giver, receiver
            self.apply(move[1], receiver)
        return None

    def fix_tile_counts(self) -> bool:
        """Move tiles between adjacent regions until all counts are exact.

        Every step passes one tile along the cheapest path of adjacent regions
        that ends in a region with too few tiles, starting from one with too
        many or from empty space. Once no region lacks tiles, the remaining
        extra ones are passed on to empty space. Each step brings the total
        error down by at least one.

        Returns:
            Whether the counts are exact; if not, no path was left.
        """
        n = self.n
        blocked: set[tuple[int, int]] = set()
        lengths: Any  # networkx's annotations also cover single-target calls
        paths: Any
        while True:
            excess = self.excess()
            if not excess.any():
                return True

            graph = nx.DiGraph()
            graph.add_nodes_from(range(n + 1))
            for (giver, receiver), (cost, _) in self.cheapest().items():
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
                return False
            failed = self.pass_along(paths[min(ends, key=lambda k: lengths[k])])
            if failed is None:
                blocked.clear()
            else:
                blocked.add(failed)

    def _apply_cheapest_of(self, mask, moves) -> bool:
        """Apply the cheapest move in the mask that leaves its giver non-empty."""
        giver, receiver, r, c, costs = moves
        single = np.append(self.excess() + self.counts <= 1, False)
        allowed = np.flatnonzero(mask & ~single[giver])
        if len(allowed) == 0:
            return False
        i = allowed[np.argmin(costs[allowed])]
        self.apply((int(r[i]), int(c[i])), int(receiver[i]))
        return True

    def connect(self, region, target) -> bool:
        """Grow a region towards another one, tile by tile, until they touch.

        Returns:
            Whether they touch; tile counts are off afterwards.
        """
        # Number of steps from each cell to the target.
        gap = np.where(self.labels == target, 0, -1)
        while (unknown := gap < 0).any():
            reached = (self.tiling.around(gap, -1) >= 0).any(axis=0)
            gap[unknown & reached] = gap.max() + 1
        while (reached := gap[self.labels == region].min()) > 1:
            moves = self.moves()
            _, receiver, r, c, _ = moves
            if not self._apply_cheapest_of(
                (receiver == region) & (gap[r, c] < reached), moves
            ):
                return False
        return True

    def separate(self, region, other) -> bool:
        """Hand over a region's tiles that touch another one to third parties.

        Returns:
            Whether they are apart; tile counts are off afterwards.
        """
        while self.contacts()[region, other]:
            touches = (self.tiling.around(self.labels, -1) == other).any(axis=0)
            moves = self.moves()
            giver, receiver, r, c, _ = moves
            if not self._apply_cheapest_of(
                (giver == region) & (receiver != other) & touches[r, c], moves
            ):
                return False
        return True

    def fix_borders(self) -> None:
        """Repair wrong borders one by one, as long as the energy goes down.

        Each attempt connects or separates a pair of regions, then fixes the
        tile counts again. It is undone unless it lowers the energy, which
        weighs the repaired border against the distortion and any other border
        that got lost. Expects exact tile counts, and preserves them.
        """
        if not self.border_weight:
            return
        best = self.energy()
        improved = True
        while improved:
            improved = False
            for i, j in self.wrong_borders():
                contacts = self.contacts()
                if (contacts[i, j] > 0) == self.wanted[i, j]:
                    continue  # repaired along with another one
                attempt = self.connect if self.wanted[i, j] else self.separate
                start = self.save()
                accepted = None
                for pair in ((i, j), (j, i)):
                    if attempt(*pair) and self.fix_tile_counts():
                        energy = self.energy()
                        if energy < best - 1e-6:
                            best, accepted = energy, self.save()
                    self.restore(start)
                if accepted is not None:
                    self.restore(accepted)
                    improved = True


def _fix_tile_counts(
    labels,
    counts,
    distances,
    compactness=0.5,
    neighbor_pairs=None,
    border_weight=10.0,
    tiling=_SQUARE,
) -> np.ndarray:
    """Make tile counts exact, then repair borders between regions.

    Args:
        labels: Region index or `EMPTY` per cell, shape `(rows, columns)`, with
            every region connected and non-empty (see `_repair`).
        counts: Positive target number of tiles per region, shape `(n,)`.
        distances: Signed distance, in tiles, of each cell to each region of
            the guiding map, negative inside, shape `(n, rows, columns)`.
        compactness: Distance worth an equally long piece of region outline.
        neighbor_pairs: Pairs of regions that should touch, all others should
            not. By default, borders are ignored.
        border_weight: Distance worth one missing or unwanted border.
        tiling: Geometry of the tiles.

    Returns:
        The corrected labels.
    """
    mosaic = _Mosaic(
        labels, counts, distances, compactness, neighbor_pairs, border_weight, tiling
    )
    if not mosaic.fix_tile_counts():
        raise ValueError(
            "Could not reach the requested tile counts without disconnecting "
            "a region; try a smaller tile_value."
        )
    mosaic.fix_borders()
    return np.where(mosaic.labels == mosaic.n, EMPTY, mosaic.labels)
