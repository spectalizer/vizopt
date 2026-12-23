"""Tests for mosaic cartograms"""

from typing import Any

import networkx as nx
import numpy as np
import pytest

from vizopt.mosaic import (
    _HEXAGON,
    _SQUARE,
    EMPTY,
    _Mosaic,
    _count_tiles,
    _fix_tile_counts,
    _region_graph,
    _repair,
    mosaic_cartogram,
)


def _box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _region(*boxes):
    return [[_box(*box)] for box in boxes]


def _distances(labels, n):
    """Distance of each cell to the nearest cell of each region, -0.5 inside."""
    cells = np.stack(np.indices(labels.shape), axis=-1)
    distances = np.empty((n, *labels.shape))
    for k in range(n):
        own = np.argwhere(labels == k)
        gaps = np.linalg.norm(cells[:, :, None] - own, axis=-1).min(axis=-1)
        distances[k] = gaps - 0.5
    return distances


def _assert_connected(labels, n, tiling=_SQUARE):
    for k in range(n):
        assert nx.is_connected(_region_graph(labels, k, tiling))


# Three 4 x 4 blocks side by side, surrounded by empty cells.
_ROW = np.pad(
    np.repeat([[0, 1, 2]], 4, axis=0).repeat(4, axis=1), 3, constant_values=-1
)


_tilings = pytest.mark.parametrize("tiling", [_SQUARE, _HEXAGON], ids=["sq", "hex"])


@_tilings
def test_tiling_geometry_is_consistent(tiling):
    x, y = tiling.corners.T
    assert np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) / 2 == pytest.approx(1.0)

    shape = (5, 6)
    centers = tiling.centers(shape)
    corners = (centers[:, :, None] + tiling.corners).reshape(-1, 2)
    np.testing.assert_allclose(corners.min(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(corners.max(axis=0), tiling.extent(shape))

    # Each edge lies halfway between the cell and the neighbor across it.
    index = np.arange(30).reshape(shape)
    around = tiling.around(index, -1)
    side, r, c = np.nonzero(around >= 0)
    neighbors = centers.reshape(-1, 2)[around[side, r, c]]
    halfway = (centers[r, c] + neighbors) / 2
    np.testing.assert_allclose(
        centers[r, c] + tiling.edges.mean(axis=1)[side], halfway, atol=1e-12
    )
    # Being a neighbor is mutual, and inner cells have one across every edge.
    pairs = set(zip(index[r, c].tolist(), around[side, r, c].tolist()))
    assert pairs == {(j, i) for i, j in pairs}
    assert (around[:, 1:-1, 1:-1] >= 0).all()
    graph = _region_graph(np.zeros(shape, dtype=int), 0, tiling)
    assert 2 * graph.number_of_edges() == len(side)


@_tilings
@pytest.mark.parametrize(
    "counts", [[16, 16, 16], [20, 16, 12], [1, 30, 5], [30, 1, 30], [1, 1, 1]]
)
def test_tile_counts_become_exact_and_regions_stay_connected(counts, tiling):
    fixed = _fix_tile_counts(_ROW, np.array(counts), _distances(_ROW, 3), tiling=tiling)
    np.testing.assert_array_equal(_count_tiles(fixed, 3), counts)
    _assert_connected(fixed, 3, tiling)


def test_exact_counts_are_left_alone():
    fixed = _fix_tile_counts(_ROW, np.array([16, 16, 16]), _distances(_ROW, 3))
    np.testing.assert_array_equal(fixed, _ROW)


def test_landlocked_region_grows_through_its_neighbor():
    labels = np.full((9, 9), EMPTY)
    labels[2:7, 2:7] = 0
    labels[4, 4] = 1
    fixed = _fix_tile_counts(labels, np.array([24, 4]), _distances(labels, 2))
    np.testing.assert_array_equal(_count_tiles(fixed, 2), [24, 4])
    _assert_connected(fixed, 2)


def test_tiles_pass_through_single_tile_region():
    labels = np.array([[0, 0, 0, 1, 2]])  # no empty cell to draw from
    fixed = _fix_tile_counts(labels, np.array([2, 1, 2]), _distances(labels, 3))
    np.testing.assert_array_equal(fixed, [[0, 0, 1, 2, 2]])


def test_unreachable_counts_raise():
    labels = np.array([[0, 0, 1, 1]])
    with pytest.raises(ValueError, match="tile counts"):
        _fix_tile_counts(labels, np.array([3, 3]), _distances(labels, 2))


def test_repair_keeps_largest_part_and_seeds_missing_regions():
    labels = np.array([[0, 0, 0, EMPTY, 0], [0, 0, 0, EMPTY, EMPTY]])
    distances = np.ones((2, 2, 5))
    distances[1, 1, 2] = -0.1  # region 1 lies within this cell of region 0
    repaired = _repair(labels, distances)
    np.testing.assert_array_equal(
        repaired, [[0, 0, 0, EMPTY, EMPTY], [0, 0, 1, EMPTY, EMPTY]]
    )


def test_mosaic_cartogram_of_simple_map():
    regions = [
        _region((0, 0, 100, 100), (300, 0, 320, 20)),  # with an island
        _region((100, 0, 200, 100)),
        _region((149, 99, 150, 100)),  # tiny, on the border of region 1
    ]
    values = [30.0, 60.0, 0.1]
    mosaic = mosaic_cartogram(regions, values, 1.0, names=["a", "b", "c"])
    np.testing.assert_array_equal(mosaic.tile_counts, [30, 60, 1])
    _assert_connected(mosaic.labels, 3)
    assert [0, 1] in mosaic.neighbor_pairs.tolist()
    # The tiles cover as much area as the map.
    assert mosaic.tile_size**2 * 91 == pytest.approx(100 * 100 * 2 + 400 + 1)
    # The mosaic lies where the map does (the island is dropped).
    rows, columns = np.nonzero(mosaic.labels == 0)
    x = mosaic.origin[0] + mosaic.tile_size * (columns.mean() + 0.5)
    y = mosaic.origin[1] + mosaic.tile_size * (rows.mean() + 0.5)
    np.testing.assert_allclose([x, y], [50, 50], atol=20)


def test_plot_draws_every_tile():
    mosaic = mosaic_cartogram([_region((0, 0, 2, 1))], [8.0], 1.0, names=["a"])
    ax = mosaic.plot()
    assert len(ax.collections[0].get_paths()) == 8
    assert [t.get_text() for t in ax.texts] == ["a"]


def test_invalid_tile_value_raises():
    with pytest.raises(ValueError, match="tile_value"):
        mosaic_cartogram([_region((0, 0, 1, 1))], [1.0], 0.0)


def test_counts_with_zeros_give_one_tile_per_item():
    regions = [_region((k, 0, k + 1, 1)) for k in range(4)]
    mosaic = mosaic_cartogram(regions, [5, 0, 3, 1], 1)
    np.testing.assert_array_equal(mosaic.tile_counts, [5, 0, 3, 1])
    _assert_connected(mosaic.labels, n=1)
    assert 1 not in mosaic.neighbor_pairs
    assert [t.get_text() for t in mosaic.plot().texts] == ["0", "2", "3"]


@pytest.mark.parametrize("values", [[0, 0], [1, -1], [1, np.nan]])
def test_invalid_values_raise(values):
    with pytest.raises(ValueError):
        mosaic_cartogram([_region((k, 0, k + 1, 1)) for k in range(2)], values, 1)


def _touching(labels, n):
    mosaic = _Mosaic(labels, np.ones(n), _distances(labels, n), 0.5, [], 1.0)
    return {(i, j) for i, j in np.argwhere(np.triu(mosaic.contacts()[:n, :n]))}


@_tilings
def test_move_costs_match_energy_changes(tiling):
    rng = np.random.default_rng(0)
    labels = _fix_tile_counts(
        _ROW, np.array([9, 20, 13]), _distances(_ROW, 3), tiling=tiling
    )
    distances = _distances(labels, 3) + rng.normal(size=(3, *labels.shape))
    # One border is there but unwanted, one is wanted but missing.
    mosaic = _Mosaic(labels, np.ones(3), distances, 0.7, [(0, 2), (1, 2)], 5.0, tiling)
    before, saved = mosaic.energy(), mosaic.save()
    moves = list(zip(*mosaic.moves()))
    assert len(moves) > 20
    for _, receiver, r, c, cost in moves:
        mosaic.apply((r, c), receiver)
        assert mosaic.energy() - before == pytest.approx(cost)
        mosaic.restore(saved)


def test_missing_border_is_restored():
    labels = np.full((8, 14), EMPTY)
    labels[2:6, 2:6] = 0
    labels[2:6, 8:12] = 1  # two empty columns in between
    counts, distances = np.array([16, 16]), _distances(labels, 2)
    ignored = _fix_tile_counts(labels, counts, distances)
    np.testing.assert_array_equal(ignored, labels)
    fixed = _fix_tile_counts(labels, counts, distances, neighbor_pairs=[(0, 1)])
    assert _touching(fixed, 2) == {(0, 1)}
    np.testing.assert_array_equal(_count_tiles(fixed, 2), counts)
    _assert_connected(fixed, 2)
    # Not worth it if borders hardly matter.
    kept = _fix_tile_counts(
        labels, counts, distances, neighbor_pairs=[(0, 1)], border_weight=0.1
    )
    np.testing.assert_array_equal(kept, labels)


def test_unwanted_border_is_opened():
    counts, distances = np.array([16, 16, 16]), _distances(_ROW, 3)
    fixed = _fix_tile_counts(
        _ROW, counts, distances, neighbor_pairs=[(1, 2)], border_weight=50.0
    )
    assert _touching(fixed, 3) == {(1, 2)}
    np.testing.assert_array_equal(_count_tiles(fixed, 3), counts)
    _assert_connected(fixed, 3)


def test_neighbor_pairs_index_all_regions():
    # Region 0 has no tiles, 1 and 2 are apart but should touch.
    regions = [
        _region((0, 0, 1, 1)),
        _region((2, 0, 6, 4)),
        _region((7.5, 0, 11.5, 4)),
    ]
    mosaic = mosaic_cartogram(
        regions, [0, 16, 16], 1, neighbor_pairs=[(0, 1), (1, 2)], border_weight=50.0
    )
    assert mosaic.neighbor_pairs.tolist() == [[1, 2]]
    np.testing.assert_array_equal(mosaic.tile_counts, [0, 16, 16])
    with pytest.raises(ValueError, match="neighbor_pairs"):
        mosaic_cartogram(regions, [0, 16, 16], 1, neighbor_pairs=[(1, 3)])


def test_hexagonal_mosaic():
    regions = [_region((0, 0, 4, 4)), _region((4, 0, 8, 4)), _region((9.5, 0, 13.5, 4))]
    mosaic = mosaic_cartogram(
        regions,
        [16, 20, 12],
        1,
        tile_shape="hexagon",
        neighbor_pairs=[(0, 1), (1, 2)],
        border_weight=50.0,
    )
    np.testing.assert_array_equal(mosaic.tile_counts, [16, 20, 12])
    _assert_connected(mosaic.labels, 3, _HEXAGON)
    assert mosaic.neighbor_pairs.tolist() == [[0, 1], [1, 2]]
    # The first region stays in place.
    center = mosaic.tile_centers[mosaic.labels == 0].mean(axis=0)
    np.testing.assert_allclose(center, [2, 2], atol=0.7)
    tiles = mosaic.plot().collections[0].get_paths()
    assert len(tiles) == 48
    assert (
        len(np.unique(np.round(np.asarray(tiles[0].vertices, float), 9), axis=0)) == 6
    )


def test_unknown_tile_shape_raises():
    shape: Any = "circle"
    with pytest.raises(ValueError, match="tile_shape"):
        mosaic_cartogram([_region((0, 0, 1, 1))], [1.0], 1.0, tile_shape=shape)
