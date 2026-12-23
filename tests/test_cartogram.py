"""Tests for the cartogram templates"""

import numpy as np
import pytest

from vizopt.base import OptimConfig
from vizopt.components.deformation import corner_determinants
from vizopt.templates.cartogram import (
    ContinuousCartogramOptimizer,
    DorlingCartogramOptimizer,
    NonContiguousCartogramOptimizer,
    _mean_jacobians,
    _signed_distances,
    _term_proportions,
    region_neighbors,
)

# Anchors in large projected units (meters), clustered so circles overlap.
_ANCHORS = np.array([[4.0e6, 3.0e6], [4.1e6, 3.0e6], [4.0e6, 3.1e6], [4.6e6, 3.5e6]])
_VALUES = np.array([80e6, 10e6, 40e6, 5e6])


def _min_boundary_gap(positions, radii):
    n = len(radii)
    return min(
        np.linalg.norm(positions[i] - positions[j]) - radii[i] - radii[j]
        for i in range(n)
        for j in range(i)
    )


def test_radii_proportional_to_sqrt_of_values():
    optimizer = DorlingCartogramOptimizer(_ANCHORS, _VALUES, radius_scale=2.0)
    optimizer.optimize(OptimConfig(n_iters=1))
    np.testing.assert_allclose(optimizer.radii_, 2.0 * np.sqrt(_VALUES), rtol=1e-6)


def test_fill_ratio_sets_total_circle_area():
    optimizer = DorlingCartogramOptimizer(_ANCHORS, _VALUES, fill_ratio=0.2)
    optimizer.optimize(OptimConfig(n_iters=1))
    box_area = np.prod(_ANCHORS.max(axis=0) - _ANCHORS.min(axis=0))
    circle_area = np.pi * np.sum(optimizer.radii_.astype(np.float64) ** 2)
    np.testing.assert_allclose(circle_area, 0.2 * box_area, rtol=1e-5)


def test_optimization_removes_overlaps_and_stays_near_anchors():
    optimizer = DorlingCartogramOptimizer(_ANCHORS, _VALUES, fill_ratio=0.5)
    optimizer.optimize(OptimConfig(n_iters=1500, learning_rate=0.02))
    radii = optimizer.radii_
    assert _min_boundary_gap(_ANCHORS, radii) < 0  # overlapping at the anchors
    assert _min_boundary_gap(optimizer.positions_, radii) > -0.01 * radii.mean()
    displacement = np.linalg.norm(optimizer.positions_ - _ANCHORS, axis=1)
    assert displacement.max() < 3 * radii.max()


def test_neighbor_contact_pulls_neighbors_together():
    anchors = np.array([[0.0, 0.0], [10.0, 0.0]])
    values = np.array([1.0, 1.0])
    config = OptimConfig(n_iters=1000, learning_rate=0.02)

    free = DorlingCartogramOptimizer(anchors, values, radius_scale=1.0)
    free.optimize(config)
    linked = DorlingCartogramOptimizer(
        anchors,
        values,
        radius_scale=1.0,
        neighbor_pairs=[[0, 1]],
        weight_neighbor_contact=10.0,
    )
    linked.optimize(config)

    def distance(optimizer):
        return np.linalg.norm(optimizer.positions_[0] - optimizer.positions_[1])

    assert "neighbor_contact" in linked.result_.history[-1]
    assert "neighbor_contact" not in free.result_.history[-1]
    assert distance(linked) < distance(free) - 1.0


def test_scene_labels_and_tooltips():
    optimizer = DorlingCartogramOptimizer(
        _ANCHORS, _VALUES, names=["DE", "AT", "PL", "CZ"]
    )
    scene = optimizer.session(OptimConfig()).scene()
    labels = [e for e in scene.elements if e.kind == "text"]
    assert [label.text for label in labels] == ["DE", "AT", "PL", "CZ"]
    assert labels[0].tooltip == "DE: 8e+07"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"values": [1.0, 2.0]},
        {"values": [1.0, 0.0, 1.0, 1.0]},
        {"values": _VALUES, "names": ["a"]},
        {"values": _VALUES, "colors": ["red"]},
    ],
)
def test_invalid_inputs_raise(kwargs):
    with pytest.raises(ValueError):
        DorlingCartogramOptimizer(_ANCHORS, **kwargs).optimize(OptimConfig(n_iters=1))


def test_results_require_optimize():
    optimizer = DorlingCartogramOptimizer(_ANCHORS, _VALUES)
    with pytest.raises(ValueError):
        _ = optimizer.positions_
    with pytest.raises(ValueError):
        _ = optimizer.radii_


# ---------------------------------------------------------------------------
# Continuous cartogram
# ---------------------------------------------------------------------------


def _square(x0, y0, size=1.0):
    return [[x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size]]


# Two adjacent unit squares; the second one is clockwise and closed, as in
# some GeoJSON files.
_TWO_SQUARES = [
    [[_square(0.0, 0.0)]],
    [[_square(1.0, 0.0)[::-1] + [_square(1.0, 0.0)[-1]]]],
]


def test_continuous_initial_areas_handle_orientation_and_holes():
    regions = [
        [[_square(0.0, 0.0, 4.0), _square(1.0, 1.0)[::-1]]],  # 16 minus a hole of 1
        [[_square(1.0, 1.0)], [_square(5.0, 0.0, 2.0)]],  # two parts: 1 + 4
    ]
    optimizer = ContinuousCartogramOptimizer(regions, [1.0, 1.0], grid_size=8)
    optimizer.optimize(OptimConfig(n_iters=1, learning_rate=1e-9))
    np.testing.assert_allclose(optimizer.areas_, [15.0, 5.0], rtol=1e-4)
    np.testing.assert_allclose(optimizer.target_areas_, [10.0, 10.0], rtol=1e-6)
    polygons = optimizer.polygons_
    assert [len(p) for p in polygons] == [1, 2]
    assert [len(rings) for rings in polygons[0]] == [2]


def test_continuous_cartogram_matches_area_ratio_without_folding():
    optimizer = ContinuousCartogramOptimizer(
        _TWO_SQUARES, [3.0, 1.0], grid_size=16, area_warmup_iters=100
    )
    optimizer.optimize(OptimConfig(n_iters=1500, learning_rate=0.02))
    assert np.abs(optimizer.area_errors_).max() < 0.05
    input_params = optimizer.problem_.input_parameters
    dets = corner_determinants(
        optimizer.result_.optim_vars["displacements"],
        input_params["corners"],
        input_params["grid"].cell_size,
    )
    assert float(np.min(dets)) > 0
    # The shared border is still shared: both squares moved it identically.
    (a,), (b,) = optimizer.polygons_[0], optimizer.polygons_[1]
    np.testing.assert_allclose(a[0][[1, 2]], b[0][[3, 0]], atol=1e-5)


def test_area_weights_grow_with_target_size():
    regions = [[[_square(0.0, 0.0)]], [[_square(2.0, 0.0)]]]
    optimizer = ContinuousCartogramOptimizer(regions, [9.0, 1.0], grid_size=8)
    session = optimizer.session(OptimConfig())
    weights = session.problem.input_parameters["unit_weights"]
    np.testing.assert_allclose(weights, [1.8, 0.2], rtol=1e-6)


# A mainland (area 4) with an island (area 1), next to a neighbor (area 4).
_WITH_ISLAND = [
    [[_square(0.0, 0.0, 2.0)], [_square(0.5, 3.0)]],
    [[_square(2.0, 0.0, 2.0)]],
]


def test_uniform_density_splits_targets_over_polygons():
    split = ContinuousCartogramOptimizer(_WITH_ISLAND, [3.0, 1.0], grid_size=8)
    params = split.session(OptimConfig()).problem.input_parameters
    # Region targets 6.75 and 2.25, the first split 4:1 over its parts.
    np.testing.assert_allclose(params["unit_targets"], [5.4, 1.35, 2.25], rtol=1e-6)
    whole = ContinuousCartogramOptimizer(
        _WITH_ISLAND, [3.0, 1.0], grid_size=8, uniform_density=False
    )
    params = whole.session(OptimConfig()).problem.input_parameters
    np.testing.assert_allclose(params["unit_targets"], [6.75, 2.25], rtol=1e-6)


def test_uniform_density_scales_island_like_mainland():
    optimizer = ContinuousCartogramOptimizer(_WITH_ISLAND, [3.0, 1.0], grid_size=16)
    optimizer.optimize(OptimConfig(n_iters=1500, learning_rate=0.02))
    (mainland,), (island,) = optimizer.polygons_[0]

    def area(ring):
        x, y = ring[:, 0], ring[:, 1]
        return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

    np.testing.assert_allclose(area(mainland) / 4.0, area(island) / 1.0, rtol=0.1)
    assert np.abs(optimizer.area_errors_).max() < 0.05


def _affine_displacements(problem, matrix):
    nodes = problem.input_parameters["grid"].node_xys()
    return {"displacements": (nodes @ (np.array(matrix) - np.eye(2)).T)}


@pytest.mark.parametrize(
    "matrix", [[[2.0, 0.3], [-0.4, 0.5]], [[0.0, -1.0], [1.0, 0.0]]]
)
def test_mean_jacobians_recover_affine_maps(matrix):
    regions = [
        [[_square(0.0, 0.0, 4.0), _square(1.0, 1.0)]],  # with a hole
        [[_square(1.0, 1.0)], [_square(5.0, 0.0, 2.0)[::-1]]],  # two parts
    ]
    problem = ContinuousCartogramOptimizer(
        regions, [1.0, 1.0], grid_size=8
    )._build_problem()
    displacements = _affine_displacements(problem, matrix)["displacements"]
    jacobians = _mean_jacobians(displacements, problem.input_parameters)
    np.testing.assert_allclose(jacobians, [matrix, matrix], atol=1e-4)


def test_proportions_term_allows_scaling_only():
    problem = ContinuousCartogramOptimizer(
        _TWO_SQUARES, [1.0, 1.0], grid_size=8
    )._build_problem()

    def loss(matrix):
        optim_vars = _affine_displacements(problem, matrix)
        return float(_term_proportions(optim_vars, problem.input_parameters))

    assert loss([[1.5, 0.0], [0.0, 1.5]]) == pytest.approx(0.0, abs=1e-6)
    assert loss([[2.0, 0.0], [0.0, 0.5]]) == pytest.approx(2 * 0.75**2, rel=1e-3)
    assert loss([[1.0, 0.5], [0.0, 1.0]]) == pytest.approx(0.25, rel=1e-3)
    assert loss([[0.0, -1.0], [1.0, 0.0]]) == pytest.approx(2.0, rel=1e-3)


def test_proportions_weight_reduces_stretch():
    # A small square squeezed between two growing ones gets narrow and tall.
    regions = [[[_square(float(x), 0.0)]] for x in range(3)]

    def stretch(weight):
        optimizer = ContinuousCartogramOptimizer(
            regions, [5.0, 1.0, 5.0], grid_size=12, weight_proportions=weight
        )
        result = optimizer.optimize(OptimConfig(n_iters=800, learning_rate=0.02))
        jacobian = _mean_jacobians(
            result.optim_vars["displacements"], optimizer.problem_.input_parameters
        )[1]
        return abs(np.log(jacobian[0, 0] / jacobian[1, 1]))

    assert stretch(5.0) < 0.6 * stretch(0.0)


def test_transform_moves_points_with_the_map():
    optimizer = ContinuousCartogramOptimizer(_TWO_SQUARES, [3.0, 1.0], grid_size=8)
    optimizer.optimize(OptimConfig(n_iters=200, learning_rate=0.02))
    corner = optimizer.transform([[1.0, 0.0]])
    (a,), _ = optimizer.polygons_
    np.testing.assert_allclose(corner[0], a[0][1], atol=1e-5)


def test_continuous_invalid_inputs_raise():
    with pytest.raises(ValueError):
        ContinuousCartogramOptimizer(_TWO_SQUARES, [1.0]).session(OptimConfig())
    with pytest.raises(ValueError):
        ContinuousCartogramOptimizer(_TWO_SQUARES, [1.0, -1.0]).session(OptimConfig())
    with pytest.raises(ValueError):
        ContinuousCartogramOptimizer([[[_square(0, 0)]], []], [1.0, 1.0]).session(
            OptimConfig()
        )


def test_continuous_results_require_optimize():
    optimizer = ContinuousCartogramOptimizer(_TWO_SQUARES, [3.0, 1.0])
    with pytest.raises(ValueError):
        _ = optimizer.area_errors_


# ---------------------------------------------------------------------------
# Non-contiguous cartogram
# ---------------------------------------------------------------------------


def _ring_area(ring):
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def test_signed_distances_of_square_with_hole():
    outer = np.array(_square(0.0, 0.0, 4.0))
    hole = np.array(_square(1.0, 1.0))
    seg_from = np.concatenate([outer, hole])
    seg_to = np.concatenate([np.roll(outer, -1, axis=0), np.roll(hole, -1, axis=0)])
    points = np.array([[3.0, 2.0], [1.5, 1.5], [6.0, 2.0], [0.5, 3.5]])
    np.testing.assert_allclose(
        _signed_distances(points, seg_from, seg_to), [-1.0, 0.5, 2.0, -0.5]
    )


def test_region_neighbors_finds_touching_regions():
    regions = [
        [[_square(0.0, 0.0)]],
        [[_square(1.0, 0.0)]],
        [[_square(5.0, 0.0)], [_square(2.1, 0.0)]],  # an island close to region 1
    ]
    np.testing.assert_array_equal(region_neighbors(regions), [[0, 1]])
    np.testing.assert_array_equal(
        region_neighbors(regions, tolerance=0.2), [[0, 1], [1, 2]]
    )


def test_noncontiguous_areas_proportional_to_values():
    regions = [
        [[_square(0.0, 0.0, 2.0), _square(0.5, 0.5)]],  # 4 minus a hole of 1
        [[_square(3.0, 0.0)], [_square(5.0, 0.0)]],  # two parts: 1 + 1
    ]
    optimizer = NonContiguousCartogramOptimizer(regions, [6.0, 1.0], area_scale=0.5)
    optimizer.optimize(OptimConfig(n_iters=1))
    (big,), (part_a, part_b) = optimizer.polygons_
    np.testing.assert_allclose(_ring_area(big[0]) - _ring_area(big[1]), 3.0, rtol=1e-6)
    np.testing.assert_allclose(_ring_area(part_a[0]) + _ring_area(part_b[0]), 0.5)
    np.testing.assert_allclose(optimizer.scales_, [1.0, 0.5], rtol=1e-6)
    # Islands keep their place relative to their mainland: the gap halves.
    np.testing.assert_allclose(part_b[0][0] - part_a[0][0], [1.0, 0.0], atol=1e-5)


def test_noncontiguous_area_ratio_sets_total_area():
    optimizer = NonContiguousCartogramOptimizer(
        _TWO_SQUARES, [3.0, 1.0], area_ratio=0.5
    )
    optimizer.optimize(OptimConfig(n_iters=1))
    (a,), (b,) = optimizer.polygons_
    np.testing.assert_allclose(_ring_area(a[0]), 0.75, rtol=1e-5)
    np.testing.assert_allclose(_ring_area(b[0]), 0.25, rtol=1e-5)


def test_noncontiguous_cartogram_removes_overlaps():
    # Both squares grow to side sqrt(2) around centers 1 apart.
    optimizer = NonContiguousCartogramOptimizer(
        _TWO_SQUARES, [1.0, 1.0], area_ratio=2.0, gap=0.1
    )
    optimizer.optimize(OptimConfig(n_iters=1000, learning_rate=0.02))
    (a,), (b,) = optimizer.polygons_
    separation = max(
        b[0][:, 0].min() - a[0][:, 0].max(), b[0][:, 1].min() - a[0][:, 1].max()
    )
    assert separation > 0.08
    displacement = np.linalg.norm(
        optimizer.positions_ - [[0.5, 0.5], [1.5, 0.5]], axis=1
    )
    assert displacement.max() < 0.5


def test_noncontiguous_neighbor_contact_pulls_neighbors_together():
    # Shrunk to side 0.5, the squares leave a gap of 0.5 between them.
    config = OptimConfig(n_iters=1000, learning_rate=0.02)
    free = NonContiguousCartogramOptimizer(_TWO_SQUARES, [1.0, 1.0], area_ratio=0.25)
    free.optimize(config)
    linked = NonContiguousCartogramOptimizer(
        _TWO_SQUARES,
        [1.0, 1.0],
        area_ratio=0.25,
        neighbor_pairs=[[0, 1]],
        weight_neighbor_contact=10.0,
    )
    linked.optimize(config)

    def distance(optimizer):
        return np.linalg.norm(optimizer.positions_[0] - optimizer.positions_[1])

    assert "neighbor_contact" in linked.result_.history[-1]
    assert distance(free) == pytest.approx(1.0, abs=1e-3)
    assert distance(linked) < 0.6


def test_noncontiguous_regions_drag_by_anchor():
    optimizer = NonContiguousCartogramOptimizer(
        _TWO_SQUARES, [1.0, 1.0], names=["a", "b"]
    )
    session = optimizer.session(OptimConfig(learning_rate=0.01))
    session.pin("positions", 1, value=[5.0, 2.0])
    session.step(3)
    region = next(e for e in session.scene().elements if e.id == "region/1/1")
    assert region.anchor == pytest.approx((5.0, 2.0))
    np.testing.assert_allclose(np.mean(region.points, axis=0), [5.0, 2.0], atol=1e-5)


def test_noncontiguous_invalid_inputs_raise():
    with pytest.raises(ValueError):
        NonContiguousCartogramOptimizer(_TWO_SQUARES, [1.0]).session(OptimConfig())
    with pytest.raises(ValueError):
        NonContiguousCartogramOptimizer(
            _TWO_SQUARES, [1.0, 1.0], neighbor_pairs=[[0, 2]]
        ).session(OptimConfig())
    with pytest.raises(ValueError):
        NonContiguousCartogramOptimizer(
            _TWO_SQUARES, [1.0, 1.0], label_points=[[0.0, 0.0]]
        ).session(OptimConfig())


def test_noncontiguous_results_require_optimize():
    optimizer = NonContiguousCartogramOptimizer(_TWO_SQUARES, [1.0, 1.0])
    with pytest.raises(ValueError):
        _ = optimizer.polygons_
