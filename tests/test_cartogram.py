"""Tests for the Dorling cartogram template"""

import numpy as np
import pytest

from vizopt.base import OptimConfig
from vizopt.templates.cartogram import DorlingCartogramOptimizer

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
