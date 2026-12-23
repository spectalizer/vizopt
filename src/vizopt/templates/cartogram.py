"""Cartograms: region sizes proportional to a value (Dorling, continuous and
non-contiguous)"""

from collections.abc import Sequence

import jax
import numpy as np
from jax import numpy as jnp

from ..base import (
    ObjectiveTerm,
    OptimizationProblem,
    OptimizationProblemTemplate,
    VizOptimizer,
)
from ..components.common import calculate_collision_penalty
from ..components.deformation import (
    Grid,
    cell_jacobians,
    conformal_distortion,
    corner_determinants,
    displacement_laplacian,
)
from ..scene import Circle, DragBinding, Polygon, Scene, Style, Text
from ..schedules import warmup

# ---------------------------------------------------------------------------
# ObjectiveTerm compute functions
#
# optim_vars keys: "node_xys"
# input_params keys: "anchors", "node_radii", "length_scale", "collision_pairs",
#   "gap", "neighbor_pairs", "names", "values", "colors"
#
# Every term divides lengths by "length_scale" (the mean radius), so the
# weights do not depend on the units of the input coordinates.
# ---------------------------------------------------------------------------


def _term_displacement(optim_vars, input_params):
    offsets = (optim_vars["node_xys"] - input_params["anchors"]) / input_params[
        "length_scale"
    ]
    return jnp.mean(jnp.sum(offsets**2, axis=1))


def _term_collision(optim_vars, input_params):
    scale = input_params["length_scale"]
    return calculate_collision_penalty(
        optim_vars["node_xys"] / scale,
        jnp.asarray(input_params["node_radii"]) / scale,
        input_params["collision_pairs"],
        offset=input_params["gap"] / scale,
    )


def _term_neighbor_contact(optim_vars, input_params):
    pairs = input_params["neighbor_pairs"]
    xys = optim_vars["node_xys"]
    radii = jnp.asarray(input_params["node_radii"])
    dists = jnp.sqrt(jnp.sum((xys[pairs[:, 0]] - xys[pairs[:, 1]]) ** 2, axis=1))
    gaps = dists - radii[pairs[:, 0]] - radii[pairs[:, 1]] - input_params["gap"]
    return jnp.mean(jnp.maximum(gaps / input_params["length_scale"], 0.0) ** 2)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _tooltip(input_params, k) -> str:
    return f"{input_params['names'][k]}: {input_params['values'][k]:,.6g}"


def _plot_configuration(optim_vars, input_params):
    import matplotlib.patches as mpatches
    from matplotlib import pyplot as plt

    xys = np.asarray(optim_vars["node_xys"])
    radii = input_params["node_radii"]
    _, ax = plt.subplots(figsize=(8, 8))
    for k, ((x, y), r) in enumerate(zip(xys, radii)):
        ax.add_patch(
            mpatches.Circle(
                (x, y),
                radius=float(r),
                facecolor=input_params["colors"][k],
                alpha=0.85,
                edgecolor="white",
                linewidth=0.8,
            )
        )
        ax.text(
            x,
            y,
            input_params["names"][k],
            ha="center",
            va="center",
            fontsize=8,
        )
    margin = float(np.max(radii))
    ax.set_xlim(xys[:, 0].min() - margin, xys[:, 0].max() + margin)
    ax.set_ylim(xys[:, 1].min() - margin, xys[:, 1].max() + margin)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.tight_layout()


def _scene_configuration(optim_vars, input_params) -> Scene:
    xys = np.asarray(optim_vars["node_xys"], dtype=float)
    radii = input_params["node_radii"]
    circles = [
        Circle(
            id=f"region/{k}",
            cx=x,
            cy=y,
            r=float(radii[k]),
            style=Style(
                fill=input_params["colors"][k],
                fill_opacity=0.85,
                stroke="white",
                stroke_width_px=1.0,
            ),
            drag=DragBinding(var="node_xys", index=k),
            tooltip=_tooltip(input_params, k),
        )
        for k, (x, y) in enumerate(xys)
    ]
    labels = [
        Text(
            id=f"label/{k}",
            x=x,
            y=y,
            text=str(input_params["names"][k]),
            anchor="middle",
            dy_px=-4.0,
            font_size_px=11.0,
            drag=DragBinding(var="node_xys", index=k),
            tooltip=_tooltip(input_params, k),
        )
        for k, (x, y) in enumerate(xys)
    ]
    return Scene(elements=[*circles, *labels])


def _svg_configuration(snapshots, input_params, size):
    radii = np.asarray(input_params["node_radii"])
    all_xys = np.stack([v["node_xys"] for _, v in snapshots])  # (frames, n, 2)
    margin = float(radii.max())
    x_min = float(all_xys[:, :, 0].min()) - margin
    y_min = float(all_xys[:, :, 1].min()) - margin
    span = max(
        float(all_xys[:, :, 0].max()) + margin - x_min,
        float(all_xys[:, :, 1].max()) + margin - y_min,
    )

    def to_x(x):
        return (float(x) - x_min) / span * size

    def to_y(y):
        return (1 - (float(y) - y_min) / span) * size

    elements: list[dict] = []
    for k, r in enumerate(radii):
        elements.append(
            {
                "tag": "circle",
                "r": f"{r / span * size:.2f}",
                "fill": input_params["colors"][k],
                "fill-opacity": "0.85",
                "stroke": "white",
                "stroke-width": "0.8",
                "cx": [f"{to_x(v['node_xys'][k, 0]):.2f}" for _, v in snapshots],
                "cy": [f"{to_y(v['node_xys'][k, 1]):.2f}" for _, v in snapshots],
            }
        )
    for k, name in enumerate(input_params["names"]):
        elements.append(
            {
                "tag": "text",
                "font-size": "9",
                "font-family": "sans-serif",
                "text-anchor": "middle",
                "dominant-baseline": "central",
                "fill": "black",
                "_text": str(name),
                "x": [f"{to_x(v['node_xys'][k, 0]):.2f}" for _, v in snapshots],
                "y": [f"{to_y(v['node_xys'][k, 1]):.2f}" for _, v in snapshots],
            }
        )
    return elements


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _validate_regions(n, values, names, colors):
    """Check per-region inputs and fill in default names and colors.

    Returns:
        Values as a float64 array, names and colors as lists of strings.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (n,):
        raise ValueError(f"Expected {n} values, got shape {values.shape}.")
    if n == 0 or np.any(values <= 0):
        raise ValueError("Values must be positive, with at least one region.")
    names = (
        [str(name) for name in names] if names is not None else list(map(str, range(n)))
    )
    if len(names) != n:
        raise ValueError(f"Expected {n} names, got {len(names)}.")
    colors = list(colors) if colors is not None else ["#4e79a7"] * n
    if len(colors) != n:
        raise ValueError(f"Expected {n} colors, got {len(colors)}.")
    return values, names, colors


def _radius_scale_for_fill_ratio(anchors, values, fill_ratio) -> float:
    """Radius per square root of value such that the circles cover `fill_ratio`
    of the anchors' bounding box."""
    extent = anchors.max(axis=0) - anchors.min(axis=0)
    box_area = float(extent[0] * extent[1])
    if box_area <= 0.0:
        box_area = float(max(extent.max(), 1.0)) ** 2
    return float(np.sqrt(fill_ratio * box_area / (np.pi * values.sum())))


class DorlingCartogramOptimizer(VizOptimizer):
    """Dorling cartogram: one circle per region, with area proportional to a value.

    Each circle starts at its region's anchor point (e.g. a centroid in an
    equal-area projection) and moves as little as possible while circles stop
    overlapping. Minimizes a weighted sum of:

    - `displacement`: mean squared distance between circles and their anchors.
    - `collision`: circles should not overlap (with an optional gap).
    - `neighbor_contact` (only when `neighbor_pairs` is given): circles of
      neighboring regions should touch.

    Lengths are measured in units of the mean radius, so weights do not depend
    on the units of the anchor coordinates.

    Args:
        anchors: Region anchor points, shape `(n, 2)`, in a projected (planar)
            coordinate system.
        values: Positive value per region, e.g. population; circle areas are
            proportional to it.
        names: Optional label per region, defaults to `"0"`, `"1"`, ...
        neighbor_pairs: Optional `(k, 2)` index pairs of neighboring regions.
        radius_scale: Circle radius per square root of value. When `None`, it
            is chosen so that circles cover `fill_ratio` of the anchors'
            bounding box.
        fill_ratio: Total circle area as a fraction of the anchors' bounding
            box area; used only when `radius_scale` is `None`.
        gap: Minimum distance between circle boundaries, in anchor units.
        colors: Optional CSS fill color per region.
        weight_displacement: Weight of the displacement term.
        weight_collision: Weight of the collision term.
        weight_neighbor_contact: Weight of the neighbor contact term.
    """

    def __init__(
        self,
        anchors,
        values: Sequence[float] | np.ndarray,
        *,
        names: Sequence[str] | None = None,
        neighbor_pairs=None,
        radius_scale: float | None = None,
        fill_ratio: float = 0.3,
        gap: float = 0.0,
        colors: Sequence[str] | None = None,
        weight_displacement: float = 1.0,
        weight_collision: float = 10.0,
        weight_neighbor_contact: float = 1.0,
    ):
        self.anchors = anchors
        self.values = values
        self.names = names
        self.neighbor_pairs = neighbor_pairs
        self.radius_scale = radius_scale
        self.fill_ratio = fill_ratio
        self.gap = gap
        self.colors = colors
        self.weight_displacement = weight_displacement
        self.weight_collision = weight_collision
        self.weight_neighbor_contact = weight_neighbor_contact

    def _build_problem(self) -> OptimizationProblem:
        anchors = np.asarray(self.anchors, dtype=np.float32).reshape(-1, 2)
        n = len(anchors)
        values, names, colors = _validate_regions(
            n, self.values, self.names, self.colors
        )

        radius_scale = (
            self.radius_scale
            if self.radius_scale is not None
            else _radius_scale_for_fill_ratio(anchors, values, self.fill_ratio)
        )
        node_radii = (radius_scale * np.sqrt(values)).astype(np.float32)
        length_scale = float(node_radii.mean())

        rows, cols = np.tril_indices(n, k=-1)
        collision_pairs = np.stack([rows, cols], axis=1).astype(np.int32)

        input_parameters = {
            "anchors": anchors,
            "node_radii": node_radii,
            "length_scale": length_scale,
            "collision_pairs": collision_pairs,
            "gap": float(self.gap),
            "names": names,
            "values": values,
            "colors": colors,
        }
        terms = [
            ObjectiveTerm("displacement", _term_displacement, self.weight_displacement),
            ObjectiveTerm("collision", _term_collision, self.weight_collision),
        ]
        if self.neighbor_pairs is not None and len(self.neighbor_pairs) > 0:
            input_parameters["neighbor_pairs"] = np.asarray(
                self.neighbor_pairs, dtype=np.int32
            ).reshape(-1, 2)
            terms.append(
                ObjectiveTerm(
                    "neighbor_contact",
                    _term_neighbor_contact,
                    self.weight_neighbor_contact,
                )
            )

        def initialize(_, seed):
            # A little noise separates coincident anchors, where the collision
            # gradient is undefined.
            rng = np.random.default_rng(seed)
            noise = rng.standard_normal((n, 2)).astype(np.float32) * 0.05
            return {"node_xys": anchors + noise * length_scale}

        return OptimizationProblemTemplate(
            terms=terms,
            initialize=initialize,
            plot_configuration=_plot_configuration,
            svg_configuration=_svg_configuration,
            scene_configuration=_scene_configuration,
        ).instantiate(input_parameters, var_scales={"node_xys": length_scale})

    @property
    def positions_(self) -> np.ndarray:
        """Optimized circle centers, shape `(n, 2)`.

        Raises:
            ValueError: If optimize() has not been called yet.
        """
        if not hasattr(self, "result_"):
            raise ValueError("No result yet — call optimize() first.")
        return np.asarray(self.result_.optim_vars["node_xys"])

    @property
    def radii_(self) -> np.ndarray:
        """Circle radii, shape `(n,)`, in anchor units.

        Raises:
            ValueError: If optimize() has not been called yet.
        """
        if not hasattr(self, "result_"):
            raise ValueError("No result yet — call optimize() first.")
        return np.asarray(self.problem_.input_parameters["node_radii"])


# ===========================================================================
# Continuous (contiguous) cartogram
# ===========================================================================
#
# optim_vars keys: "displacements" (grid node displacements, (n_nodes, 2))
# input_params keys: see ContinuousCartogramOptimizer._build_problem
# ---------------------------------------------------------------------------


def _deformed_vertices(displacements, input_params):
    """Deformed ring vertices, relative to their ring's first vertex."""
    moved = input_params["relative_vertices"] + jnp.sum(
        input_params["stencil_weights"][..., None]
        * displacements[input_params["stencil_indices"]],
        axis=1,
    )
    return moved - moved[input_params["vertex_ring_start"]]


def _areas(displacements, input_params, edge_segments, n_segments):
    """Areas (outer rings minus holes) summed over segments of edges."""
    q = _deformed_vertices(displacements, input_params)
    q_from, q_to = q[input_params["edge_from"]], q[input_params["edge_to"]]
    cross = q_from[:, 0] * q_to[:, 1] - q_from[:, 1] * q_to[:, 0]
    return jax.ops.segment_sum(
        0.5 * input_params["edge_coef"] * cross,
        edge_segments,
        num_segments=n_segments,
    )


def _region_areas(displacements, input_params):
    """Area of each region."""
    return _areas(
        displacements,
        input_params,
        input_params["edge_region"],
        len(input_params["target_areas"]),
    )


def _term_area(optim_vars, input_params):
    targets = input_params["unit_targets"]
    areas = _areas(
        optim_vars["displacements"],
        input_params,
        input_params["edge_unit"],
        len(targets),
    )
    log_ratios = jnp.log(jnp.maximum(areas / targets, 1e-9))
    weights = input_params["unit_weights"]
    return jnp.sum(weights * log_ratios**2) / jnp.sum(weights)


def _term_fold(optim_vars, input_params):
    grid = input_params["grid"]
    dets = corner_determinants(
        optim_vars["displacements"], input_params["corners"], grid.cell_size
    )
    return jnp.sum(jnp.maximum(input_params["min_corner_det"] - dets, 0.0))


def _term_shape(optim_vars, input_params):
    grid = input_params["grid"]
    jacobians = cell_jacobians(
        optim_vars["displacements"], input_params["corners"], grid.cell_size
    )
    return jnp.mean(conformal_distortion(jacobians))


def _mean_jacobians(displacements, input_params):
    """Jacobian of the deformation averaged over each region, `(n, 2, 2)`.

    By the divergence theorem, the integral of a gradient over a region is a
    boundary integral of the mapped points times the outward normals, so the
    outlines are all it takes.
    """
    q = _deformed_vertices(displacements, input_params)
    midpoints = 0.5 * (q[input_params["edge_from"]] + q[input_params["edge_to"]])
    return jax.ops.segment_sum(
        midpoints[:, :, None] * input_params["edge_normals"][:, None, :],
        input_params["edge_region"],
        num_segments=len(input_params["target_areas"]),
    )


def _term_proportions(optim_vars, input_params):
    jacobians = (
        _mean_jacobians(optim_vars["displacements"], input_params)
        / input_params["target_scales"][:, None, None]
    )
    # What remains besides a uniform scaling: stretch, shear and rotation.
    mean_scales = 0.5 * jnp.trace(jacobians, axis1=1, axis2=2)
    residuals = jacobians - mean_scales[:, None, None] * jnp.eye(2)
    weights = input_params["proportion_weights"]
    return jnp.sum(weights * jnp.sum(residuals**2, axis=(1, 2))) / jnp.sum(weights)


def _term_smoothness(optim_vars, input_params):
    laplacian = displacement_laplacian(
        optim_vars["displacements"], input_params["grid"]
    )
    return jnp.mean(jnp.sum(laplacian**2, axis=-1))


def _term_position(optim_vars, input_params):
    mean = jnp.mean(optim_vars["displacements"], axis=0)
    return jnp.sum((mean / input_params["grid"].cell_size) ** 2)


def _prepare_rings(regions):
    """Flatten nested region polygons into vertex and edge arrays.

    Returns a dict of numpy arrays: ring vertices (closing duplicates
    dropped), per-ring metadata (including unsigned areas and a global index
    of the polygon, or part, the ring belongs to), and the shoelace edges with
    a coefficient that makes outer rings count positively and holes
    negatively, whatever their orientation.
    """
    vertices, ring_region, ring_polygon, ring_outer, ring_starts, ring_lengths = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    edge_from, edge_to, edge_coef, edge_region, edge_part = [], [], [], [], []
    ring_areas, ring_part = [], []
    n_vertices = 0
    n_parts = 0
    for k, polygons in enumerate(regions):
        for p, rings in enumerate(polygons):
            for r, ring in enumerate(rings):
                ring = np.asarray(ring, dtype=np.float64).reshape(-1, 2)
                if len(ring) > 1 and np.array_equal(ring[0], ring[-1]):
                    ring = ring[:-1]
                if len(ring) < 3:
                    raise ValueError(f"Region {k} has a ring with < 3 vertices.")
                rel = ring - ring[0]
                signed = 0.5 * np.sum(
                    rel[:, 0] * np.roll(rel[:, 1], -1)
                    - np.roll(rel[:, 0], -1) * rel[:, 1]
                )
                m = len(ring)
                idx = n_vertices + np.arange(m)
                edge_from.append(idx)
                edge_to.append(np.roll(idx, -1))
                edge_coef.append(np.full(m, np.sign(signed) * (1 if r == 0 else -1)))
                edge_region.append(np.full(m, k))
                edge_part.append(np.full(m, n_parts))
                vertices.append(ring)
                ring_region.append(k)
                ring_polygon.append(p)
                ring_outer.append(r == 0)
                ring_starts.append(n_vertices)
                ring_lengths.append(m)
                ring_areas.append(abs(signed))
                ring_part.append(n_parts)
                n_vertices += m
            n_parts += 1
    if not vertices:
        raise ValueError("No region polygons given.")
    ring_starts_arr = np.array(ring_starts)
    ring_lengths_arr = np.array(ring_lengths)
    return {
        "vertices": np.concatenate(vertices),
        "vertex_ring_start": np.repeat(ring_starts_arr, ring_lengths_arr),
        "ring_region": np.array(ring_region),
        "ring_polygon": np.array(ring_polygon),
        "ring_outer": np.array(ring_outer),
        "ring_starts": ring_starts_arr,
        "ring_lengths": ring_lengths_arr,
        "ring_areas": np.array(ring_areas),
        "ring_part": np.array(ring_part),
        "edge_from": np.concatenate(edge_from).astype(np.int32),
        "edge_to": np.concatenate(edge_to).astype(np.int32),
        "edge_coef": np.concatenate(edge_coef).astype(np.float32),
        "edge_region": np.concatenate(edge_region).astype(np.int32),
        "edge_part": np.concatenate(edge_part).astype(np.int32),
    }


def _ring_centroid(ring) -> np.ndarray:
    ring = np.asarray(ring, dtype=np.float64)
    rel = ring - ring[0]
    nxt = np.roll(rel, -1, axis=0)
    cross = rel[:, 0] * nxt[:, 1] - nxt[:, 0] * rel[:, 1]
    area = cross.sum() / 2
    if abs(area) < 1e-12:
        return ring.mean(axis=0)
    return ring[0] + np.sum((rel + nxt) * cross[:, None], axis=0) / (6 * area)


def _initial_region_areas(rings, n) -> np.ndarray:
    """Area of each region (outer rings minus holes), checked to be positive."""
    if set(rings["ring_region"]) != set(range(n)):
        raise ValueError("Every region needs at least one polygon.")
    areas = np.zeros(n)
    np.add.at(
        areas,
        rings["ring_region"],
        np.where(rings["ring_outer"], 1.0, -1.0) * rings["ring_areas"],
    )
    if np.any(areas <= 0):
        raise ValueError("Every region needs a positive area.")
    return areas


def _label_points(rings, n, label_points) -> np.ndarray:
    """Given label points, checked, or the centroid of each region's largest
    outer ring."""
    if label_points is not None:
        label_points = np.asarray(label_points, dtype=np.float64)
        if label_points.shape != (n, 2):
            raise ValueError(f"Expected label_points of shape ({n}, 2).")
        return label_points
    points = np.zeros((n, 2))
    for k in range(n):
        outer = np.flatnonzero((rings["ring_region"] == k) & rings["ring_outer"])
        r = outer[np.argmax(rings["ring_areas"][outer])]
        start, length = rings["ring_starts"][r], rings["ring_lengths"][r]
        points[k] = _ring_centroid(rings["vertices"][start : start + length])
    return points


def _interpolate(displacements, points, indices, weights) -> np.ndarray:
    displacements = np.asarray(displacements)
    return points + np.sum(weights[..., None] * displacements[indices], axis=1)


def _deformed_rings(optim_vars, input_params) -> list[np.ndarray]:
    """Absolute deformed coordinates of every ring."""
    moved = _interpolate(
        optim_vars["displacements"],
        input_params["vertices"],
        input_params["stencil_indices"],
        input_params["stencil_weights"],
    )
    return [
        moved[start : start + length]
        for start, length in zip(
            input_params["ring_starts"], input_params["ring_lengths"]
        )
    ]


def _nest_rings(rings, input_params) -> list[list[list[np.ndarray]]]:
    """Group a flat list of rings back into regions, polygons and rings."""
    regions: list[list[list[np.ndarray]]] = [[] for _ in input_params["names"]]
    for ring, k, outer in zip(
        rings, input_params["ring_region"], input_params["ring_outer"]
    ):
        if outer:
            regions[k].append([])
        regions[k][-1].append(ring)
    return regions


def _deformed_labels(optim_vars, input_params) -> np.ndarray:
    return _interpolate(
        optim_vars["displacements"],
        input_params["label_points"],
        input_params["label_indices"],
        input_params["label_weights"],
    )


def _region_tooltip(input_params, k, area) -> str:
    error = area / input_params["target_areas"][k] - 1
    return (
        f"{input_params['names'][k]}: {input_params['values'][k]:,.6g}"
        f" (area error {error:+.1%})"
    )


def _continuous_scene_configuration(optim_vars, input_params) -> Scene:
    rings = _deformed_rings(optim_vars, input_params)
    areas = np.asarray(_region_areas(optim_vars["displacements"], input_params))
    labels = _deformed_labels(optim_vars, input_params)
    elements: list = []
    for k in input_params["draw_order"]:
        for r in np.flatnonzero(
            (input_params["ring_region"] == k) & input_params["ring_outer"]
        ):
            elements.append(
                Polygon(
                    id=f"region/{k}/{r}",
                    points=[(float(x), float(y)) for x, y in rings[r]],
                    style=Style(
                        fill=input_params["colors"][k],
                        fill_opacity=0.85,
                        stroke="white",
                        stroke_width_px=0.75,
                    ),
                    tooltip=_region_tooltip(input_params, k, areas[k]),
                )
            )
    for k, (x, y) in enumerate(labels):
        elements.append(
            Text(
                id=f"label/{k}",
                x=float(x),
                y=float(y),
                text=str(input_params["names"][k]),
                anchor="middle",
                dy_px=-4.0,
                font_size_px=10.0,
                tooltip=_region_tooltip(input_params, k, areas[k]),
            )
        )
    return Scene(elements=elements)


def _continuous_plot_configuration(optim_vars, input_params, show_grid=False):
    """Plot the deformed regions, optionally over the deformed grid."""
    import matplotlib.patches as mpatches
    from matplotlib import pyplot as plt

    rings = _deformed_rings(optim_vars, input_params)
    labels = _deformed_labels(optim_vars, input_params)
    _, ax = plt.subplots(figsize=(9, 9))
    if show_grid:
        grid = input_params["grid"]
        nodes = (grid.node_xys() + np.asarray(optim_vars["displacements"])).reshape(
            grid.ny + 1, grid.nx + 1, 2
        )
        for line in [*nodes, *nodes.transpose(1, 0, 2)]:
            ax.plot(line[:, 0], line[:, 1], color="lightgray", linewidth=0.4)
    for k in input_params["draw_order"]:
        for r in np.flatnonzero(
            (input_params["ring_region"] == k) & input_params["ring_outer"]
        ):
            ax.add_patch(
                mpatches.Polygon(
                    rings[r],
                    closed=True,
                    facecolor=input_params["colors"][k],
                    alpha=0.85,
                    edgecolor="white",
                    linewidth=0.5,
                )
            )
    for k, (x, y) in enumerate(labels):
        ax.text(x, y, input_params["names"][k], ha="center", va="center", fontsize=7)
    all_xy = np.concatenate(rings)
    ax.set_xlim(all_xy[:, 0].min(), all_xy[:, 0].max())
    ax.set_ylim(all_xy[:, 1].min(), all_xy[:, 1].max())
    ax.set_aspect("equal")
    ax.axis("off")
    plt.tight_layout()


def _continuous_svg_configuration(snapshots, input_params, size):
    frames = [_deformed_rings(v, input_params) for _, v in snapshots]
    all_xy = np.concatenate([np.concatenate(rings) for rings in frames])
    x_min, y_min = all_xy.min(axis=0)
    span = float((all_xy.max(axis=0) - all_xy.min(axis=0)).max())

    def points(ring):
        sx = (ring[:, 0] - x_min) / span * size
        sy = (1 - (ring[:, 1] - y_min) / span) * size
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(sx, sy))

    elements = []
    for k in input_params["draw_order"]:
        for r in np.flatnonzero(
            (input_params["ring_region"] == k) & input_params["ring_outer"]
        ):
            elements.append(
                {
                    "tag": "polygon",
                    "fill": input_params["colors"][k],
                    "fill-opacity": "0.85",
                    "stroke": "white",
                    "stroke-width": "0.5",
                    "stroke-linejoin": "round",
                    "points": [points(rings[r]) for rings in frames],
                }
            )
    return elements


class ContinuousCartogramOptimizer(VizOptimizer):
    """Continuous cartogram: deform a map so region areas match values.

    The whole plane is deformed by a regular grid of control points, and region
    outlines move with it (bilinear interpolation inside each cell), so shared
    borders stay shared and the space between regions (e.g. sea) deforms too.
    Minimizes a weighted sum of:

    - `area`: squared log ratio of each region's area to its target area,
      averaged with weights proportional to the target areas, so that small
      regions (which the grid cannot resolve) do not distort the fit. With
      `uniform_density`, each polygon of a region (e.g. the mainland and each
      island) has its own target instead, so all parts scale alike.
    - `fold`: every grid cell must keep its orientation (corner determinants
      at least `min_corner_det`), which keeps the map injective.
    - `shape`: each cell should be deformed by a similarity (rotation plus
      scaling), which keeps local shapes recognizable.
    - `proportions`: each region as a whole should keep its proportions and
      orientation. Penalizes the stretch, shear and rotation in the Jacobian
      of the deformation averaged over the region. `shape` does not prevent
      them, as it only looks at single cells, and allows any rotation.
    - `smoothness`: discrete Laplacian of the displacement field.
    - `position`: the mean displacement should be zero, so the map does not
      drift.

    Target areas are proportional to the values and sum to the total
    undeformed area of the regions.

    Args:
        regions: One entry per region: a list of polygons, each a list of
            rings (outer ring first, then holes), each ring an `(m, 2)` array
            of vertices in a projected (planar, ideally equal-area) system.
            This is the nesting of GeoJSON MultiPolygon coordinates.
        values: Positive value per region, e.g. population.
        names: Optional label per region, defaults to `"0"`, `"1"`, ...
        label_points: Optional `(n, 2)` label anchor per region, deformed with
            the map; defaults to the centroid of each region's largest outer
            ring.
        grid_size: Number of grid cells along the longer side.
        grid_margin: Padding around the regions, as a fraction of their
            longer extent.
        min_corner_det: Smallest allowed corner determinant of a deformed cell,
            relative to its undeformed area.
        area_warmup_iters: Number of iterations over which the area weight
            ramps up linearly from 1% to 100%; 0 disables the ramp.
        uniform_density: Spread each region's target area over its polygons
            in proportion to their undeformed areas, as if the value were
            uniformly distributed over the region. Without it, only region
            totals count, and the optimizer may inflate whichever part is
            cheapest to grow, typically an island surrounded by sea.
        colors: Optional CSS fill color per region.
        weight_area: Weight of the area term.
        weight_fold: Weight of the fold term.
        weight_shape: Weight of the shape term.
        weight_proportions: Weight of the proportions term.
        weight_smoothness: Weight of the smoothness term.
        weight_position: Weight of the position term.
    """

    def __init__(
        self,
        regions,
        values: Sequence[float] | np.ndarray,
        *,
        names: Sequence[str] | None = None,
        label_points=None,
        grid_size: int = 64,
        grid_margin: float = 0.1,
        min_corner_det: float = 0.01,
        area_warmup_iters: int = 300,
        uniform_density: bool = True,
        colors: Sequence[str] | None = None,
        weight_area: float = 5.0,
        weight_fold: float = 10.0,
        weight_shape: float = 1.0,
        weight_proportions: float = 1.0,
        weight_smoothness: float = 0.1,
        weight_position: float = 1.0,
    ):
        self.regions = regions
        self.values = values
        self.names = names
        self.label_points = label_points
        self.grid_size = grid_size
        self.grid_margin = grid_margin
        self.min_corner_det = min_corner_det
        self.area_warmup_iters = area_warmup_iters
        self.uniform_density = uniform_density
        self.colors = colors
        self.weight_area = weight_area
        self.weight_fold = weight_fold
        self.weight_shape = weight_shape
        self.weight_proportions = weight_proportions
        self.weight_smoothness = weight_smoothness
        self.weight_position = weight_position

    def _build_problem(self) -> OptimizationProblem:
        n = len(self.regions)
        values, names, colors = _validate_regions(
            n, self.values, self.names, self.colors
        )
        rings = _prepare_rings(self.regions)
        initial_areas = _initial_region_areas(rings, n)
        vertices = rings["vertices"]
        grid = Grid.covering(vertices, self.grid_size, self.grid_margin)
        stencil_indices, stencil_weights = grid.bilinear_weights(vertices)
        target_areas = values * initial_areas.sum() / values.sum()

        if self.uniform_density:
            n_parts = int(rings["ring_part"].max()) + 1
            part_areas = np.zeros(n_parts)
            np.add.at(
                part_areas,
                rings["ring_part"],
                np.where(rings["ring_outer"], 1.0, -1.0) * rings["ring_areas"],
            )
            if np.any(part_areas <= 0):
                raise ValueError("Every polygon needs a positive area.")
            part_region = np.zeros(n_parts, dtype=int)
            part_region[rings["ring_part"]] = rings["ring_region"]
            unit_targets = (
                target_areas[part_region] * part_areas / initial_areas[part_region]
            )
            edge_unit = rings["edge_part"]
        else:
            unit_targets, edge_unit = target_areas, rings["edge_region"]

        # Outward normals times edge lengths, per unit of region area.
        edges = vertices[rings["edge_to"]] - vertices[rings["edge_from"]]
        edge_normals = (
            rings["edge_coef"][:, None]
            * np.stack([edges[:, 1], -edges[:, 0]], axis=1)
            / initial_areas[rings["edge_region"]][:, None]
        )

        label_points = _label_points(rings, n, self.label_points)
        label_indices, label_weights = grid.bilinear_weights(label_points)

        input_parameters = {
            "grid": grid,
            "corners": grid.cell_corners(),
            "min_corner_det": float(self.min_corner_det),
            "vertices": vertices,
            "relative_vertices": (
                vertices - vertices[rings["vertex_ring_start"]]
            ).astype(np.float32),
            "vertex_ring_start": rings["vertex_ring_start"].astype(np.int32),
            "stencil_indices": stencil_indices,
            "stencil_weights": stencil_weights,
            "edge_from": rings["edge_from"],
            "edge_to": rings["edge_to"],
            "edge_coef": rings["edge_coef"],
            "edge_region": rings["edge_region"],
            "ring_region": rings["ring_region"],
            "ring_outer": rings["ring_outer"],
            "ring_starts": rings["ring_starts"],
            "ring_lengths": rings["ring_lengths"],
            "initial_areas": initial_areas,
            "target_areas": target_areas.astype(np.float32),
            "target_scales": np.sqrt(target_areas / initial_areas).astype(np.float32),
            "edge_normals": edge_normals.astype(np.float32),
            "proportion_weights": (target_areas / target_areas.mean()).astype(
                np.float32
            ),
            "edge_unit": edge_unit,
            "unit_targets": unit_targets.astype(np.float32),
            "unit_weights": (unit_targets / unit_targets.mean()).astype(np.float32),
            "label_points": label_points,
            "label_indices": label_indices,
            "label_weights": label_weights,
            "draw_order": np.argsort(-initial_areas),
            "names": names,
            "values": values,
            "colors": colors,
        }
        area_schedule = (
            warmup(0.0, 1.0, self.area_warmup_iters)
            if self.area_warmup_iters > 0
            else None
        )
        n_nodes = grid.n_nodes

        def initialize(_, seed):
            return {"displacements": np.zeros((n_nodes, 2), dtype=np.float32)}

        return OptimizationProblemTemplate(
            terms=[
                ObjectiveTerm("area", _term_area, self.weight_area, area_schedule),
                ObjectiveTerm("fold", _term_fold, self.weight_fold),
                ObjectiveTerm("shape", _term_shape, self.weight_shape),
                ObjectiveTerm(
                    "proportions", _term_proportions, self.weight_proportions
                ),
                ObjectiveTerm("smoothness", _term_smoothness, self.weight_smoothness),
                ObjectiveTerm("position", _term_position, self.weight_position),
            ],
            initialize=initialize,
            plot_configuration=_continuous_plot_configuration,
            svg_configuration=_continuous_svg_configuration,
            scene_configuration=_continuous_scene_configuration,
        ).instantiate(input_parameters, var_scales={"displacements": grid.cell_size})

    def _require_result(self):
        if not hasattr(self, "result_"):
            raise ValueError("No result yet — call optimize() first.")
        return self.result_.optim_vars, self.problem_.input_parameters

    @property
    def polygons_(self) -> list[list[list[np.ndarray]]]:
        """Deformed regions, with the nesting of the regions argument.

        Raises:
            ValueError: If optimize() has not been called yet.
        """
        optim_vars, input_params = self._require_result()
        rings = _deformed_rings(optim_vars, input_params)
        return _nest_rings(rings, input_params)

    @property
    def areas_(self) -> np.ndarray:
        """Deformed region areas, shape `(n,)`.

        Raises:
            ValueError: If optimize() has not been called yet.
        """
        optim_vars, input_params = self._require_result()
        return np.asarray(_region_areas(optim_vars["displacements"], input_params))

    @property
    def target_areas_(self) -> np.ndarray:
        """Target region areas, shape `(n,)`.

        Raises:
            ValueError: If optimize() has not been called yet.
        """
        _, input_params = self._require_result()
        return np.asarray(input_params["target_areas"])

    @property
    def area_errors_(self) -> np.ndarray:
        """Relative area errors `area / target - 1`, shape `(n,)`.

        Raises:
            ValueError: If optimize() has not been called yet.
        """
        return self.areas_ / self.target_areas_ - 1

    def transform(self, points) -> np.ndarray:
        """Deform arbitrary points (e.g. city locations) with the fitted map.

        Args:
            points: Points in the input coordinate system, shape `(m, 2)`.

        Returns:
            Deformed points, shape `(m, 2)`.

        Raises:
            ValueError: If optimize() has not been called yet.
        """
        optim_vars, input_params = self._require_result()
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        indices, weights = input_params["grid"].bilinear_weights(points)
        return _interpolate(optim_vars["displacements"], points, indices, weights)


# ===========================================================================
# Non-contiguous cartogram
# ===========================================================================
#
# optim_vars keys: "positions" (where each region's anchor sits, (n, 2))
# input_params keys: see NonContiguousCartogramOptimizer._build_problem
#
# Each region is its outline scaled about its anchor, then translated so that
# the anchor sits at its position: "local" coordinates are relative to the
# anchor, after scaling. Distances to a region are read from its signed
# distance field, precomputed on a small grid in its local coordinates.
# ---------------------------------------------------------------------------


def _point_segment_distances(points, seg_from, seg_to) -> np.ndarray:
    """Distances from each point to each segment, shape `(p, e)`."""
    direction = seg_to - seg_from
    rel = points[:, None, :] - seg_from[None]
    length_sq = np.maximum(np.sum(direction**2, axis=1), 1e-300)
    t = np.clip(np.sum(rel * direction, axis=-1) / length_sq, 0.0, 1.0)
    return np.linalg.norm(rel - t[..., None] * direction, axis=-1)


def _signed_distances(points, seg_from, seg_to) -> np.ndarray:
    """Signed distance from each point to the region bounded by the segments:
    negative inside (even-odd rule, so holes are outside), shape `(p,)`."""
    distances = _point_segment_distances(points, seg_from, seg_to).min(axis=1)
    y_from, y_to = seg_from[:, 1], seg_to[:, 1]
    py = points[:, None, 1]
    straddles = (y_from > py) != (y_to > py)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = seg_from[:, 0] + (py - y_from) * (seg_to[:, 0] - seg_from[:, 0]) / (
            y_to - y_from
        )
    crossings = np.sum(straddles & (points[:, None, 0] < x_cross), axis=1)
    return np.where(crossings % 2 == 1, -distances, distances)


def _ring_segments(rings, ring_ids, vertices) -> tuple[np.ndarray, np.ndarray]:
    """Edges of the given rings, as `(e, 2)` start and end points."""
    starts, ends = [], []
    for r in ring_ids:
        start, length = rings["ring_starts"][r], rings["ring_lengths"][r]
        ring = vertices[start : start + length]
        starts.append(ring)
        ends.append(np.roll(ring, -1, axis=0))
    return np.concatenate(starts), np.concatenate(ends)


def _resample(seg_from, seg_to, n_samples) -> tuple[np.ndarray, float]:
    """`n_samples` points evenly spaced along the segments, and their spacing."""
    lengths = np.linalg.norm(seg_to - seg_from, axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    spacing = cumulative[-1] / n_samples
    t = (np.arange(n_samples) + 0.5) * spacing
    edge = np.clip(
        np.searchsorted(cumulative, t, side="right") - 1, 0, len(lengths) - 1
    )
    fraction = (t - cumulative[edge]) / np.maximum(lengths[edge], 1e-300)
    points = seg_from[edge] + fraction[:, None] * (seg_to[edge] - seg_from[edge])
    return points, float(spacing)


def region_neighbors(regions, tolerance: float = 0.0) -> np.ndarray:
    """Pairs of regions whose outlines touch, e.g. countries sharing a border.

    Args:
        regions: One entry per region: a list of polygons, each a list of
            rings, each an `(m, 2)` array of vertices (the nesting of GeoJSON
            MultiPolygon coordinates).
        tolerance: Largest distance between two outlines, in input units, at
            which they still count as touching. Outlines from different
            sources rarely share their vertices exactly.

    Returns:
        Index pairs `(i, j)` with `i < j`, shape `(k, 2)`.
    """
    rings = _prepare_rings(regions)
    vertices = rings["vertices"]
    n = int(rings["ring_region"].max()) + 1
    eps = 1e-9 * float(np.ptp(vertices, axis=0).max())
    segments = [
        _ring_segments(rings, np.flatnonzero(rings["ring_region"] == k), vertices)
        for k in range(n)
    ]
    boxes = np.array(
        [[seg_from.min(axis=0), seg_from.max(axis=0)] for seg_from, _ in segments]
    )
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            separation = np.maximum(
                boxes[j, 0] - boxes[i, 1], boxes[i, 0] - boxes[j, 1]
            )
            if np.any(separation > tolerance + eps):
                continue
            distance = min(
                _point_segment_distances(segments[i][0], *segments[j]).min(),
                _point_segment_distances(segments[j][0], *segments[i]).min(),
            )
            if distance <= tolerance + eps:
                pairs.append((i, j))
    return np.array(pairs, dtype=np.int32).reshape(-1, 2)


def _distances_to_region(points, region, input_params):
    """Signed distances from local points of some region to another region.

    Args:
        points: Points in the local coordinates of `region`, shape `(..., 2)`.
        region: Index of the region, broadcastable to `points.shape[:-1]`.
        input_params: The problem's input parameters.

    Returns:
        Bilinearly interpolated signed distances, shape `points.shape[:-1]`.
        Outside the region's distance grid, the distance to the grid is added
        to the value at the nearest grid point.
    """
    nodes = input_params["sdf_nodes"]
    origin = jnp.asarray(input_params["sdf_origins"])[region]
    cell = jnp.asarray(input_params["sdf_cells"])[region]
    u = (points - origin) / cell
    clamped = jnp.clip(u, 0.0, nodes - 1.0)
    outside_sq = jnp.sum(((u - clamped) * cell) ** 2, axis=-1)
    outside = jnp.where(
        outside_sq > 0, jnp.sqrt(jnp.where(outside_sq > 0, outside_sq, 1.0)), 0.0
    )
    corner = jnp.clip(jnp.floor(clamped), 0, nodes - 2).astype(jnp.int32)
    fx, fy = (clamped - corner)[..., 0], (clamped - corner)[..., 1]
    ix, iy = corner[..., 0], corner[..., 1]
    grids = jnp.asarray(input_params["sdf_grids"])

    def at(dx, dy):
        return grids[region, (iy + dy) * nodes + ix + dx]

    value = (
        at(0, 0) * (1 - fx) * (1 - fy)
        + at(1, 0) * fx * (1 - fy)
        + at(0, 1) * (1 - fx) * fy
        + at(1, 1) * fx * fy
    )
    return value + outside


def _pair_distances(positions, sources, targets, input_params):
    """Signed distances from the boundary samples of each source region to its
    target region, shape `(pairs, samples)`."""
    offsets = positions[sources] - positions[targets]
    points = input_params["samples"][sources] + offsets[:, None, :]
    return _distances_to_region(points, targets[:, None], input_params)


def _term_placement(optim_vars, input_params):
    offsets = (optim_vars["positions"] - input_params["anchors"]) / input_params[
        "length_scale"
    ]
    return jnp.mean(jnp.sum(offsets**2, axis=1))


def _term_overlap(optim_vars, input_params):
    sources, targets = input_params["overlap_pairs"].T
    distances = _pair_distances(optim_vars["positions"], sources, targets, input_params)
    depths = (
        jnp.maximum(input_params["gap"] - distances, 0.0) / input_params["length_scale"]
    )
    spacing = input_params["sample_spacing"][sources][:, None]
    return jnp.sum(spacing * depths**2) / len(input_params["sample_spacing"])


def _term_contact(optim_vars, input_params):
    first, second = input_params["neighbor_pairs"].T
    positions = optim_vars["positions"]
    distances = jnp.minimum(
        _pair_distances(positions, first, second, input_params).min(axis=1),
        _pair_distances(positions, second, first, input_params).min(axis=1),
    )
    gaps = (distances - input_params["gap"]) / input_params["length_scale"]
    return jnp.mean(jnp.maximum(gaps, 0.0) ** 2)


def _placed_rings(optim_vars, input_params) -> list[np.ndarray]:
    """Absolute coordinates of every scaled and translated ring."""
    positions = np.asarray(optim_vars["positions"], dtype=np.float64)
    moved = input_params["local_vertices"] + positions[input_params["vertex_region"]]
    return [
        moved[start : start + length]
        for start, length in zip(
            input_params["ring_starts"], input_params["ring_lengths"]
        )
    ]


def _outer_rings_by_draw_order(input_params):
    """`(region, ring)` index pairs of outer rings, largest regions first."""
    return [
        (k, r)
        for k in input_params["draw_order"]
        for r in np.flatnonzero(
            (input_params["ring_region"] == k) & input_params["ring_outer"]
        )
    ]


def _noncontiguous_scene_configuration(optim_vars, input_params) -> Scene:
    rings = _placed_rings(optim_vars, input_params)
    positions = np.asarray(optim_vars["positions"], dtype=float)
    elements: list = [
        Polygon(
            id=f"region/{k}/{r}",
            points=[(float(x), float(y)) for x, y in rings[r]],
            anchor=(float(positions[k, 0]), float(positions[k, 1])),
            style=Style(
                fill=input_params["colors"][k],
                fill_opacity=0.85,
                stroke="white",
                stroke_width_px=0.75,
            ),
            drag=DragBinding(var="positions", index=int(k)),
            tooltip=_tooltip(input_params, k),
        )
        for k, r in _outer_rings_by_draw_order(input_params)
    ]
    for k, (x, y) in enumerate(positions):
        elements.append(
            Text(
                id=f"label/{k}",
                x=float(x),
                y=float(y),
                text=str(input_params["names"][k]),
                anchor="middle",
                dy_px=-4.0,
                font_size_px=10.0,
                drag=DragBinding(var="positions", index=k),
                tooltip=_tooltip(input_params, k),
            )
        )
    return Scene(elements=elements)


def _noncontiguous_plot_configuration(optim_vars, input_params, show_original=False):
    """Plot the placed regions, optionally over the original outlines."""
    import matplotlib.patches as mpatches
    from matplotlib import pyplot as plt

    rings = _placed_rings(optim_vars, input_params)
    positions = np.asarray(optim_vars["positions"])
    _, ax = plt.subplots(figsize=(9, 9))
    drawn = [rings[r] for _, r in _outer_rings_by_draw_order(input_params)]
    if show_original:
        for k, r in _outer_rings_by_draw_order(input_params):
            start, length = (
                input_params["ring_starts"][r],
                input_params["ring_lengths"][r],
            )
            original = input_params["vertices"][start : start + length]
            drawn.append(original)
            ax.add_patch(
                mpatches.Polygon(
                    original,
                    closed=True,
                    facecolor="none",
                    edgecolor="lightgray",
                    linewidth=0.5,
                )
            )
    for k, r in _outer_rings_by_draw_order(input_params):
        ax.add_patch(
            mpatches.Polygon(
                rings[r],
                closed=True,
                facecolor=input_params["colors"][k],
                alpha=0.85,
                edgecolor="white",
                linewidth=0.5,
            )
        )
    for k, (x, y) in enumerate(positions):
        ax.text(x, y, input_params["names"][k], ha="center", va="center", fontsize=7)
    all_xy = np.concatenate(drawn)
    ax.set_xlim(all_xy[:, 0].min(), all_xy[:, 0].max())
    ax.set_ylim(all_xy[:, 1].min(), all_xy[:, 1].max())
    ax.set_aspect("equal")
    ax.axis("off")
    plt.tight_layout()


def _noncontiguous_svg_configuration(snapshots, input_params, size):
    frames = [_placed_rings(v, input_params) for _, v in snapshots]
    all_xy = np.concatenate([np.concatenate(rings) for rings in frames])
    x_min, y_min = all_xy.min(axis=0)
    span = float((all_xy.max(axis=0) - all_xy.min(axis=0)).max())

    def points(ring):
        sx = (ring[:, 0] - x_min) / span * size
        sy = (1 - (ring[:, 1] - y_min) / span) * size
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(sx, sy))

    return [
        {
            "tag": "polygon",
            "fill": input_params["colors"][k],
            "fill-opacity": "0.85",
            "stroke": "white",
            "stroke-width": "0.5",
            "stroke-linejoin": "round",
            "points": [points(rings[r]) for rings in frames],
        }
        for k, r in _outer_rings_by_draw_order(input_params)
    ]


class NonContiguousCartogramOptimizer(VizOptimizer):
    """Non-contiguous cartogram: regions keep their shape, scaled to their value.

    Each region is scaled about its anchor (its label point) so that its area
    is proportional to its value, as in Olson's non-contiguous cartograms,
    then translated as little as possible so that regions do not overlap.
    Shapes are preserved exactly; neighbors lose their shared borders.
    Minimizes a weighted sum of:

    - `placement`: mean squared distance between regions' anchors and their
      original positions.
    - `overlap`: no region's boundary may lie inside another region (or
      within `gap` of it). Boundaries are sampled at `n_samples` points per
      region and the squared penetration depths are integrated along them.
    - `neighbor_contact` (only when `neighbor_pairs` is given): neighboring
      regions should stay within `gap` of each other, which keeps the
      arrangement recognizable as regions move apart.

    Overlaps are measured with a signed distance field of each scaled region,
    precomputed on a grid of `sdf_resolution` x `sdf_resolution` points, so the
    cost per step does not depend on the number of outline vertices. Lengths
    are measured in units of the mean region size (square root of the scaled
    area), so weights do not depend on the units of the coordinates.

    Args:
        regions: One entry per region: a list of polygons, each a list of
            rings (outer ring first, then holes), each ring an `(m, 2)` array
            of vertices in a projected (planar, ideally equal-area) system.
            This is the nesting of GeoJSON MultiPolygon coordinates.
        values: Positive value per region, e.g. population.
        names: Optional label per region, defaults to `"0"`, `"1"`, ...
        label_points: Optional `(n, 2)` anchor per region, the center of its
            scaling and the position of its label; defaults to the centroid of
            each region's largest outer ring.
        neighbor_pairs: Optional `(k, 2)` index pairs of neighboring regions,
            e.g. from region_neighbors().
        area_scale: Scaled area per unit of value. When `None`, it is chosen
            so that the scaled regions cover `area_ratio` times the regions'
            original total area. Olson's classic layout, where no region grows
            and overlaps are rare, is `min(area / value)` over the regions.
        area_ratio: Total scaled area as a fraction of the original total
            area; used only when `area_scale` is `None`.
        gap: Minimum distance between regions, in input units.
        n_samples: Number of boundary sample points per region.
        sdf_resolution: Number of signed distance grid points along each axis
            of each region.
        colors: Optional CSS fill color per region.
        weight_placement: Weight of the placement term.
        weight_overlap: Weight of the overlap term.
        weight_neighbor_contact: Weight of the neighbor contact term.
    """

    def __init__(
        self,
        regions,
        values: Sequence[float] | np.ndarray,
        *,
        names: Sequence[str] | None = None,
        label_points=None,
        neighbor_pairs=None,
        area_scale: float | None = None,
        area_ratio: float = 1.0,
        gap: float = 0.0,
        n_samples: int = 128,
        sdf_resolution: int = 48,
        colors: Sequence[str] | None = None,
        weight_placement: float = 1.0,
        weight_overlap: float = 100.0,
        weight_neighbor_contact: float = 1.0,
    ):
        self.regions = regions
        self.values = values
        self.names = names
        self.label_points = label_points
        self.neighbor_pairs = neighbor_pairs
        self.area_scale = area_scale
        self.area_ratio = area_ratio
        self.gap = gap
        self.n_samples = n_samples
        self.sdf_resolution = sdf_resolution
        self.colors = colors
        self.weight_placement = weight_placement
        self.weight_overlap = weight_overlap
        self.weight_neighbor_contact = weight_neighbor_contact

    def _build_problem(self) -> OptimizationProblem:
        n = len(self.regions)
        values, names, colors = _validate_regions(
            n, self.values, self.names, self.colors
        )
        if self.sdf_resolution < 2 or self.n_samples < 1:
            raise ValueError("Need sdf_resolution >= 2 and n_samples >= 1.")
        rings = _prepare_rings(self.regions)
        initial_areas = _initial_region_areas(rings, n)
        anchors = _label_points(rings, n, self.label_points)
        area_scale = (
            self.area_scale
            if self.area_scale is not None
            else self.area_ratio * initial_areas.sum() / values.sum()
        )
        target_areas = area_scale * values
        scales = np.sqrt(target_areas / initial_areas)
        length_scale = float(np.mean(np.sqrt(target_areas)))
        gap = float(self.gap)

        vertex_region = np.repeat(rings["ring_region"], rings["ring_lengths"])
        local_vertices = scales[vertex_region, None] * (
            rings["vertices"] - anchors[vertex_region]
        )

        nodes = self.sdf_resolution
        samples = np.zeros((n, self.n_samples, 2))
        sample_spacing = np.zeros(n)
        sdf_origins = np.zeros((n, 2))
        sdf_cells = np.zeros((n, 2))
        sdf_grids = np.zeros((n, nodes * nodes))
        for k in range(n):
            seg_from, seg_to = _ring_segments(
                rings, np.flatnonzero(rings["ring_region"] == k), local_vertices
            )
            samples[k], sample_spacing[k] = _resample(seg_from, seg_to, self.n_samples)
            low, high = seg_from.min(axis=0), seg_from.max(axis=0)
            margin = 0.1 * float((high - low).max()) + gap + 1e-3 * length_scale
            low, high = low - margin, high + margin
            sdf_origins[k] = low
            sdf_cells[k] = (high - low) / (nodes - 1)
            xs = low[0] + np.arange(nodes) * sdf_cells[k, 0]
            ys = low[1] + np.arange(nodes) * sdf_cells[k, 1]
            grid_x, grid_y = np.meshgrid(xs, ys)  # row-major: index iy * nodes + ix
            grid_points = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
            sdf_grids[k] = _signed_distances(grid_points, seg_from, seg_to)

        rows, cols = np.nonzero(~np.eye(n, dtype=bool))
        input_parameters = {
            "anchors": anchors.astype(np.float32),
            "scales": scales,
            "target_areas": target_areas,
            "length_scale": length_scale,
            "gap": gap,
            "samples": samples.astype(np.float32),
            "sample_spacing": (sample_spacing / length_scale).astype(np.float32),
            "sdf_nodes": nodes,
            "sdf_origins": sdf_origins.astype(np.float32),
            "sdf_cells": sdf_cells.astype(np.float32),
            "sdf_grids": sdf_grids.astype(np.float32),
            "overlap_pairs": np.stack([rows, cols], axis=1).astype(np.int32),
            "vertices": rings["vertices"],
            "local_vertices": local_vertices,
            "vertex_region": vertex_region,
            "ring_region": rings["ring_region"],
            "ring_outer": rings["ring_outer"],
            "ring_starts": rings["ring_starts"],
            "ring_lengths": rings["ring_lengths"],
            "draw_order": np.argsort(-target_areas),
            "names": names,
            "values": values,
            "colors": colors,
        }
        terms = [
            ObjectiveTerm("placement", _term_placement, self.weight_placement),
            ObjectiveTerm("overlap", _term_overlap, self.weight_overlap),
        ]
        if self.neighbor_pairs is not None and len(self.neighbor_pairs) > 0:
            neighbor_pairs = np.asarray(self.neighbor_pairs, dtype=np.int32).reshape(
                -1, 2
            )
            if neighbor_pairs.min() < 0 or neighbor_pairs.max() >= n:
                raise ValueError(f"neighbor_pairs must index regions 0..{n - 1}.")
            input_parameters["neighbor_pairs"] = neighbor_pairs
            terms.append(
                ObjectiveTerm(
                    "neighbor_contact", _term_contact, self.weight_neighbor_contact
                )
            )

        def initialize(_, seed):
            return {"positions": anchors.astype(np.float32)}

        return OptimizationProblemTemplate(
            terms=terms,
            initialize=initialize,
            plot_configuration=_noncontiguous_plot_configuration,
            svg_configuration=_noncontiguous_svg_configuration,
            scene_configuration=_noncontiguous_scene_configuration,
        ).instantiate(input_parameters, var_scales={"positions": length_scale})

    def _require_result(self):
        if not hasattr(self, "result_"):
            raise ValueError("No result yet — call optimize() first.")
        return self.result_.optim_vars, self.problem_.input_parameters

    @property
    def positions_(self) -> np.ndarray:
        """Optimized anchor position of each region, shape `(n, 2)`.

        Raises:
            ValueError: If optimize() has not been called yet.
        """
        optim_vars, _ = self._require_result()
        return np.asarray(optim_vars["positions"])

    @property
    def scales_(self) -> np.ndarray:
        """Linear scale factor of each region, shape `(n,)`.

        Raises:
            ValueError: If optimize() has not been called yet.
        """
        _, input_params = self._require_result()
        return np.asarray(input_params["scales"])

    @property
    def polygons_(self) -> list[list[list[np.ndarray]]]:
        """Scaled and translated regions, with the nesting of the regions
        argument.

        Raises:
            ValueError: If optimize() has not been called yet.
        """
        optim_vars, input_params = self._require_result()
        rings = _placed_rings(optim_vars, input_params)
        return _nest_rings(rings, input_params)
