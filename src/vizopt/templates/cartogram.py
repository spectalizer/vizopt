"""Dorling cartograms: one circle per region, area proportional to a value"""

from collections.abc import Sequence

import numpy as np
from jax import numpy as jnp

from ..base import (
    ObjectiveTerm,
    OptimizationProblem,
    OptimizationProblemTemplate,
    VizOptimizer,
)
from ..components.common import calculate_collision_penalty
from ..scene import Circle, DragBinding, Scene, Style, Text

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
        values = np.asarray(self.values, dtype=np.float64)
        n = len(anchors)
        if values.shape != (n,):
            raise ValueError(f"Expected {n} values, got shape {values.shape}.")
        if n == 0 or np.any(values <= 0):
            raise ValueError("Values must be positive, with at least one region.")
        names = (
            [str(name) for name in self.names]
            if self.names is not None
            else [str(k) for k in range(n)]
        )
        if len(names) != n:
            raise ValueError(f"Expected {n} names, got {len(names)}.")
        colors = list(self.colors) if self.colors is not None else ["#4e79a7"] * n
        if len(colors) != n:
            raise ValueError(f"Expected {n} colors, got {len(colors)}.")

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
