"""Compare priority-aware K-Means vs plain (priority-agnostic) K-Means.

Both runs use the same stations, the same k, and the same seed; the ONLY
difference is the per-priority distance weights:

- Priority-aware: {1: 0.75, 2: 1.00, 3: 1.20} (P1 stations pull the center;
  P3 stations push it away, trading off inspection importance vs travel cost).
- Plain: {1: 1.00, 2: 1.00, 3: 1.00} (all stations are treated equally, the
  classic K-Means behaviour on the (x, y) plane).

Generates a two-panel figure plus a per-cluster comparison table in stdout.
"""

import argparse
from typing import Dict, List, Sequence, Tuple

from priority_kmeans import (
    DEFAULT_PRIORITY_DISTANCE_WEIGHTS,
    StopPointCluster,
    run_priority_kmeans,
)
from road_network import build_road_polylines, nearest_point_on_roads
from station_data import BaseStation, DEFAULT_STATIONS, clone_stations


MAP_WIDTH = 36000
MAP_HEIGHT = 24000

CLUSTER_PALETTE = [
    "#d32f2f", "#1565c0", "#2e7d32", "#ef6c00",
    "#6a1b9a", "#00838f", "#c2185b", "#558b2f",
    "#4527a0", "#ad1457",
]


def run_plain_kmeans(
    stations: Sequence[BaseStation],
    k: int,
    max_iterations: int,
    tolerance: float,
    seed: int,
) -> List[StopPointCluster]:
    """Classic K-Means: uniform distance weights across all priority levels."""
    uniform_weights = {1: 1.0, 2: 1.0, 3: 1.0}
    return run_priority_kmeans(
        stations=stations,
        k=k,
        priority_distance_weights=uniform_weights,
        max_iterations=max_iterations,
        tolerance=tolerance,
        seed=seed,
    )


def compute_nearest_road(
    clusters: Sequence[StopPointCluster],
    road_polylines: Sequence[Sequence[Tuple[float, float]]],
) -> Dict[int, Dict[str, float]]:
    out: Dict[int, Dict[str, float]] = {}
    for c in clusters:
        pt, dist, road_idx, seg_idx = nearest_point_on_roads(
            c.center_x, c.center_y, road_polylines
        )
        out[c.cluster_id] = {
            "road_x": float(pt[0]),
            "road_y": float(pt[1]),
            "distance": float(dist),
            "road_index": float(road_idx),
            "segment_index": float(seg_idx),
        }
    return out


def _draw_panel(
    ax,
    title: str,
    clusters: Sequence[StopPointCluster],
    stations: Sequence[BaseStation],
    road_polylines: Sequence[Sequence[Tuple[float, float]]],
    nearest_road: Dict[int, Dict[str, float]],
    total_weighted_cost: float,
) -> None:
    from matplotlib.lines import Line2D

    ax.set_facecolor("#f4f1e6")

    for polyline in road_polylines:
        xs = [p[0] for p in polyline]
        ys = [p[1] for p in polyline]
        ax.plot(xs, ys, color="#6f6559", linewidth=3.6, solid_capstyle="round", zorder=2)
        ax.plot(xs, ys, color="#d6c7ae", linewidth=2.2, solid_capstyle="round", zorder=3)

    cluster_of_station: Dict[str, int] = {}
    for c in clusters:
        for s in c.stations:
            cluster_of_station[s.name] = c.cluster_id

    priority_marker = {1: "^", 2: "o", 3: "s"}
    for station in stations:
        cluster_id = cluster_of_station.get(station.name, 0)
        color = CLUSTER_PALETTE[(cluster_id - 1) % len(CLUSTER_PALETTE)] if cluster_id else "#888888"
        ax.scatter(
            station.x, station.y,
            s=64, c=color, marker=priority_marker.get(station.priority, "o"),
            edgecolors="#222222", linewidths=0.7, zorder=5, alpha=0.92,
        )
        ax.annotate(
            station.name, (station.x, station.y),
            xytext=(4, 4), textcoords="offset points",
            fontsize=6.5, color="#1f2b1d", zorder=6,
        )

    for c in clusters:
        color = CLUSTER_PALETTE[(c.cluster_id - 1) % len(CLUSTER_PALETTE)]
        cx, cy = c.center_x, c.center_y
        info = nearest_road.get(c.cluster_id)
        if info is not None:
            rx, ry = info["road_x"], info["road_y"]
            ax.plot([cx, rx], [cy, ry],
                    color=color, linestyle="--", linewidth=1.7, alpha=0.85, zorder=7)
            ax.scatter(rx, ry, s=140, marker="X",
                       facecolors=color, edgecolors="white", linewidths=1.6, zorder=9)
            ax.annotate(
                "{0:.0f} m".format(info["distance"]),
                ((cx + rx) / 2.0, (cy + ry) / 2.0),
                fontsize=7.5, fontweight="bold", color=color,
                ha="center", va="center", zorder=10,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                          edgecolor=color, alpha=0.9, linewidth=0.8),
            )

        ax.scatter(cx, cy, s=320, marker="*",
                   facecolors=color, edgecolors="#1a1a1a", linewidths=1.6, zorder=10)
        ax.annotate(
            "T{0}".format(c.cluster_id),
            (cx, cy),
            xytext=(8, 8), textcoords="offset points",
            fontsize=11, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=color,
                      edgecolor="#1a1a1a", linewidth=0.9),
            zorder=11,
        )

    ax.set_xlim(0, MAP_WIDTH)
    ax.set_ylim(0, MAP_HEIGHT)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(
        "{0}\ntotal weighted cost = {1:.0f}".format(title, total_weighted_cost),
        fontsize=12, fontweight="bold",
    )

    legend_elements = [
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#888888",
               markeredgecolor="#222222", markersize=9, label="Priority 1"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#888888",
               markeredgecolor="#222222", markersize=9, label="Priority 2"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#888888",
               markeredgecolor="#222222", markersize=9, label="Priority 3"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#d32f2f",
               markeredgecolor="#1a1a1a", markersize=14, label="Cluster center"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#d32f2f",
               markeredgecolor="white", markersize=11, label="Nearest road pt"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=8, framealpha=0.92)


def plot_comparison(
    clusters_priority: Sequence[StopPointCluster],
    clusters_plain: Sequence[StopPointCluster],
    nearest_priority: Dict[int, Dict[str, float]],
    nearest_plain: Dict[int, Dict[str, float]],
    stations: Sequence[BaseStation],
    road_polylines: Sequence[Sequence[Tuple[float, float]]],
    weights: Dict[int, float],
    output_path: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(22, 11))

    total_priority_cost = sum(c.weighted_cost for c in clusters_priority)
    total_plain_cost = sum(c.weighted_cost for c in clusters_plain)

    _draw_panel(
        ax=ax_left,
        title="Priority-aware K-Means  (P1:{0}, P2:{1}, P3:{2})".format(
            weights[1], weights[2], weights[3]
        ),
        clusters=clusters_priority,
        stations=stations,
        road_polylines=road_polylines,
        nearest_road=nearest_priority,
        total_weighted_cost=total_priority_cost,
    )
    _draw_panel(
        ax=ax_right,
        title="Plain K-Means  (uniform weights 1.0)",
        clusters=clusters_plain,
        stations=stations,
        road_polylines=road_polylines,
        nearest_road=nearest_plain,
        total_weighted_cost=total_plain_cost,
    )

    avg_road_priority = (
        sum(v["distance"] for v in nearest_priority.values()) / max(len(nearest_priority), 1)
    )
    avg_road_plain = (
        sum(v["distance"] for v in nearest_plain.values()) / max(len(nearest_plain), 1)
    )
    fig.suptitle(
        "Priority-aware vs Plain K-Means   |   "
        "avg nearest-road distance: {0:.0f} m (priority) vs {1:.0f} m (plain)".format(
            avg_road_priority, avg_road_plain,
        ),
        fontsize=14, fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def print_side_by_side(
    clusters_priority: Sequence[StopPointCluster],
    clusters_plain: Sequence[StopPointCluster],
    nearest_priority: Dict[int, Dict[str, float]],
    nearest_plain: Dict[int, Dict[str, float]],
) -> None:
    print("")
    print("=" * 96)
    print("{:<4s} | {:<32s} | {:<32s} | {:<12s}".format(
        "T#", "Priority-aware K-Means", "Plain K-Means", "Center shift"
    ))
    print("-" * 96)

    total_p_cost = 0.0
    total_q_cost = 0.0
    total_p_road = 0.0
    total_q_road = 0.0
    n = min(len(clusters_priority), len(clusters_plain))
    import math as _math
    for idx in range(n):
        p = clusters_priority[idx]
        q = clusters_plain[idx]
        np_info = nearest_priority.get(p.cluster_id, {})
        nq_info = nearest_plain.get(q.cluster_id, {})
        shift = _math.hypot(p.center_x - q.center_x, p.center_y - q.center_y)
        print("{:<4s} | ({:>6.0f},{:>6.0f}) n={:<2d} rd={:>5.0f}m  | "
              "({:>6.0f},{:>6.0f}) n={:<2d} rd={:>5.0f}m  | {:>7.0f} m".format(
                  "T" + str(p.cluster_id),
                  p.center_x, p.center_y, len(p.stations),
                  float(np_info.get("distance", 0.0)),
                  q.center_x, q.center_y, len(q.stations),
                  float(nq_info.get("distance", 0.0)),
                  shift,
              ))
        total_p_cost += p.weighted_cost
        total_q_cost += q.weighted_cost
        total_p_road += float(np_info.get("distance", 0.0))
        total_q_road += float(nq_info.get("distance", 0.0))

    print("-" * 96)
    print("Total weighted cost:  priority={:>10.0f}   plain={:>10.0f}".format(
        total_p_cost, total_q_cost
    ))
    print("Avg nearest-road (m): priority={:>10.0f}   plain={:>10.0f}".format(
        total_p_road / max(n, 1), total_q_road / max(n, 1)
    ))
    print("=" * 96)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare priority-aware K-Means vs plain K-Means on the same dataset."
    )
    parser.add_argument("--k", type=int, default=6, help="number of clusters")
    parser.add_argument("--seed", type=int, default=7, help="random seed")
    parser.add_argument("--max-iter", type=int, default=100, help="max K-Means iterations")
    parser.add_argument("--tolerance", type=float, default=1e-3, help="convergence tolerance")
    parser.add_argument("--road-steps", type=int, default=20, help="road interpolation density")
    parser.add_argument(
        "--priority-weights",
        default="",
        help=(
            "override priority distance weights, e.g. '1:3.0,2:1.0,3:0.4'. "
            "Higher weight = more important (larger pull on centroid)."
        ),
    )
    parser.add_argument(
        "--output-plot",
        default="kmeans_compare.png",
        help="output path for the comparison figure",
    )
    return parser.parse_args()


def parse_priority_weights(raw_value: str) -> Dict[int, float]:
    weights = dict(DEFAULT_PRIORITY_DISTANCE_WEIGHTS)
    if not raw_value:
        return weights
    for item in raw_value.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            priority_text, weight_text = item.split(":", 1)
            weights[int(priority_text)] = float(weight_text)
        except ValueError:
            raise ValueError("format must be like 1:2.0,2:1.0,3:0.5")
    return weights


def main() -> None:
    args = parse_arguments()
    stations = clone_stations(DEFAULT_STATIONS)
    weights = parse_priority_weights(args.priority_weights)

    clusters_priority = run_priority_kmeans(
        stations=stations,
        k=args.k,
        priority_distance_weights=weights,
        max_iterations=args.max_iter,
        tolerance=args.tolerance,
        seed=args.seed,
    )
    clusters_plain = run_plain_kmeans(
        stations=stations,
        k=args.k,
        max_iterations=args.max_iter,
        tolerance=args.tolerance,
        seed=args.seed,
    )

    road_polylines = build_road_polylines(steps_per_segment=args.road_steps)
    nearest_priority = compute_nearest_road(clusters_priority, road_polylines)
    nearest_plain = compute_nearest_road(clusters_plain, road_polylines)

    print_side_by_side(clusters_priority, clusters_plain, nearest_priority, nearest_plain)

    plot_comparison(
        clusters_priority=clusters_priority,
        clusters_plain=clusters_plain,
        nearest_priority=nearest_priority,
        nearest_plain=nearest_plain,
        stations=stations,
        road_polylines=road_polylines,
        weights=weights,
        output_path=args.output_plot,
    )
    print("")
    print("Comparison figure saved to:", args.output_plot)


if __name__ == "__main__":
    main()
