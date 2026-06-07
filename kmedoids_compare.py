"""Compare Priority K-Medoids (with priority weights) vs
K-Medoids without priority weights (uniform weighting).

- LEFT panel : K-Medoids WITHOUT priority — all stations weighted equally.
  The medoid minimizes plain Euclidean distance to cluster members.

- RIGHT panel: K-Medoids WITH priority — P1 stations pull harder.
  Higher-priority stations get closer medoids at the expense of
  lower-priority stations.

Metrics shown side-by-side:
  * total weighted cost (computed under priority weights for both)
  * max/mean P1-to-center distance
  * per-cluster member counts and medoid road-node name
"""

import argparse
import math
from typing import Dict, List, Sequence, Tuple

from priority_kmeans import (
    DEFAULT_PRIORITY_DISTANCE_WEIGHTS,
    StopPointCluster,
    run_priority_kmedoids,
)
from road_network import ROAD_NODES, build_road_polylines
from station_data import BaseStation, DEFAULT_STATIONS, clone_stations


MAP_WIDTH = 36000
MAP_HEIGHT = 24000

UNIFORM_WEIGHTS = {1: 1.0, 2: 1.0, 3: 1.0}

CLUSTER_PALETTE = [
    "#d32f2f", "#1565c0", "#2e7d32", "#ef6c00",
    "#6a1b9a", "#00838f", "#c2185b", "#558b2f",
    "#4527a0", "#ad1457",
]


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


def p1_distance_stats(clusters: Sequence[StopPointCluster]) -> Dict[str, float]:
    p1_distances: List[float] = []
    per_cluster_max: List[float] = []
    for c in clusters:
        p1_here = [s for s in c.stations if s.priority == 1]
        if not p1_here:
            per_cluster_max.append(0.0)
            continue
        ds = [math.hypot(s.x - c.center_x, s.y - c.center_y) for s in p1_here]
        p1_distances.extend(ds)
        per_cluster_max.append(max(ds))
    if not p1_distances:
        return {"max": 0.0, "mean": 0.0, "cluster_max_max": 0.0}
    return {
        "max": max(p1_distances),
        "mean": sum(p1_distances) / len(p1_distances),
        "cluster_max_max": max(per_cluster_max) if per_cluster_max else 0.0,
    }


def _draw_panel(
    ax,
    title: str,
    clusters: Sequence[StopPointCluster],
    stations: Sequence[BaseStation],
    road_polylines: Sequence[Sequence[Tuple[float, float]]],
    subtitle: str,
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
        extra_edge_color = "#111111" if station.priority == 1 else "#222222"
        extra_edge_w = 1.3 if station.priority == 1 else 0.7
        ax.scatter(
            station.x, station.y,
            s=72 if station.priority == 1 else 56,
            c=color, marker=priority_marker.get(station.priority, "o"),
            edgecolors=extra_edge_color, linewidths=extra_edge_w,
            zorder=5, alpha=0.93,
        )
        ax.annotate(
            station.name, (station.x, station.y),
            xytext=(4, 4), textcoords="offset points",
            fontsize=6.5, color="#1f2b1d", zorder=6,
        )

    for c in clusters:
        color = CLUSTER_PALETTE[(c.cluster_id - 1) % len(CLUSTER_PALETTE)]
        cx, cy = c.center_x, c.center_y

        p1_here = [s for s in c.stations if s.priority == 1]
        for p1 in p1_here:
            ax.plot([cx, p1.x], [cy, p1.y],
                    color=color, linestyle=":", linewidth=1.3, alpha=0.8, zorder=6)

        ax.scatter(cx, cy, s=360, marker="*",
                   facecolors=color, edgecolors="#1a1a1a", linewidths=1.8, zorder=10)
        label = "T{0}".format(c.cluster_id)
        if c.medoid_name:
            label = label + " @" + c.medoid_name
        ax.annotate(
            label, (cx, cy),
            xytext=(10, 10), textcoords="offset points",
            fontsize=10.5, fontweight="bold", color="white",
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
    ax.set_title("{0}\n{1}".format(title, subtitle),
                 fontsize=11.5, fontweight="bold")

    legend_elements = [
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#888888",
               markeredgecolor="#111111", markersize=10, markeredgewidth=1.2, label="Priority 1"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#888888",
               markeredgecolor="#222222", markersize=9, label="Priority 2"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#888888",
               markeredgecolor="#222222", markersize=9, label="Priority 3"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#d32f2f",
               markeredgecolor="#1a1a1a", markersize=15, label="Cluster center"),
        Line2D([0], [0], color="#d32f2f", linestyle=":", linewidth=1.3, label="P1 -> center"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=8, framealpha=0.92)


def _cost_under_weights(
    clusters: Sequence[StopPointCluster],
    weights: Dict[int, float],
) -> float:
    total = 0.0
    for c in clusters:
        for s in c.stations:
            w = weights.get(s.priority, 1.0)
            total += w * math.hypot(s.x - c.center_x, s.y - c.center_y)
    return total


def plot_comparison(
    clusters_no_pri: Sequence[StopPointCluster],
    clusters_pri: Sequence[StopPointCluster],
    stations: Sequence[BaseStation],
    road_polylines: Sequence[Sequence[Tuple[float, float]]],
    pri_weights: Dict[int, float],
    output_path: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p1_no = p1_distance_stats(clusters_no_pri)
    p1_pri = p1_distance_stats(clusters_pri)

    cost_no = _cost_under_weights(clusters_no_pri, pri_weights)
    cost_pri = _cost_under_weights(clusters_pri, pri_weights)

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(22, 11))

    _draw_panel(
        ax=ax_left,
        title="K-Medoids WITHOUT priority (all weights = 1.0)",
        clusters=clusters_no_pri,
        stations=stations,
        road_polylines=road_polylines,
        subtitle=(
            "weighted cost = {0:.0f}   |   "
            "P1 to center: max {1:.0f} m / mean {2:.0f} m".format(
                cost_no, p1_no["max"], p1_no["mean"]
            )
        ),
    )
    _draw_panel(
        ax=ax_right,
        title="K-Medoids WITH priority (P1={0:.1f}, P2={1:.1f}, P3={2:.1f})".format(
            pri_weights[1], pri_weights[2], pri_weights[3]
        ),
        clusters=clusters_pri,
        stations=stations,
        road_polylines=road_polylines,
        subtitle=(
            "weighted cost = {0:.0f}   |   "
            "P1 to center: max {1:.0f} m / mean {2:.0f} m".format(
                cost_pri, p1_pri["max"], p1_pri["mean"]
            )
        ),
    )

    p1_mean_change = 100.0 * (p1_pri["mean"] - p1_no["mean"]) / max(p1_no["mean"], 1e-9)
    fig.suptitle(
        "K-Medoids: Without priority vs With priority (P1={0:.1f}, P2={1:.1f}, P3={2:.1f})   |   "
        "P1 mean distance: {3:.0f} m -> {4:.0f} m   (change {5:+.1f}%)   |   "
        "weighted cost: {6:.0f} -> {7:.0f}".format(
            pri_weights[1], pri_weights[2], pri_weights[3],
            p1_no["mean"], p1_pri["mean"], p1_mean_change,
            cost_no, cost_pri,
        ),
        fontsize=14, fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def print_side_by_side(
    clusters_no_pri: Sequence[StopPointCluster],
    clusters_pri: Sequence[StopPointCluster],
    pri_weights: Dict[int, float],
) -> None:
    print("")
    print("=" * 100)
    print("{:<4s} | {:<44s} | {:<44s}".format(
        "T#", "K-Medoids WITHOUT priority", "K-Medoids WITH priority"
    ))
    print("-" * 100)
    n = min(len(clusters_no_pri), len(clusters_pri))
    for i in range(n):
        np_c = clusters_no_pri[i]
        pr = clusters_pri[i]
        p1_np = [s for s in np_c.stations if s.priority == 1]
        p1_pr = [s for s in pr.stations if s.priority == 1]
        max_np = max((math.hypot(s.x - np_c.center_x, s.y - np_c.center_y) for s in p1_np), default=0.0)
        max_pr = max((math.hypot(s.x - pr.center_x, s.y - pr.center_y) for s in p1_pr), default=0.0)
        name_np = np_c.medoid_name or "?"
        name_pr = pr.medoid_name or "?"
        print("{:<4s} | @{:<3s} ({:>6.0f},{:>6.0f}) n={:<2d} maxP1={:>5.0f}m      | "
              "@{:<3s} ({:>6.0f},{:>6.0f}) n={:<2d} maxP1={:>5.0f}m".format(
                  "T" + str(np_c.cluster_id),
                  name_np, np_c.center_x, np_c.center_y, len(np_c.stations), max_np,
                  name_pr, pr.center_x, pr.center_y, len(pr.stations), max_pr,
              ))
    print("-" * 100)

    cost_np = _cost_under_weights(clusters_no_pri, pri_weights)
    cost_pr = _cost_under_weights(clusters_pri, pri_weights)
    p1_np = p1_distance_stats(clusters_no_pri)
    p1_pr = p1_distance_stats(clusters_pri)
    print("Weighted cost:    No-priority={:>10.0f}   With-priority={:>10.0f}   (diff {:+.1f}%)".format(
        cost_np, cost_pr, 100.0 * (cost_pr - cost_np) / max(cost_np, 1e-9)
    ))
    print("P1 dist (mean):   No-priority={:>7.0f} m  With-priority={:>7.0f} m".format(
        p1_np["mean"], p1_pr["mean"]
    ))
    print("P1 dist (max):    No-priority={:>7.0f} m  With-priority={:>7.0f} m".format(
        p1_np["max"], p1_pr["max"]
    ))
    print("=" * 100)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare K-Medoids with vs without priority weights."
    )
    parser.add_argument("--k", type=int, default=6, help="number of clusters")
    parser.add_argument("--seed", type=int, default=7, help="random seed")
    parser.add_argument("--max-iter", type=int, default=100, help="max iterations")
    parser.add_argument("--road-steps", type=int, default=20,
                        help="road interpolation density for drawing")
    parser.add_argument(
        "--priority-weights",
        default="",
        help="override priority distance weights, e.g. '1:2.0,2:1.0,3:0.5'",
    )
    parser.add_argument(
        "--output-plot",
        default="kmedoids_compare.png",
        help="output path for the comparison figure",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    stations = clone_stations(DEFAULT_STATIONS)
    pri_weights = parse_priority_weights(args.priority_weights)

    candidate_names = list(ROAD_NODES.keys())
    candidate_points = [ROAD_NODES[name] for name in candidate_names]

    # Without priority (uniform weights)
    clusters_no_pri = run_priority_kmedoids(
        stations=stations,
        k=args.k,
        candidates=candidate_points,
        candidate_names=candidate_names,
        priority_distance_weights=dict(UNIFORM_WEIGHTS),
        max_iterations=args.max_iter,
        seed=args.seed,
    )

    # With priority weights
    clusters_pri = run_priority_kmedoids(
        stations=stations,
        k=args.k,
        candidates=candidate_points,
        candidate_names=candidate_names,
        priority_distance_weights=pri_weights,
        max_iterations=args.max_iter,
        seed=args.seed,
    )

    road_polylines = build_road_polylines(steps_per_segment=args.road_steps)

    print_side_by_side(clusters_no_pri, clusters_pri, pri_weights)

    plot_comparison(
        clusters_no_pri=clusters_no_pri,
        clusters_pri=clusters_pri,
        stations=stations,
        road_polylines=road_polylines,
        pri_weights=pri_weights,
        output_path=args.output_plot,
    )
    print("")
    print("Comparison figure saved to:", args.output_plot)


if __name__ == "__main__":
    main()
