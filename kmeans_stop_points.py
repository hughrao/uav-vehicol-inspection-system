import argparse
import csv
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
            priority = int(priority_text)
            weight = float(weight_text)
        except ValueError:
            raise ValueError("priority weight format must be like 1:0.75,2:1.0,3:1.2")
        if priority <= 0 or weight <= 0:
            raise ValueError("priority and weight must both be positive")
        weights[priority] = weight
    return weights


def load_stations_from_csv(path: str) -> List[BaseStation]:
    stations = []
    with open(path, "r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        required_fields = {"name", "x", "y", "priority"}
        if not reader.fieldnames or not required_fields.issubset(set(reader.fieldnames)):
            raise ValueError("csv must contain header columns: name,x,y,priority")
        for row in reader:
            stations.append(
                BaseStation(
                    row["name"].strip(),
                    float(row["x"]),
                    float(row["y"]),
                    int(row["priority"]),
                )
            )
    if not stations:
        raise ValueError("csv does not contain any base station rows")
    return stations


def compute_nearest_road_points(
    clusters: Sequence[StopPointCluster],
    road_polylines: Sequence[Sequence[Tuple[float, float]]],
) -> List[Dict[str, object]]:
    """For each cluster center find the closest point on any road polyline."""
    results: List[Dict[str, object]] = []
    for cluster in clusters:
        (snap_xy, distance, road_idx, seg_idx) = nearest_point_on_roads(
            cluster.center_x, cluster.center_y, road_polylines
        )
        results.append(
            {
                "cluster_id": cluster.cluster_id,
                "center_x": cluster.center_x,
                "center_y": cluster.center_y,
                "road_x": float(snap_xy[0]),
                "road_y": float(snap_xy[1]),
                "distance": float(distance),
                "road_index": int(road_idx),
                "segment_index": int(seg_idx),
            }
        )
    return results


def write_results_to_csv(
    path: str,
    clusters: Sequence[StopPointCluster],
    nearest_road: Sequence[Dict[str, object]] = (),
) -> None:
    lookup = {int(item["cluster_id"]): item for item in nearest_road}
    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "cluster_id",
                "stop_x",
                "stop_y",
                "nearest_road_x",
                "nearest_road_y",
                "nearest_road_distance",
                "representative_station",
                "station_count",
                "weighted_cost",
                "stations",
            ]
        )
        for cluster in clusters:
            item = lookup.get(cluster.cluster_id)
            road_x = round(float(item["road_x"]), 2) if item else ""
            road_y = round(float(item["road_y"]), 2) if item else ""
            road_d = round(float(item["distance"]), 2) if item else ""
            writer.writerow(
                [
                    cluster.cluster_id,
                    round(cluster.center_x, 2),
                    round(cluster.center_y, 2),
                    road_x,
                    road_y,
                    road_d,
                    cluster.representative_station.name,
                    len(cluster.stations),
                    round(cluster.weighted_cost, 2),
                    "|".join(station.name for station in cluster.stations),
                ]
            )


def plot_clusters_with_roads(
    clusters: Sequence[StopPointCluster],
    stations: Sequence[BaseStation],
    road_polylines: Sequence[Sequence[Tuple[float, float]]],
    nearest_road: Sequence[Dict[str, object]],
    output_path: str,
) -> None:
    """Render cluster centers, stations, roads, and snap-to-road lines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    cluster_colors = [
        "#d32f2f", "#1565c0", "#2e7d32", "#ef6c00",
        "#6a1b9a", "#00838f", "#c2185b", "#558b2f",
        "#4527a0", "#ad1457",
    ]

    cluster_of_station: Dict[str, int] = {}
    for cluster in clusters:
        for station in cluster.stations:
            cluster_of_station[station.name] = cluster.cluster_id

    fig, ax = plt.subplots(figsize=(16, 11))
    ax.set_facecolor("#f4f1e6")

    for polyline in road_polylines:
        xs = [p[0] for p in polyline]
        ys = [p[1] for p in polyline]
        ax.plot(xs, ys, color="#6f6559", linewidth=4.2, solid_capstyle="round", zorder=2)
        ax.plot(xs, ys, color="#d6c7ae", linewidth=2.6, solid_capstyle="round", zorder=3)

    priority_marker = {1: "^", 2: "o", 3: "s"}
    for station in stations:
        cluster_id = cluster_of_station.get(station.name, 0)
        color = cluster_colors[(cluster_id - 1) % len(cluster_colors)] if cluster_id else "#888888"
        ax.scatter(
            station.x, station.y,
            s=70, c=color, marker=priority_marker.get(station.priority, "o"),
            edgecolors="#222222", linewidths=0.8, zorder=5, alpha=0.92,
        )
        ax.annotate(
            station.name, (station.x, station.y),
            xytext=(5, 5), textcoords="offset points",
            fontsize=7, color="#1f2b1d", zorder=6,
        )

    lookup = {int(item["cluster_id"]): item for item in nearest_road}
    for cluster in clusters:
        color = cluster_colors[(cluster.cluster_id - 1) % len(cluster_colors)]
        cx, cy = cluster.center_x, cluster.center_y
        item = lookup.get(cluster.cluster_id)

        if item is not None:
            rx, ry = float(item["road_x"]), float(item["road_y"])
            ax.plot(
                [cx, rx], [cy, ry],
                color=color, linestyle="--", linewidth=2.0,
                alpha=0.85, zorder=7,
            )
            ax.scatter(
                rx, ry, s=170, marker="X",
                facecolors=color, edgecolors="white", linewidths=1.8, zorder=9,
            )
            mid_x = (cx + rx) / 2.0
            mid_y = (cy + ry) / 2.0
            ax.annotate(
                "{0:.0f} m".format(float(item["distance"])),
                (mid_x, mid_y),
                fontsize=8, fontweight="bold", color=color,
                ha="center", va="center", zorder=10,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                          edgecolor=color, alpha=0.9, linewidth=1.0),
            )

        ax.scatter(
            cx, cy, s=360, marker="*",
            facecolors=color, edgecolors="#1a1a1a", linewidths=1.8, zorder=10,
        )
        ax.annotate(
            "T{0}".format(cluster.cluster_id),
            (cx, cy),
            xytext=(10, 10), textcoords="offset points",
            fontsize=12, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=color,
                      edgecolor="#1a1a1a", linewidth=1.0),
            zorder=11,
        )

    legend_elements = [
        Line2D([0], [0], color="#6f6559", linewidth=4, label="Road (edge)"),
        Line2D([0], [0], color="#d6c7ae", linewidth=2.5, label="Road (surface)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#888888",
               markeredgecolor="#222222", markersize=9, label="Priority 1 station"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#888888",
               markeredgecolor="#222222", markersize=9, label="Priority 2 station"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#888888",
               markeredgecolor="#222222", markersize=9, label="Priority 3 station"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#d32f2f",
               markeredgecolor="#1a1a1a", markersize=16, label="Cluster center"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#d32f2f",
               markeredgecolor="white", markersize=12, label="Nearest point on road"),
        Line2D([0], [0], color="#888888", linestyle="--", linewidth=2,
               label="Center - Road snap"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=9, framealpha=0.92)

    ax.set_xlim(0, MAP_WIDTH)
    ax.set_ylim(0, MAP_HEIGHT)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(
        "K-Means cluster centers and their nearest road access points  "
        "(k={0}, {1} stations)".format(len(clusters), len(stations)),
        fontsize=13, fontweight="bold",
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def print_clusters(
    clusters: Sequence[StopPointCluster],
    priority_distance_weights: Dict[int, float],
    nearest_road: Sequence[Dict[str, object]] = (),
) -> None:
    lookup = {int(item["cluster_id"]): item for item in nearest_road}
    print("Priority distance weights:", priority_distance_weights)
    for cluster in clusters:
        print("")
        print(
            "Stop #{0}: center=({1:.2f}, {2:.2f}), representative={3}, stations={4}, weighted_cost={5:.2f}".format(
                cluster.cluster_id,
                cluster.center_x,
                cluster.center_y,
                cluster.representative_station.name,
                len(cluster.stations),
                cluster.weighted_cost,
            )
        )
        item = lookup.get(cluster.cluster_id)
        if item is not None:
            print(
                "  Nearest road : ({0:.2f}, {1:.2f})  distance={2:.2f} m  road#{3} seg#{4}".format(
                    float(item["road_x"]),
                    float(item["road_y"]),
                    float(item["distance"]),
                    int(item["road_index"]),
                    int(item["segment_index"]),
                )
            )
        print(
            "  Members: {0}".format(
                ", ".join(
                    "{0}(P{1})".format(station.name, station.priority) for station in cluster.stations
                )
            )
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Find inspection vehicle stop points with a priority-aware KMeans algorithm."
    )
    parser.add_argument("--k", type=int, default=6, help="number of stop points to generate")
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="random seed used by kmeans++ style initialization",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=100,
        help="maximum number of KMeans iterations",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-3,
        help="stop iterating when the max center shift is below this value",
    )
    parser.add_argument(
        "--priority-weights",
        default="",
        help=(
            "distance multipliers by priority (overrides defaults from "
            "priority_kmeans.DEFAULT_PRIORITY_DISTANCE_WEIGHTS). "
            "Convention: higher weight = more important. "
            "Example: 1:2.0,2:1.0,3:0.5"
        ),
    )
    parser.add_argument(
        "--input-csv",
        help="optional csv file with columns name,x,y,priority; defaults to the base stations from uav_map.py",
    )
    parser.add_argument(
        "--output-csv",
        help="optional csv file path for exporting the computed stop points",
    )
    parser.add_argument(
        "--output-plot",
        default="kmeans_stop_points.png",
        help="output path for the cluster-centers + nearest-road-points figure",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="disable figure generation (plot is on by default)",
    )
    parser.add_argument(
        "--road-steps",
        type=int,
        default=20,
        help="interpolation steps per road segment (higher = smoother roads)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    priority_distance_weights = parse_priority_weights(args.priority_weights)
    stations = load_stations_from_csv(args.input_csv) if args.input_csv else clone_stations(DEFAULT_STATIONS)
    clusters = run_priority_kmeans(
        stations=stations,
        k=args.k,
        priority_distance_weights=priority_distance_weights,
        max_iterations=args.max_iter,
        tolerance=args.tolerance,
        seed=args.seed,
    )

    road_polylines = build_road_polylines(steps_per_segment=args.road_steps)
    nearest_road = compute_nearest_road_points(clusters, road_polylines)

    print_clusters(clusters, priority_distance_weights, nearest_road)

    if args.output_csv:
        write_results_to_csv(args.output_csv, clusters, nearest_road)
        print("")
        print("Results exported to:", args.output_csv)

    if not args.no_plot:
        plot_clusters_with_roads(
            clusters=clusters,
            stations=stations,
            road_polylines=road_polylines,
            nearest_road=nearest_road,
            output_path=args.output_plot,
        )
        print("")
        print("Cluster figure saved to:", args.output_plot)


if __name__ == "__main__":
    main()
