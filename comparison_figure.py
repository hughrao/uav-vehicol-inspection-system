"""Generate a three-scenario comparison figure for RL-based UAV inspection simulation.

Subplot 1 (top)    — Baseline:  low P_min (all stations), high K (many stop points), full route.
Subplot 2 (middle) — Congestion: medium P_min, medium K, reduced stations & stops.
Subplot 3 (bottom) — Severe weather: high P_min (priority-1 only), K=3, short route.
"""

import math
import os
import sys
from typing import Dict, List, Tuple

# Ensure local imports work from this directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np

from road_network import (
    ROAD_NODES, ROAD_PATHS,
    build_road_polylines, nearest_point_on_roads,
)
from station_data import DEFAULT_STATIONS, clone_stations, BaseStation
from priority_kmeans import (
    DEFAULT_PRIORITY_DISTANCE_WEIGHTS,
    run_priority_kmedoids, StopPointCluster,
)
from aco_route import build_road_graph, compute_route_data, aco_solve

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAP_WIDTH = 36000
MAP_HEIGHT = 24000
START_NODE = "A0"
ALTITUDE_MIN = 80
ALTITUDE_MAX = 2280

# Terrain colour stops — same as uav_map.py
TERRAIN_STOPS = [
    (80,   (88, 144, 196)),
    (260,  (113, 172, 118)),
    (560,  (154, 188, 104)),
    (950,  (197, 181, 109)),
    (1350, (182, 151, 95)),
    (1750, (141, 112, 78)),
    (2280, (223, 216, 207)),
]

CLUSTER_PALETTE = [
    "#d32f2f", "#1565c0", "#2e7d32", "#ef6c00",
    "#6a1b9a", "#00838f", "#c2185b", "#558b2f",
    "#4527a0", "#ad1457",
]


# ---------------------------------------------------------------------------
# Terrain generation — same algorithm as uav_map.py
# ---------------------------------------------------------------------------
def sample_height(x: float, y: float) -> float:
    nx = x / MAP_WIDTH
    ny = y / MAP_HEIGHT
    basin = -0.52 * math.exp(-(((nx - 0.13) ** 2) / 0.010 + ((ny - 0.57) ** 2) / 0.028))
    plateau = 0.22 * math.sin(nx * math.pi * 1.9 - 0.7) + 0.18 * math.cos(ny * math.pi * 2.5 + 0.45)
    ridge_main = 0.42 * math.exp(-(((nx - 0.69) ** 2) / 0.018 + ((ny - 0.34) ** 2) / 0.024))
    ridge_east = 0.50 * math.exp(-(((nx - 0.83) ** 2) / 0.012 + ((ny - 0.74) ** 2) / 0.025))
    ridge_north = 0.34 * math.exp(-(((nx - 0.46) ** 2) / 0.016 + ((ny - 0.15) ** 2) / 0.019))
    ridge_south = 0.28 * math.exp(-(((nx - 0.36) ** 2) / 0.022 + ((ny - 0.81) ** 2) / 0.032))
    long_wave = 0.14 * math.sin((nx * 1.35 + ny * 0.85) * math.pi * 2.6)
    micro = (
        0.08 * math.sin(nx * math.pi * 12.5 + ny * math.pi * 6.4)
        + 0.05 * math.cos(nx * math.pi * 18.0 - ny * math.pi * 11.0)
        + 0.03 * math.sin((nx * 0.6 + ny * 1.1) * math.pi * 28.0)
    )
    value = basin + plateau + ridge_main + ridge_east + ridge_north + ridge_south + long_wave + micro
    return max(-1.0, min(1.0, value))


def elevation_to_altitude(elevation: float) -> float:
    normalized = (elevation + 1.0) * 0.5
    return ALTITUDE_MIN + normalized * (ALTITUDE_MAX - ALTITUDE_MIN)


def terrain_rgb(elevation: float) -> Tuple[int, int, int]:
    altitude = elevation_to_altitude(elevation)
    for i in range(len(TERRAIN_STOPS) - 1):
        alt0, color0 = TERRAIN_STOPS[i]
        alt1, color1 = TERRAIN_STOPS[i + 1]
        if altitude <= alt1:
            ratio = (altitude - alt0) / (alt1 - alt0)
            return (
                int(color0[0] + (color1[0] - color0[0]) * ratio),
                int(color0[1] + (color1[1] - color0[1]) * ratio),
                int(color0[2] + (color1[2] - color0[2]) * ratio),
            )
    return TERRAIN_STOPS[-1][1]


def generate_terrain_image(resolution: int = 200) -> np.ndarray:
    """Generate a terrain RGB image of (resolution_h, resolution_w, 3)."""
    h = int(MAP_HEIGHT / MAP_WIDTH * resolution)
    w = resolution
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for iy in range(h):
        wy = MAP_HEIGHT - (iy + 0.5) / h * MAP_HEIGHT  # flip Y for imshow
        for ix in range(w):
            wx = (ix + 0.5) / w * MAP_WIDTH
            r, g, b = terrain_rgb(sample_height(wx, wy))
            img[iy, ix] = [r, g, b]
    return img


# ---------------------------------------------------------------------------
# Road-network geometry for matplotlib
# ---------------------------------------------------------------------------
def get_road_segments():
    """Return road segments as list of (x1, y1, x2, y2)."""
    segments = []
    for path in ROAD_PATHS:
        for i in range(len(path) - 1):
            a, b = path[i], path[i + 1]
            ax, ay = ROAD_NODES[a]
            bx, by = ROAD_NODES[b]
            segments.append((ax, ay, bx, by))
    return segments


# ---------------------------------------------------------------------------
# Scenario-specific data preparation
# ---------------------------------------------------------------------------
def filter_stations(stations: List[BaseStation], p_min: int) -> List[BaseStation]:
    """Keep stations with priority >= p_min (lower number = higher priority)."""
    return [s for s in stations if s.priority <= p_min]


def prepare_scenario(stations: List[BaseStation], k: int, seed: int = 7):
    """Run K-Medoids + ACO for one scenario. Returns (clusters, route, distance, nodes, labels)."""
    weights = dict(DEFAULT_PRIORITY_DISTANCE_WEIGHTS)
    candidate_names = list(ROAD_NODES.keys())
    candidate_points = [ROAD_NODES[n] for n in candidate_names]

    clusters = run_priority_kmedoids(
        stations=stations,
        k=k,
        candidates=candidate_points,
        candidate_names=candidate_names,
        priority_distance_weights=weights,
        max_iterations=100,
        seed=seed,
    )

    # Build node list: start + medoids
    node_names = [START_NODE]
    node_labels = [START_NODE]
    for c in clusters:
        name = c.medoid_name
        if name is None or name not in ROAD_NODES:
            continue
        node_names.append(name)
        node_labels.append("T{0}".format(c.cluster_id))

    graph = build_road_graph()
    dist_matrix, path_matrix = compute_route_data(graph, node_names)

    route_indices, distance = aco_solve(
        dist_matrix,
        n_ants=30, n_iterations=300,
        alpha=1.0, beta=2.0,
        evaporation_rate=0.1, q=100.0,
        seed=42,
    )

    return clusters, route_indices, distance, node_names, node_labels, path_matrix


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def draw_terrain(ax, terrain_img):
    ax.imshow(terrain_img, extent=[0, MAP_WIDTH, 0, MAP_HEIGHT],
              aspect="equal", zorder=0)


def draw_roads(ax, road_segments, color="#9b9682", lw=0.8, alpha=0.7, zorder=2):
    for (ax_x, ay, bx, by) in road_segments:
        ax.plot([ax_x, bx], [ay, by], color=color, linewidth=lw,
                alpha=alpha, solid_capstyle="round", zorder=zorder)


def draw_stations(ax, stations: List[BaseStation], marker_size: int = 36):
    """Draw stations: triangle=priority-1 (red), circle=priority-2 (blue), square=priority-3 (green)."""
    color_map = {1: "#e4572e", 2: "#2e86ab", 3: "#5b8c3d"}
    for s in stations:
        color = color_map[s.priority]
        if s.priority == 1:
            ax.scatter(s.x, s.y, s=marker_size, marker="^", facecolors=color,
                       edgecolors="#1a1a1a", linewidths=0.6, zorder=6)
        elif s.priority == 2:
            ax.scatter(s.x, s.y, s=marker_size, marker="o", facecolors=color,
                       edgecolors="#1a1a1a", linewidths=0.6, zorder=6)
        else:
            ax.scatter(s.x, s.y, s=marker_size, marker="s", facecolors=color,
                       edgecolors="#1a1a1a", linewidths=0.6, zorder=6)


def draw_stop_points(ax, clusters: List[StopPointCluster], size: int = 220):
    for idx, c in enumerate(clusters):
        color = CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)]
        ax.scatter(c.center_x, c.center_y, s=size, marker="*",
                   facecolors=color, edgecolors="#1a1a1a",
                   linewidths=1.2, zorder=10)
        ax.annotate(
            "T{0}".format(c.cluster_id),
            (c.center_x, c.center_y),
            xytext=(9, 9), textcoords="offset points",
            fontsize=8, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.2", facecolor=color,
                      edgecolor="#1a1a1a", linewidth=0.7),
            zorder=11,
        )


def draw_route(ax, node_names, route_indices, path_matrix,
               route_color="#d32f2f", lw=3.5, alpha=0.90, zorder=8):
    """Draw the ACO route path with direction arrows."""
    traversed = set()
    for k in range(len(route_indices) - 1):
        i = route_indices[k]
        j = route_indices[k + 1]
        path = path_matrix[i][j]
        for p in range(len(path) - 1):
            a, b = path[p], path[p + 1]
            key = (a, b) if a < b else (b, a)
            traversed.add(key)

    for a, b in traversed:
        ax.plot(
            [ROAD_NODES[a][0], ROAD_NODES[b][0]],
            [ROAD_NODES[a][1], ROAD_NODES[b][1]],
            color=route_color, linewidth=lw, solid_capstyle="round",
            zorder=zorder, alpha=alpha,
        )

    # Direction arrows at midpoints
    for k in range(len(route_indices) - 1):
        i = route_indices[k]
        j = route_indices[k + 1]
        path = path_matrix[i][j]
        if len(path) >= 2:
            mid = len(path) // 2
            mx, my = ROAD_NODES[path[mid]]
            nx, ny = ROAD_NODES[path[min(mid + 1, len(path) - 1)]]
            dx, dy = nx - mx, ny - my
            d = math.hypot(dx, dy)
            if d > 0:
                ax.annotate(
                    "", xy=(mx + dx / d * 600, my + dy / d * 600),
                    xytext=(mx - dx / d * 600, my - dy / d * 600),
                    arrowprops=dict(arrowstyle="->", color=route_color,
                                    lw=2.0, alpha=alpha),
                    zorder=12,
                )


def draw_start_point(ax, node_name: str, zorder=10):
    x, y = ROAD_NODES[node_name]
    ax.scatter(x, y, s=300, marker="s", facecolors="#ff9800",
               edgecolors="#1a1a1a", linewidths=2.0, zorder=zorder)
    ax.annotate(
        "START", (x, y),
        xytext=(0, -20), textcoords="offset points",
        fontsize=9, fontweight="bold", color="#e65100",
        ha="center", zorder=zorder + 1,
    )


def add_legend(ax, scenario_type: str):
    """Add a compact legend for the subplot."""
    if scenario_type == "baseline":
        handles = [
            Line2D([0], [0], marker="^", color="w", markerfacecolor="#e4572e",
                   markeredgecolor="#1a1a1a", markersize=9, label="Priority 1"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#2e86ab",
                   markeredgecolor="#1a1a1a", markersize=9, label="Priority 2"),
            Line2D([0], [0], marker="s", color="w", markerfacecolor="#5b8c3d",
                   markeredgecolor="#1a1a1a", markersize=9, label="Priority 3"),
            Line2D([0], [0], marker="*", color="w", markerfacecolor="#888888",
                   markeredgecolor="#1a1a1a", markersize=13, label="Stop point"),
            Line2D([0], [0], marker="s", color="w", markerfacecolor="#ff9800",
                   markeredgecolor="#1a1a1a", markersize=11, label="Start"),
        ]
    elif scenario_type == "congestion":
        handles = [
            Line2D([0], [0], marker="^", color="w", markerfacecolor="#e4572e",
                   markeredgecolor="#1a1a1a", markersize=9, label="Priority 1"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#2e86ab",
                   markeredgecolor="#1a1a1a", markersize=9, label="Priority 2"),
            Line2D([0], [0], marker="*", color="w", markerfacecolor="#888888",
                   markeredgecolor="#1a1a1a", markersize=13, label="Stop point"),
            Line2D([0], [0], marker="s", color="w", markerfacecolor="#ff9800",
                   markeredgecolor="#1a1a1a", markersize=11, label="Start"),
        ]
    else:  # severe
        handles = [
            Line2D([0], [0], marker="^", color="w", markerfacecolor="#e4572e",
                   markeredgecolor="#cc0000", markersize=11,
                   markeredgewidth=1.8, label="High-priority station"),
            Line2D([0], [0], marker="*", color="w", markerfacecolor="#d32f2f",
                   markeredgecolor="#1a1a1a", markersize=14, label="Stop point"),
            Line2D([0], [0], marker="s", color="w", markerfacecolor="#ff9800",
                   markeredgecolor="#1a1a1a", markersize=11, label="Start"),
        ]
    handles.append(Line2D([0], [0], color="#d32f2f", linewidth=3.0, label="Route"))
    ax.legend(handles=handles, loc="upper right", fontsize=7,
              framealpha=0.85, edgecolor="#aaaaaa", ncol=2)


# ---------------------------------------------------------------------------
# Main figure
# ---------------------------------------------------------------------------
def main():
    all_stations = clone_stations(DEFAULT_STATIONS)
    terrain_img = generate_terrain_image(resolution=240)
    road_segments = get_road_segments()

    # ---- Prepare three scenarios ----
    # 1) Baseline: P_min=3 (all 50 stations), K=8
    stations_bl = filter_stations(all_stations, p_min=3)
    clusters_bl, route_bl, dist_bl, nodes_bl, labels_bl, paths_bl = prepare_scenario(
        stations_bl, k=8, seed=7,
    )

    # 2) Congestion: P_min=2 (priority 1+2, ~30 stations), K=5
    stations_cg = filter_stations(all_stations, p_min=2)
    clusters_cg, route_cg, dist_cg, nodes_cg, labels_cg, paths_cg = prepare_scenario(
        stations_cg, k=5, seed=12,
    )

    # 3) Severe weather: P_min=1 (priority 1 only, ~12 stations), K=3
    stations_sw = filter_stations(all_stations, p_min=1)
    clusters_sw, route_sw, dist_sw, nodes_sw, labels_sw, paths_sw = prepare_scenario(
        stations_sw, k=3, seed=19,
    )

    # ---- Create figure ----
    fig, axes = plt.subplots(3, 1, figsize=(14, 30))
    fig.patch.set_facecolor("#fafaf7")

    scenarios = [
        (axes[0], "Baseline  (低P_min / 高K)", stations_bl, clusters_bl,
         route_bl, dist_bl, nodes_bl, paths_bl, "baseline"),
        (axes[1], "Congestion  (中P_min / 中K)", stations_cg, clusters_cg,
         route_cg, dist_cg, nodes_cg, paths_cg, "congestion"),
        (axes[2], "Severe Weather  (高P_min / 极低K)", stations_sw, clusters_sw,
         route_sw, dist_sw, nodes_sw, paths_sw, "severe"),
    ]

    for ax, title, stations, clusters, route, dist, nodes, paths, stype in scenarios:
        ax.set_facecolor("#f4f1e6")

        draw_terrain(ax, terrain_img)
        draw_roads(ax, road_segments)
        draw_stations(ax, stations)
        draw_stop_points(ax, clusters)
        draw_start_point(ax, START_NODE)
        draw_route(ax, nodes, route, paths)
        add_legend(ax, stype)

        ax.set_xlim(0, MAP_WIDTH)
        ax.set_ylim(0, MAP_HEIGHT)
        ax.set_aspect("equal")
        ax.grid(True, linestyle=":", alpha=0.3, color="#888888")
        ax.tick_params(labelsize=8)

        # Scenario title + key metrics
        ax.set_title(
            "{0}  |  Stations: {1}  |  Stop points: {2}  |  Route: {3:.0f} m".format(
                title, len(stations), len(clusters), dist,
            ),
            fontsize=12, fontweight="bold", color="#1a1a1a",
            pad=10,
        )

    # Axis labels for the bottom-most subplot only
    axes[2].set_xlabel("X (m)", fontsize=10, labelpad=8)
    for ax in axes:
        ax.set_ylabel("Y (m)", fontsize=10, labelpad=8)

    fig.suptitle(
        "UAV Inspection — Comparison of Three Operation Scenarios",
        fontsize=16, fontweight="bold", y=0.992, color="#222222",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.99])

    output_path = os.path.join(os.path.dirname(__file__), "comparison_figure.png")
    fig.savefig(output_path, dpi=200, bbox_inches="tight",
                facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    print("Figure saved to:", output_path)


if __name__ == "__main__":
    main()
