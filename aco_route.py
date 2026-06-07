"""ACO (Ant Colony Optimization) for vehicle route planning on road network.

Starts from a left-edge road node, visits all K-Medoids stop points
via the road network, and returns to start. All travel is on roads.
"""

import argparse
import heapq
import math
import random
from typing import Dict, List, Sequence, Tuple

from priority_kmeans import (
    DEFAULT_PRIORITY_DISTANCE_WEIGHTS,
    run_priority_kmedoids,
)
from road_network import ROAD_NODES, ROAD_PATHS, build_road_polylines
from station_data import DEFAULT_STATIONS, clone_stations


MAP_WIDTH = 36000
MAP_HEIGHT = 24000
START_NODE = "A0"  # left-edge road node: (0, 11000)

Point = Tuple[float, float]
RoadGraph = Dict[str, List[Tuple[str, float]]]


def build_road_graph() -> RoadGraph:
    """Build undirected adjacency list from ROAD_NODES and ROAD_PATHS."""
    graph: RoadGraph = {name: [] for name in ROAD_NODES}
    for path in ROAD_PATHS:
        for i in range(len(path) - 1):
            a, b = path[i], path[i + 1]
            ax, ay = ROAD_NODES[a]
            bx, by = ROAD_NODES[b]
            d = math.hypot(bx - ax, by - ay)
            graph[a].append((b, d))
            graph[b].append((a, d))
    return graph


def dijkstra(
    graph: RoadGraph,
    src: str,
) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    """Single-source shortest paths on road graph.

    Returns (dist, prev_chain) where dist[node] = shortest distance from src
    and prev_chain[node] = full node path from src to node.
    """
    dist: Dict[str, float] = {n: float("inf") for n in graph}
    prev: Dict[str, str] = {}
    dist[src] = 0.0
    pq = [(0.0, src)]

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in graph[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))

    # Reconstruct paths
    paths: Dict[str, List[str]] = {}
    for target in graph:
        if dist[target] == float("inf"):
            paths[target] = []
            continue
        node = target
        chain = [node]
        while node in prev:
            node = prev[node]
            chain.append(node)
        chain.reverse()
        paths[target] = chain

    return dist, paths


def compute_route_data(
    graph: RoadGraph,
    node_names: List[str],
) -> Tuple[List[List[float]], List[List[List[str]]]]:
    """Compute all-pairs shortest distances and paths between given nodes.

    Returns (dist_matrix, path_matrix) where:
      dist_matrix[i][j] = road-network distance from node_names[i] to node_names[j]
      path_matrix[i][j] = list of road node names on the shortest path from i to j
    """
    n = len(node_names)
    dist_matrix: List[List[float]] = [[0.0] * n for _ in range(n)]
    path_matrix: List[List[List[str]]] = [[[] for _ in range(n)] for _ in range(n)]

    all_dists: Dict[str, Dict[str, float]] = {}
    all_paths: Dict[str, Dict[str, List[str]]] = {}

    for name in node_names:
        d, p = dijkstra(graph, name)
        all_dists[name] = d
        all_paths[name] = p

    for i, ni in enumerate(node_names):
        for j, nj in enumerate(node_names):
            dist_matrix[i][j] = all_dists[ni][nj]
            path_matrix[i][j] = all_paths[ni][nj]

    return dist_matrix, path_matrix


def aco_solve(
    dist_matrix: List[List[float]],
    n_ants: int = 30,
    n_iterations: int = 300,
    alpha: float = 1.0,
    beta: float = 2.0,
    evaporation_rate: float = 0.1,
    q: float = 100.0,
    seed: int = 42,
) -> Tuple[List[int], float]:
    """Solve TSP via Ant Colony Optimization on road-network distances.

    Returns (best_route, best_distance). Route starts and ends at index 0.
    """
    n = len(dist_matrix)
    if n < 2:
        return [0, 0], 0.0

    rng = random.Random(seed)
    max_dist = max(max(row) for row in dist_matrix)
    tau0 = 1.0 / (n * max(max_dist, 1.0))
    pheromone = [[tau0 for _ in range(n)] for _ in range(n)]

    best_route: List[int] = []
    best_distance = float("inf")

    for _ in range(n_iterations):
        all_routes: List[List[int]] = []
        all_dists: List[float] = []

        for _ in range(n_ants):
            visited = [False] * n
            current = 0
            visited[0] = True
            route = [0]
            total = 0.0

            while len(route) < n:
                unvisited = [j for j in range(n) if not visited[j]]
                probs: List[float] = []
                denom = 0.0
                for j in unvisited:
                    tau = pheromone[current][j] ** alpha
                    eta = (1.0 / max(dist_matrix[current][j], 1e-9)) ** beta
                    val = tau * eta
                    probs.append(val)
                    denom += val

                if denom <= 0:
                    nxt = min(unvisited, key=lambda j: dist_matrix[current][j])
                else:
                    threshold = rng.random()
                    cum = 0.0
                    nxt = unvisited[-1]
                    for idx, j in enumerate(unvisited):
                        cum += probs[idx] / denom
                        if cum >= threshold:
                            nxt = j
                            break

                total += dist_matrix[current][nxt]
                current = nxt
                visited[current] = True
                route.append(current)

            total += dist_matrix[current][0]
            route.append(0)

            all_routes.append(route)
            all_dists.append(total)

            if total < best_distance:
                best_distance = total
                best_route = route

        for i in range(n):
            for j in range(n):
                pheromone[i][j] *= (1.0 - evaporation_rate)

        for route, d in zip(all_routes, all_dists):
            if d <= 0:
                continue
            deposit = q / d
            for k in range(len(route) - 1):
                i, j = route[k], route[k + 1]
                pheromone[i][j] += deposit
                pheromone[j][i] += deposit

    return best_route, best_distance


CLUSTER_PALETTE = [
    "#d32f2f", "#1565c0", "#2e7d32", "#ef6c00",
    "#6a1b9a", "#00838f", "#c2185b", "#558b2f",
    "#4527a0", "#ad1457",
]


def plot_aco_route(
    node_names: List[str],
    node_labels: List[str],
    route_indices: List[int],
    path_matrix: List[List[List[str]]],
    total_distance: float,
    n_iterations: int,
    output_path: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    road_polylines = build_road_polylines(steps_per_segment=20)

    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_facecolor("#f4f1e6")

    # Draw road network (background)
    for polyline in road_polylines:
        xs = [p[0] for p in polyline]
        ys = [p[1] for p in polyline]
        ax.plot(xs, ys, color="#b8b0a0", linewidth=1.6, solid_capstyle="round", zorder=1)

    # Collect all road segments traversed by the route
    traversed_segments: set = set()
    for k in range(len(route_indices) - 1):
        i = route_indices[k]
        j = route_indices[k + 1]
        path = path_matrix[i][j]
        for p in range(len(path) - 1):
            a, b = path[p], path[p + 1]
            key = (a, b) if a < b else (b, a)
            traversed_segments.add(key)

    # Draw traversed road segments highlighted
    for a, b in traversed_segments:
        ax.plot(
            [ROAD_NODES[a][0], ROAD_NODES[b][0]],
            [ROAD_NODES[a][1], ROAD_NODES[b][1]],
            color="#d32f2f", linewidth=4.8, solid_capstyle="round", zorder=4, alpha=0.92,
        )

    # Draw direction arrows along route at segment midpoints
    for k in range(len(route_indices) - 1):
        i = route_indices[k]
        j = route_indices[k + 1]
        path = path_matrix[i][j]
        if len(path) >= 2:
            mid = len(path) // 2
            ax_p, ay_p = ROAD_NODES[path[mid]]
            bx_p, by_p = ROAD_NODES[path[min(mid + 1, len(path) - 1)]]
            dx = bx_p - ax_p
            dy = by_p - ay_p
            d = math.hypot(dx, dy)
            if d > 0:
                ax.annotate(
                    "", xy=(ax_p + dx * 0.35 / d * 500, ay_p + dy * 0.35 / d * 500),
                    xytext=(ax_p - dx * 0.35 / d * 500, ay_p - dy * 0.35 / d * 500),
                    arrowprops=dict(arrowstyle="->", color="#8b0000", lw=2.6, alpha=0.92),
                    zorder=8,
                )

    # Draw stop points and start
    for idx, name in enumerate(node_names):
        px, py = ROAD_NODES[name]
        if idx == 0:
            ax.scatter(px, py, s=420, marker="s", facecolors="#ff9800",
                       edgecolors="#1a1a1a", linewidths=2.2, zorder=10)
            ax.annotate(node_labels[idx], (px, py),
                        xytext=(0, -18), textcoords="offset points",
                        fontsize=11, fontweight="bold", color="#e65100",
                        ha="center", zorder=11)
        else:
            color = CLUSTER_PALETTE[(idx - 1) % len(CLUSTER_PALETTE)]
            ax.scatter(px, py, s=360, marker="*", facecolors=color,
                       edgecolors="#1a1a1a", linewidths=1.8, zorder=10)
            ax.annotate(node_labels[idx], (px, py),
                        xytext=(10, 10), textcoords="offset points",
                        fontsize=10.5, fontweight="bold", color="white",
                        bbox=dict(boxstyle="round,pad=0.25", facecolor=color,
                                  edgecolor="#1a1a1a", linewidth=0.9),
                        zorder=11)

    # Step numbers
    for step, idx in enumerate(route_indices[:-1]):
        px, py = ROAD_NODES[node_names[idx]]
        off = 14 if idx == 0 else -14
        ax.annotate(str(step + 1), (px, py),
                    xytext=(off, off), textcoords="offset points",
                    fontsize=7.5, fontweight="bold", color="#d32f2f",
                    bbox=dict(boxstyle="circle,pad=0.15", facecolor="white",
                              edgecolor="#d32f2f", linewidth=1.0),
                    zorder=12)

    ax.set_xlim(0, MAP_WIDTH)
    ax.set_ylim(0, MAP_HEIGHT)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(
        "ACO Vehicle Route Planning (road network)  |  "
        "Total distance: {0:.0f} m  |  {1} stop points  |  {2} iterations".format(
            total_distance, len(node_names) - 1, n_iterations
        ),
        fontsize=12, fontweight="bold",
    )

    legend_elements = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#ff9800",
               markeredgecolor="#1a1a1a", markersize=13, markeredgewidth=2.2,
               label="Start point ({0})".format(node_labels[0])),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#888888",
               markeredgecolor="#1a1a1a", markersize=15,
               label="Stop point (medoid)"),
        Line2D([0], [0], color="#d32f2f", linewidth=4.5,
               label="ACO route (road path)"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=9, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def parse_arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ACO vehicle route planning on road network over K-Medoids stops."
    )
    p.add_argument("--k", type=int, default=6, help="number of K-Medoids clusters")
    p.add_argument("--seed", type=int, default=7, help="random seed for K-Medoids")
    p.add_argument("--max-iter", type=int, default=100, help="max K-Medoids iterations")
    p.add_argument("--start", default=START_NODE, help="start road node name")
    p.add_argument("--ants", type=int, default=30, help="number of ants")
    p.add_argument("--aco-iter", type=int, default=300, help="ACO iterations")
    p.add_argument("--alpha", type=float, default=1.0, help="pheromone weight")
    p.add_argument("--beta", type=float, default=2.0, help="heuristic weight")
    p.add_argument("--evap", type=float, default=0.1, help="evaporation rate")
    p.add_argument("--aco-seed", type=int, default=42, help="random seed for ACO")
    p.add_argument("--output", default="aco_route.png", help="output figure path")
    return p.parse_args()


def main() -> None:
    args = parse_arguments()

    if args.start not in ROAD_NODES:
        print("ERROR: start node '{0}' not in ROAD_NODES".format(args.start))
        print("Available nodes at x=0:", [n for n, c in ROAD_NODES.items() if c[0] == 0])
        return

    stations = clone_stations(DEFAULT_STATIONS)
    weights = dict(DEFAULT_PRIORITY_DISTANCE_WEIGHTS)

    candidate_names = list(ROAD_NODES.keys())
    candidate_points = [ROAD_NODES[name] for name in candidate_names]

    clusters = run_priority_kmedoids(
        stations=stations,
        k=args.k,
        candidates=candidate_points,
        candidate_names=candidate_names,
        priority_distance_weights=weights,
        max_iterations=args.max_iter,
        seed=args.seed,
    )

    # Build list of road node names: [start, medoid1, medoid2, ...]
    node_names: List[str] = [args.start]
    node_labels: List[str] = ["START @" + args.start]

    for c in clusters:
        name = c.medoid_name
        if name is None or name not in ROAD_NODES:
            print("WARNING: medoid T{0} has no valid road node, skipping".format(c.cluster_id))
            continue
        node_names.append(name)
        node_labels.append("T{0} @{1}".format(c.cluster_id, name))

    print("Nodes to visit ({0} medoids + start):".format(len(clusters)))
    for label, name in zip(node_labels, node_names):
        x, y = ROAD_NODES[name]
        print("  {0}: {1} ({2:.0f}, {3:.0f})".format(label, name, x, y))
    print("")

    # Build road graph and compute all-pairs shortest paths among our nodes
    graph = build_road_graph()
    dist_matrix, path_matrix = compute_route_data(graph, node_names)

    route_indices, distance = aco_solve(
        dist_matrix,
        n_ants=args.ants,
        n_iterations=args.aco_iter,
        alpha=args.alpha,
        beta=args.beta,
        evaporation_rate=args.evap,
        seed=args.aco_seed,
    )

    print("Best route found ({0} ants x {1} iterations):".format(args.ants, args.aco_iter))
    route_str = " -> ".join(node_labels[i] for i in route_indices)
    print("  " + route_str)
    print("  Total road-network distance: {0:.0f} m".format(distance))

    plot_aco_route(
        node_names=node_names,
        node_labels=node_labels,
        route_indices=route_indices,
        path_matrix=path_matrix,
        total_distance=distance,
        n_iterations=args.aco_iter,
        output_path=args.output,
    )
    print("")
    print("ACO route figure saved to:", args.output)


if __name__ == "__main__":
    main()
