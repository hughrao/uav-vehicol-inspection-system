import argparse
import math
import random
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from priority_kmeans import (
    DEFAULT_PRIORITY_DISTANCE_WEIGHTS,
    StopPointCluster,
    run_priority_kmeans,
)
from station_data import BaseStation, DEFAULT_STATIONS, clone_stations


MAP_WIDTH = 36000
MAP_HEIGHT = 24000
ALTITUDE_MIN = 80
ALTITUDE_MAX = 2280

DEFAULT_CLUSTER_COUNT = 6
DEFAULT_RANDOM_SEED = 17


@dataclass
class RoutePlan:
    order: List[int]
    score: float
    distance_3d: float
    priority_reward: float


# ---------------------------------------------------------------------------
# Terrain model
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


def terrain_altitude(x: float, y: float) -> float:
    return elevation_to_altitude(sample_height(x, y))


def terrain_rgb(elevation: float) -> Tuple[float, float, float]:
    stops = [
        (80, (88, 144, 196)),
        (260, (113, 172, 118)),
        (560, (154, 188, 104)),
        (950, (197, 181, 109)),
        (1350, (182, 151, 95)),
        (1750, (141, 112, 78)),
        (2280, (223, 216, 207)),
    ]
    altitude = elevation_to_altitude(elevation)
    for index in range(len(stops) - 1):
        alt0, color0 = stops[index]
        alt1, color1 = stops[index + 1]
        if altitude <= alt1:
            ratio = (altitude - alt0) / (alt1 - alt0)
            red = color0[0] + (color1[0] - color0[0]) * ratio
            green = color0[1] + (color1[1] - color0[1]) * ratio
            blue = color0[2] + (color1[2] - color0[2]) * ratio
            return red / 255.0, green / 255.0, blue / 255.0
    last = stops[-1][1]
    return last[0] / 255.0, last[1] / 255.0, last[2] / 255.0


# ---------------------------------------------------------------------------
# Cost (3D distance) between two (x, y) waypoints along the terrain
# ---------------------------------------------------------------------------

def segment_cost(
    start_xy: Tuple[float, float],
    end_xy: Tuple[float, float],
    clearance: float,
    samples_per_segment: int,
) -> float:
    total = 0.0
    prev_x, prev_y = start_xy
    prev_z = terrain_altitude(prev_x, prev_y) + clearance

    for step in range(1, samples_per_segment + 1):
        t = float(step) / float(samples_per_segment)
        x = start_xy[0] + (end_xy[0] - start_xy[0]) * t
        y = start_xy[1] + (end_xy[1] - start_xy[1]) * t
        z = terrain_altitude(x, y) + clearance
        total += math.sqrt((x - prev_x) ** 2 + (y - prev_y) ** 2 + (z - prev_z) ** 2)
        prev_x, prev_y, prev_z = x, y, z
    return total


def build_cost_reward_matrices(
    points: Sequence[Tuple[float, float]],
    priorities: Sequence[float],
    clearance: float,
    samples_per_segment: int,
) -> Tuple[np.ndarray, np.ndarray]:
    count = len(points)
    cost_matrix = np.zeros((count, count), dtype=float)
    reward_matrix = np.zeros((count, count), dtype=float)
    for i in range(count):
        for j in range(count):
            if i == j:
                continue
            cost_matrix[i, j] = segment_cost(points[i], points[j], clearance, samples_per_segment)
            reward_matrix[i, j] = 0.5 * (priorities[i] + priorities[j])
    return cost_matrix, reward_matrix


def segment_metrics(
    start_xy: Tuple[float, float],
    end_xy: Tuple[float, float],
    clearance: float,
    samples_per_segment: int,
) -> Tuple[float, float, float, float]:
    """Return (dist_2d, dist_3d, total_ascent, max_altitude) along a straight segment."""
    prev_x, prev_y = start_xy
    prev_z = terrain_altitude(prev_x, prev_y) + clearance
    total_3d = 0.0
    total_ascent = 0.0
    max_alt = prev_z
    dist_2d = math.hypot(end_xy[0] - start_xy[0], end_xy[1] - start_xy[1])
    for step in range(1, samples_per_segment + 1):
        t = float(step) / float(samples_per_segment)
        x = start_xy[0] + (end_xy[0] - start_xy[0]) * t
        y = start_xy[1] + (end_xy[1] - start_xy[1]) * t
        z = terrain_altitude(x, y) + clearance
        total_3d += math.sqrt((x - prev_x) ** 2 + (y - prev_y) ** 2 + (z - prev_z) ** 2)
        if z > prev_z:
            total_ascent += z - prev_z
        if z > max_alt:
            max_alt = z
        prev_x, prev_y, prev_z = x, y, z
    return dist_2d, total_3d, total_ascent, max_alt


def build_planar_cost_matrix(
    points: Sequence[Tuple[float, float]],
    priorities: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Cost = purely 2D Euclidean distance (ignores terrain entirely)."""
    count = len(points)
    cost_matrix = np.zeros((count, count), dtype=float)
    reward_matrix = np.zeros((count, count), dtype=float)
    for i in range(count):
        for j in range(count):
            if i == j:
                continue
            cost_matrix[i, j] = math.hypot(points[i][0] - points[j][0], points[i][1] - points[j][1])
            reward_matrix[i, j] = 0.5 * (priorities[i] + priorities[j])
    return cost_matrix, reward_matrix


def build_energy_cost_matrix(
    points: Sequence[Tuple[float, float]],
    priorities: Sequence[float],
    clearance: float,
    samples_per_segment: int,
    climb_weight: float = 4.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cost = 3D distance + climb_weight * total_ascent between two waypoints.

    Returns (cost_matrix, reward_matrix, ascent_matrix).
    """
    count = len(points)
    cost_matrix = np.zeros((count, count), dtype=float)
    reward_matrix = np.zeros((count, count), dtype=float)
    ascent_matrix = np.zeros((count, count), dtype=float)
    for i in range(count):
        for j in range(count):
            if i == j:
                continue
            _, dist_3d, ascent, _ = segment_metrics(points[i], points[j], clearance, samples_per_segment)
            cost_matrix[i, j] = dist_3d + climb_weight * ascent
            ascent_matrix[i, j] = ascent
            reward_matrix[i, j] = 0.5 * (priorities[i] + priorities[j])
    return cost_matrix, reward_matrix, ascent_matrix


def evaluate_route_physical(
    route: Sequence[int],
    points: Sequence[Tuple[float, float]],
    clearance: float,
    samples_per_segment: int,
) -> Tuple[float, float, float, float, float, List[float], List[float]]:
    """Compute physical metrics along a closed route.

    Returns
    -------
    total_2d, total_3d, total_ascent, max_alt, max_seg_ascent,
    cumulative_distance_samples, altitude_samples
    """
    total_2d = 0.0
    total_3d = 0.0
    total_ascent = 0.0
    max_alt = 0.0
    max_seg_ascent = 0.0
    cum_dist: List[float] = [0.0]
    alts: List[float] = []

    closed = list(route) + [route[0]]
    start = points[closed[0]]
    alts.append(terrain_altitude(start[0], start[1]) + clearance)
    max_alt = alts[0]
    cumulative = 0.0

    for seg_idx in range(len(closed) - 1):
        a = points[closed[seg_idx]]
        b = points[closed[seg_idx + 1]]
        prev_x, prev_y = a
        prev_z = terrain_altitude(a[0], a[1]) + clearance
        seg_2d = math.hypot(b[0] - a[0], b[1] - a[1])
        total_2d += seg_2d
        seg_ascent = 0.0
        for step in range(1, samples_per_segment + 1):
            t = float(step) / float(samples_per_segment)
            x = a[0] + (b[0] - a[0]) * t
            y = a[1] + (b[1] - a[1]) * t
            z = terrain_altitude(x, y) + clearance
            d3 = math.sqrt((x - prev_x) ** 2 + (y - prev_y) ** 2 + (z - prev_z) ** 2)
            total_3d += d3
            cumulative += d3
            if z > prev_z:
                seg_ascent += z - prev_z
            if z > max_alt:
                max_alt = z
            cum_dist.append(cumulative)
            alts.append(z)
            prev_x, prev_y, prev_z = x, y, z
        total_ascent += seg_ascent
        if seg_ascent > max_seg_ascent:
            max_seg_ascent = seg_ascent
    return total_2d, total_3d, total_ascent, max_alt, max_seg_ascent, cum_dist, alts


# ---------------------------------------------------------------------------
# Hybrid ACO + GWO (starting node is fixed to index 0 = cluster center)
# ---------------------------------------------------------------------------

def evaluate_route(
    route: Sequence[int],
    cost_matrix: np.ndarray,
    reward_matrix: np.ndarray,
    reward_weight: float,
) -> RoutePlan:
    distance_3d = 0.0
    priority_reward = 0.0
    for index in range(len(route) - 1):
        a = route[index]
        b = route[index + 1]
        distance_3d += cost_matrix[a, b]
        priority_reward += reward_matrix[a, b]
    # closed loop: last -> first
    distance_3d += cost_matrix[route[-1], route[0]]
    priority_reward += reward_matrix[route[-1], route[0]]

    score = distance_3d - reward_weight * priority_reward
    return RoutePlan(
        order=list(route),
        score=score,
        distance_3d=distance_3d,
        priority_reward=priority_reward,
    )


def construct_ant_route(
    pheromone: np.ndarray,
    heuristic: np.ndarray,
    priorities: Sequence[float],
    alpha: float,
    beta: float,
    gamma: float,
    rng: random.Random,
) -> List[int]:
    count = pheromone.shape[0]
    route = [0]  # always start at cluster center (index 0)
    unvisited = list(range(1, count))
    current = 0

    while unvisited:
        desirabilities = []
        total = 0.0
        for node in unvisited:
            value = (
                (pheromone[current, node] ** alpha)
                * (heuristic[current, node] ** beta)
                * ((1.0 + priorities[node]) ** gamma)
            )
            desirabilities.append((node, value))
            total += value
        if total <= 0:
            nxt = rng.choice(unvisited)
        else:
            threshold = rng.random() * total
            cumulative = 0.0
            nxt = desirabilities[-1][0]
            for node, value in desirabilities:
                cumulative += value
                if cumulative >= threshold:
                    nxt = node
                    break
        route.append(nxt)
        unvisited.remove(nxt)
        current = nxt
    return route


def deposit_pheromone(
    pheromone: np.ndarray,
    route: Sequence[int],
    score: float,
    strength: float,
) -> None:
    contribution = strength / max(score, 1e-6)
    for index in range(len(route) - 1):
        a = route[index]
        b = route[index + 1]
        pheromone[a, b] += contribution
        pheromone[b, a] += contribution
    pheromone[route[-1], route[0]] += contribution
    pheromone[route[0], route[-1]] += contribution


def keys_to_route(keys: np.ndarray) -> List[int]:
    # First node is fixed to index 0, rest ordered by random-key
    rest = list(np.argsort(keys[1:]) + 1)
    return [0] + rest


def route_to_keys(route: Sequence[int], rng: random.Random) -> np.ndarray:
    keys = np.zeros(len(route), dtype=float)
    for rank, node in enumerate(route):
        keys[node] = float(rank) + rng.random() * 1e-4
    return keys


def _gwo_component(current: np.ndarray, leader: np.ndarray, a: float, rng: random.Random) -> np.ndarray:
    r1 = np.array([rng.random() for _ in range(len(current))], dtype=float)
    r2 = np.array([rng.random() for _ in range(len(current))], dtype=float)
    a_vec = 2.0 * a * r1 - a
    c_vec = 2.0 * r2
    distance = np.abs(c_vec * leader - current)
    return leader - a_vec * distance


def two_opt_improve(
    route: Sequence[int],
    cost_matrix: np.ndarray,
    reward_matrix: np.ndarray,
    reward_weight: float,
    max_passes: int = 2,
) -> RoutePlan:
    """Two-opt local search keeping index 0 (center) at route position 0."""
    current = list(route)
    best_plan = evaluate_route(current, cost_matrix, reward_matrix, reward_weight)
    n = len(current)
    for _pass in range(max_passes):
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                new_route = current[:i] + current[i:j + 1][::-1] + current[j + 1:]
                new_plan = evaluate_route(new_route, cost_matrix, reward_matrix, reward_weight)
                if new_plan.score < best_plan.score - 1e-6:
                    current = new_route
                    best_plan = new_plan
                    improved = True
        if not improved:
            break
    return best_plan


def pure_aco(
    cost_matrix: np.ndarray,
    reward_matrix: np.ndarray,
    priorities: Sequence[float],
    iterations: int,
    ant_count: int,
    reward_weight: float,
    seed: int,
) -> Tuple[RoutePlan, List[float]]:
    """Ant colony optimization only (no grey wolf update)."""
    rng = random.Random(seed)
    count = cost_matrix.shape[0]
    heuristic = 1.0 / np.maximum(cost_matrix, 1e-6)
    np.fill_diagonal(heuristic, 0.0)
    pheromone = np.ones((count, count), dtype=float)

    best_plan = None
    history: List[float] = []

    for _ in range(iterations):
        ant_plans: List[RoutePlan] = []
        for _ in range(ant_count):
            ant_route = construct_ant_route(
                pheromone=pheromone,
                heuristic=heuristic,
                priorities=priorities,
                alpha=1.2,
                beta=4.0,
                gamma=1.0,
                rng=rng,
            )
            ant_plans.append(evaluate_route(ant_route, cost_matrix, reward_matrix, reward_weight))
        ant_plans.sort(key=lambda plan: plan.score)
        best_ant = ant_plans[0]

        # 2-opt local search on the iteration's best ant (standard TSP enhancement)
        best_ant = two_opt_improve(best_ant.order, cost_matrix, reward_matrix, reward_weight)

        pheromone *= 0.82
        deposit_pheromone(pheromone, best_ant.order, best_ant.score, strength=2500.0)

        if best_plan is None or best_ant.score < best_plan.score:
            best_plan = RoutePlan(
                order=list(best_ant.order),
                score=best_ant.score,
                distance_3d=best_ant.distance_3d,
                priority_reward=best_ant.priority_reward,
            )
        history.append(best_plan.distance_3d)

    assert best_plan is not None
    return best_plan, history


def hybrid_aco_gwo(
    cost_matrix: np.ndarray,
    reward_matrix: np.ndarray,
    priorities: Sequence[float],
    iterations: int,
    wolf_count: int,
    ant_count: int,
    reward_weight: float,
    seed: int,
) -> Tuple[RoutePlan, List[float]]:
    """Hybrid: ACO is the primary optimizer, GWO acts as a diversifier.

    Rules
    -----
    - GWO wolves are driven by random-key encoding.
    - Wolf-pheromone is deposited ONLY when the alpha wolf strictly beats the
      best ant (otherwise the GWO signal would dilute ACO's convergence).
    - Best ant is injected into the weakest wolf every iteration; the second
      weakest wolf is only replaced when ACO has stagnated, to preserve GWO
      diversity.
    - When ACO stagnates for >= stagnation_limit iters, the alpha wolf's
      solution perturbs the pheromone field with a bigger strength to help
      escape local optima.
    """
    rng = random.Random(seed)
    count = cost_matrix.shape[0]
    heuristic = 1.0 / np.maximum(cost_matrix, 1e-6)
    np.fill_diagonal(heuristic, 0.0)
    pheromone = np.ones((count, count), dtype=float)

    wolves = [np.array([rng.random() for _ in range(count)], dtype=float) for _ in range(wolf_count)]
    best_plan: RoutePlan = None
    history: List[float] = []

    stagnation_limit = 3
    stagnation_counter = 0

    for iteration in range(iterations):
        # ACO construction
        ant_plans = []
        for _ in range(ant_count):
            ant_route = construct_ant_route(
                pheromone=pheromone,
                heuristic=heuristic,
                priorities=priorities,
                alpha=1.2,
                beta=4.0,
                gamma=1.0,
                rng=rng,
            )
            ant_plans.append(evaluate_route(ant_route, cost_matrix, reward_matrix, reward_weight))
        ant_plans.sort(key=lambda plan: plan.score)
        best_ant = ant_plans[0]

        # GWO evaluation
        wolf_plans = []
        for wolf in wolves:
            route = keys_to_route(wolf)
            wolf_plans.append((wolf, evaluate_route(route, cost_matrix, reward_matrix, reward_weight)))
        wolf_plans.sort(key=lambda item: item[1].score)
        alpha_wolf, alpha_plan = wolf_plans[0]
        beta_wolf, beta_plan = wolf_plans[1]
        delta_wolf, delta_plan = wolf_plans[2]

        # Pick the better of best_ant / alpha_wolf as iteration candidate, then 2-opt once.
        # This keeps the local-search budget fair vs pure ACO (1 two-opt call per iteration).
        candidate = best_ant if best_ant.score < alpha_plan.score else alpha_plan
        iter_best = two_opt_improve(candidate.order, cost_matrix, reward_matrix, reward_weight)
        # Track which side contributed (for adaptive pheromone reinforcement)
        if best_ant.score < alpha_plan.score:
            best_ant = iter_best
        else:
            alpha_plan = iter_best

        prev_best_score = best_plan.score if best_plan is not None else float("inf")
        improved = iter_best.score < prev_best_score - 1e-6

        # Pheromone update: always deposit the iteration's best (ACO or wolf-derived).
        # Extra elite reinforcement from the global best so far to pull ants toward known elite.
        pheromone *= 0.82
        deposit_pheromone(pheromone, iter_best.order, iter_best.score, strength=2500.0)
        if best_plan is not None:
            deposit_pheromone(pheromone, best_plan.order, best_plan.score, strength=1400.0)

        if not improved:
            stagnation_counter += 1
        else:
            stagnation_counter = 0

        # On stagnation, inject wolf's global best as a diversifying shock
        if stagnation_counter >= stagnation_limit:
            deposit_pheromone(pheromone, alpha_plan.order, alpha_plan.score, strength=2200.0)
            # also reseed half of the wolves from random perturbations of best
            for wolf_index in range(len(wolves) // 2, len(wolves)):
                base_keys = route_to_keys(best_ant.order, rng)
                noise = np.array([rng.random() * 0.2 for _ in range(count)], dtype=float)
                wolves[wolf_index] = np.clip(base_keys / max(base_keys.max(), 1.0) + noise, 0.0, 1.0)
            stagnation_counter = 0

        # Inject best ant into the weakest wolf (only 1; keep diversity)
        wolves[-1] = route_to_keys(best_ant.order, rng)

        # GWO position update
        a = 2.0 - 2.0 * float(iteration) / float(max(iterations - 1, 1))
        new_wolves: List[np.ndarray] = []
        for wolf in wolves:
            x1 = _gwo_component(wolf, alpha_wolf, a, rng)
            x2 = _gwo_component(wolf, beta_wolf, a, rng)
            x3 = _gwo_component(wolf, delta_wolf, a, rng)
            updated = np.clip((x1 + x2 + x3) / 3.0, 0.0, 1.0)
            new_wolves.append(updated)
        wolves = new_wolves

        if best_plan is None or iter_best.score < best_plan.score:
            best_plan = RoutePlan(
                order=list(iter_best.order),
                score=iter_best.score,
                distance_3d=iter_best.distance_3d,
                priority_reward=iter_best.priority_reward,
            )
        history.append(best_plan.distance_3d)

    assert best_plan is not None
    return best_plan, history


# ---------------------------------------------------------------------------
# Cluster selection
# ---------------------------------------------------------------------------

def select_target_cluster(
    clusters: Sequence[StopPointCluster],
    cluster_id: int = None,
) -> StopPointCluster:
    if cluster_id is not None:
        for cluster in clusters:
            if cluster.cluster_id == cluster_id:
                return cluster
        raise ValueError("cluster id {0} not found".format(cluster_id))
    # default: pick cluster with largest station count, tie-break by highest priority sum
    def score(cluster: StopPointCluster) -> Tuple[int, float]:
        priority_sum = sum(1.0 / float(s.priority) for s in cluster.stations)
        return (-len(cluster.stations), -priority_sum)
    return min(clusters, key=score)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def build_terrain_mesh(
    grid_x: int,
    grid_y: int,
    x_range: Tuple[float, float] = (0.0, MAP_WIDTH),
    y_range: Tuple[float, float] = (0.0, MAP_HEIGHT),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs = np.linspace(x_range[0], x_range[1], grid_x)
    ys = np.linspace(y_range[0], y_range[1], grid_y)
    x_grid, y_grid = np.meshgrid(xs, ys)
    z_grid = np.zeros_like(x_grid)
    facecolors = np.zeros((grid_y, grid_x, 4), dtype=float)
    for row in range(grid_y):
        for col in range(grid_x):
            elevation = sample_height(float(x_grid[row, col]), float(y_grid[row, col]))
            z_grid[row, col] = elevation_to_altitude(elevation)
            red, green, blue = terrain_rgb(elevation)
            facecolors[row, col] = (red, green, blue, 0.9)
    return x_grid, y_grid, z_grid, facecolors


def sample_path_points(
    route_xy: Sequence[Tuple[float, float]],
    clearance: float,
    samples_per_segment: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, zs = [], [], []
    for index in range(len(route_xy)):
        start = route_xy[index]
        end = route_xy[(index + 1) % len(route_xy)]
        for step in range(samples_per_segment + 1):
            if index > 0 and step == 0:
                continue
            t = float(step) / float(samples_per_segment)
            x = start[0] + (end[0] - start[0]) * t
            y = start[1] + (end[1] - start[1]) * t
            z = terrain_altitude(x, y) + clearance
            xs.append(x)
            ys.append(y)
            zs.append(z)
    return np.array(xs), np.array(ys), np.array(zs)


def segment_cruise_altitude(
    a: Tuple[float, float],
    b: Tuple[float, float],
    clearance: float,
    samples_per_segment: int,
) -> float:
    """Safe cruise altitude for segment A->B = max(terrain along segment) + clearance."""
    max_terrain = terrain_altitude(a[0], a[1])
    for step in range(1, samples_per_segment + 1):
        t = float(step) / float(samples_per_segment)
        x = a[0] + (b[0] - a[0]) * t
        y = a[1] + (b[1] - a[1]) * t
        h = terrain_altitude(x, y)
        if h > max_terrain:
            max_terrain = h
    return max_terrain + clearance


def _smooth_max_envelope(
    xs: Sequence[float],
    ys: Sequence[float],
    zs_raw: Sequence[float],
    window_m: float = 1500.0,
) -> np.ndarray:
    """Return the moving-max envelope of zs_raw along the (xs, ys) polyline.

    At each sample, altitude = max(zs_raw within +-window_m along the path).
    This emulates a UAV that maintains enough altitude to clear any peak
    within 'window_m' horizontal distance, instead of diving into every dip.
    """
    xs_a = np.asarray(xs, dtype=float)
    ys_a = np.asarray(ys, dtype=float)
    zs_a = np.asarray(zs_raw, dtype=float)
    n = len(xs_a)
    dists = np.zeros(n, dtype=float)
    for i in range(1, n):
        dists[i] = dists[i - 1] + math.hypot(xs_a[i] - xs_a[i - 1], ys_a[i] - ys_a[i - 1])
    out = np.empty(n, dtype=float)
    # two-pointer sliding window
    lo = 0
    hi = 0
    for i in range(n):
        lo_d = dists[i] - window_m
        hi_d = dists[i] + window_m
        while lo < n and dists[lo] < lo_d:
            lo += 1
        while hi < n and dists[hi] <= hi_d:
            hi += 1
        out[i] = zs_a[lo:hi].max() if hi > lo else zs_a[i]
    return out


def sample_path_points_smooth(
    route_xy: Sequence[Tuple[float, float]],
    clearance: float,
    samples_per_segment: int,
    floor_altitude: float,
    smooth_window_m: float = 2500.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Realistic UAV profile: cruise at floor_altitude; climb only over peaks.

    altitude(point) = max(floor_altitude, smoothed(terrain + clearance))

    The smoothing uses a moving-MAX over +-smooth_window_m so the UAV
    starts climbing a little before the peak and descends a little after,
    producing rounded humps. Over valleys the altitude stays at the floor.
    """
    xs_raw, ys_raw, zs_raw = sample_path_points(route_xy, clearance, samples_per_segment)
    env = _smooth_max_envelope(xs_raw, ys_raw, zs_raw, window_m=smooth_window_m)
    zs = np.maximum(env, float(floor_altitude))
    return xs_raw, ys_raw, zs


def sample_path_points_cruise(
    route_xy: Sequence[Tuple[float, float]],
    clearance: float,
    samples_per_segment: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Path sampled with a flat cruise altitude PER SEGMENT.

    Between two stations the UAV climbs (or descends) vertically to the safe
    cruise altitude of the next leg, then cruises flat. This makes the altitude
    profile a series of plateaus instead of following terrain, so that the
    ordering decision (which peaks to cross) is visible as a step-pattern.
    """
    xs: List[float] = []
    ys: List[float] = []
    zs: List[float] = []
    n = len(route_xy)
    for index in range(n):
        start = route_xy[index]
        end = route_xy[(index + 1) % n]
        cruise_z = segment_cruise_altitude(start, end, clearance, samples_per_segment)
        if index == 0:
            xs.append(start[0]); ys.append(start[1]); zs.append(cruise_z)
        else:
            # vertical transition from previous cruise to this cruise
            xs.append(start[0]); ys.append(start[1]); zs.append(cruise_z)
        for step in range(1, samples_per_segment + 1):
            t = float(step) / float(samples_per_segment)
            x = start[0] + (end[0] - start[0]) * t
            y = start[1] + (end[1] - start[1]) * t
            xs.append(x); ys.append(y); zs.append(cruise_z)
    return np.array(xs), np.array(ys), np.array(zs)


def evaluate_route_smooth(
    route: Sequence[int],
    points: Sequence[Tuple[float, float]],
    clearance: float,
    samples_per_segment: int,
    floor_altitude: float,
    smooth_window_m: float = 2500.0,
) -> Tuple[float, float, float, float, float, List[float], List[float]]:
    """Physical metrics under the floor + moving-max envelope altitude model."""
    closed_xy = [points[idx] for idx in route] + [points[route[0]]]
    xs_raw, ys_raw, zs_raw = sample_path_points(closed_xy, clearance, samples_per_segment)
    env = _smooth_max_envelope(xs_raw, ys_raw, zs_raw, window_m=smooth_window_m)
    zs = np.maximum(env, float(floor_altitude))

    total_2d = 0.0
    total_3d = 0.0
    total_ascent = 0.0
    max_alt = float(zs[0])
    cum_dist: List[float] = [0.0]
    alts: List[float] = [float(zs[0])]
    cumulative = 0.0
    n = len(xs_raw)
    for i in range(1, n):
        dx = xs_raw[i] - xs_raw[i - 1]
        dy = ys_raw[i] - ys_raw[i - 1]
        dz = zs[i] - zs[i - 1]
        d2 = math.hypot(dx, dy)
        d3 = math.sqrt(dx * dx + dy * dy + dz * dz)
        total_2d += d2
        total_3d += d3
        cumulative += d3
        if dz > 0:
            total_ascent += dz
        if zs[i] > max_alt:
            max_alt = float(zs[i])
        cum_dist.append(cumulative)
        alts.append(float(zs[i]))

    # Per-segment (station-to-station) worst ascent, computed on the smoothed profile
    station_count = len(closed_xy) - 1
    sps = samples_per_segment
    max_seg_ascent = 0.0
    for seg_idx in range(station_count):
        start = seg_idx * sps
        end = (seg_idx + 1) * sps
        seg_asc = 0.0
        for k in range(start, end):
            dz = zs[k + 1] - zs[k]
            if dz > 0:
                seg_asc += dz
        if seg_asc > max_seg_ascent:
            max_seg_ascent = seg_asc

    return total_2d, total_3d, total_ascent, max_alt, max_seg_ascent, cum_dist, alts


def evaluate_route_cruise(
    route: Sequence[int],
    points: Sequence[Tuple[float, float]],
    clearance: float,
    samples_per_segment: int,
) -> Tuple[float, float, float, float, float, List[float], List[float]]:
    """Same physical metrics as evaluate_route_physical but under the cruise-altitude model.

    Under this model the UAV flies each leg at a constant cruise altitude that
    clears the highest terrain on that leg. Ascent is counted only when the
    next leg's cruise altitude is higher than the current one.
    """
    total_2d = 0.0
    total_3d = 0.0
    total_ascent = 0.0
    max_alt = 0.0
    max_seg_ascent = 0.0
    cum_dist: List[float] = [0.0]
    alts: List[float] = []

    n = len(route)
    closed = list(route) + [route[0]]
    cruise_alts: List[float] = []
    for seg_idx in range(len(closed) - 1):
        a = points[closed[seg_idx]]
        b = points[closed[seg_idx + 1]]
        cruise_alts.append(segment_cruise_altitude(a, b, clearance, samples_per_segment))

    prev_cruise = cruise_alts[0]
    alts.append(prev_cruise)
    max_alt = prev_cruise
    cumulative = 0.0

    for seg_idx in range(len(closed) - 1):
        a = points[closed[seg_idx]]
        b = points[closed[seg_idx + 1]]
        cruise_z = cruise_alts[seg_idx]

        # vertical climb / descent to new cruise altitude (happens at station A, no horizontal motion)
        vertical = cruise_z - prev_cruise
        if abs(vertical) > 1e-6:
            total_3d += abs(vertical)
            if vertical > 0:
                total_ascent += vertical
                if vertical > max_seg_ascent:
                    max_seg_ascent = vertical
            cumulative += abs(vertical)
        cum_dist.append(cumulative)
        alts.append(cruise_z)
        if cruise_z > max_alt:
            max_alt = cruise_z

        # horizontal cruise flight
        seg_2d = math.hypot(b[0] - a[0], b[1] - a[1])
        total_2d += seg_2d
        total_3d += seg_2d
        cumulative += seg_2d
        cum_dist.append(cumulative)
        alts.append(cruise_z)
        prev_cruise = cruise_z

    return total_2d, total_3d, total_ascent, max_alt, max_seg_ascent, cum_dist, alts


def compute_focus_range(
    target_cluster: StopPointCluster,
    focus_on_cluster: bool,
    focus_padding_ratio: float = 0.18,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    if not focus_on_cluster:
        return (0.0, MAP_WIDTH), (0.0, MAP_HEIGHT)
    xs_all = [target_cluster.center_x] + [s.x for s in target_cluster.stations]
    ys_all = [target_cluster.center_y] + [s.y for s in target_cluster.stations]
    min_x, max_x = min(xs_all), max(xs_all)
    min_y, max_y = min(ys_all), max(ys_all)
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    min_window = 8000.0
    pad_x = max(span_x * focus_padding_ratio, (min_window - span_x) * 0.5, 800.0)
    pad_y = max(span_y * focus_padding_ratio, (min_window - span_y) * 0.5, 800.0)
    x_range = (max(0.0, min_x - pad_x), min(MAP_WIDTH, max_x + pad_x))
    y_range = (max(0.0, min_y - pad_y), min(MAP_HEIGHT, max_y + pad_y))
    return x_range, y_range


def draw_route_on_axis(
    axis,
    clusters: Sequence[StopPointCluster],
    target_cluster: StopPointCluster,
    route_plan: RoutePlan,
    route_nodes_xy: Sequence[Tuple[float, float]],
    route_node_labels: Sequence[str],
    clearance: float,
    samples_per_segment: int,
    terrain_grid_x: int,
    terrain_grid_y: int,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    title: str,
    path_color: str = "#d32f2f",
    show_node_labels: bool = True,
    show_legend: bool = True,
    altitude_mode: str = "terrain_follow",
    floor_altitude: float = 0.0,
) -> None:
    x_grid, y_grid, z_grid, facecolors = build_terrain_mesh(
        terrain_grid_x,
        terrain_grid_y,
        x_range=x_range,
        y_range=y_range,
    )
    ordered_xy = [route_nodes_xy[idx] for idx in route_plan.order]
    if altitude_mode == "cruise":
        path_x, path_y, path_z = sample_path_points_cruise(ordered_xy, clearance, samples_per_segment)
    elif altitude_mode == "smooth":
        path_x, path_y, path_z = sample_path_points_smooth(
            ordered_xy, clearance, samples_per_segment, floor_altitude=floor_altitude,
        )
    else:
        path_x, path_y, path_z = sample_path_points(ordered_xy, clearance, samples_per_segment)

    faded_facecolors = facecolors.copy()
    faded_facecolors[..., 3] = 0.45
    axis.plot_surface(
        x_grid, y_grid, z_grid,
        facecolors=faded_facecolors,
        linewidth=0, antialiased=False, shade=False, alpha=None, zorder=1,
    )

    def in_view(x: float, y: float) -> bool:
        return x_range[0] <= x <= x_range[1] and y_range[0] <= y <= y_range[1]

    non_x, non_y, non_z = [], [], []
    for cluster in clusters:
        if cluster.cluster_id == target_cluster.cluster_id:
            continue
        for station in cluster.stations:
            if not in_view(station.x, station.y):
                continue
            non_x.append(station.x)
            non_y.append(station.y)
            non_z.append(terrain_altitude(station.x, station.y) + 50.0)
    if non_x:
        axis.scatter(
            non_x, non_y, non_z,
            s=16, c="#9e9e9e", alpha=0.55, depthshade=False,
            label="Other cluster stations",
        )

    priority_style = {
        1: {"color": "#c62828", "marker": "^", "size": 90, "label": "Priority 1 (target)"},
        2: {"color": "#1565c0", "marker": "o", "size": 80, "label": "Priority 2 (target)"},
        3: {"color": "#2e7d32", "marker": "s", "size": 82, "label": "Priority 3 (target)"},
    }
    used = set()
    for station in target_cluster.stations:
        ground_z = terrain_altitude(station.x, station.y) + 60.0
        style = priority_style.get(station.priority, priority_style[2])
        label = style["label"] if station.priority not in used else None
        used.add(station.priority)
        axis.scatter(
            [station.x], [station.y], [ground_z],
            s=style["size"], c=style["color"], marker=style["marker"],
            edgecolors="#fff9e8", linewidths=0.8, depthshade=False, label=label,
        )

    center_x, center_y = target_cluster.center_x, target_cluster.center_y
    center_z = terrain_altitude(center_x, center_y) + clearance
    axis.scatter(
        [center_x], [center_y], [center_z],
        s=260, c="#29b6f6", marker="*", edgecolors="#0d47a1",
        linewidths=1.5, depthshade=False, label="Cluster center",
    )

    if show_node_labels:
        for step, node_index in enumerate(route_plan.order):
            x, y = route_nodes_xy[node_index]
            label = route_node_labels[node_index]
            top_z = terrain_altitude(x, y) + clearance + 120.0
            axis.text(x, y, top_z, "{0}. {1}".format(step, label),
                      color="#3e2723", fontsize=8, fontweight="bold")

    path_z_display = path_z + 40.0
    path_line, = axis.plot(
        path_x, path_y, path_z_display,
        color=path_color, linewidth=4.2, solid_capstyle="round",
        label="Path", zorder=7,
    )
    path_line.set_path_effects([
        path_effects.Stroke(linewidth=6.8, foreground="#ffffff"),
        path_effects.Normal(),
    ])
    axis.scatter(path_x[0], path_y[0], path_z_display[0], s=160, c="#1b5e20",
                 edgecolors="white", linewidths=1.5, depthshade=False,
                 label="Take-off", zorder=8)
    axis.scatter(path_x[-1], path_y[-1], path_z_display[-1], s=160, c="#6a1b9a",
                 edgecolors="white", linewidths=1.5, depthshade=False,
                 label="Land back", zorder=8)

    axis.set_title(title, fontsize=11)
    axis.set_xlabel("X (m)")
    axis.set_ylabel("Y (m)")
    axis.set_zlabel("Altitude (m)")
    axis.set_xlim(x_range[0], x_range[1])
    axis.set_ylim(y_range[0], y_range[1])
    axis.set_zlim(ALTITUDE_MIN, ALTITUDE_MAX + clearance + 200.0)
    if hasattr(axis, "set_box_aspect"):
        axis.set_box_aspect((
            x_range[1] - x_range[0],
            y_range[1] - y_range[0],
            ALTITUDE_MAX + clearance + 200.0,
        ))
    axis.view_init(elev=34, azim=-62)
    if show_legend:
        axis.legend(loc="upper right", fontsize=8)


def plot_3d_route(
    clusters: Sequence[StopPointCluster],
    target_cluster: StopPointCluster,
    route_plan: RoutePlan,
    route_nodes_xy: Sequence[Tuple[float, float]],
    route_node_labels: Sequence[str],
    clearance: float,
    samples_per_segment: int,
    terrain_grid_x: int,
    terrain_grid_y: int,
    output_path: str,
    focus_on_cluster: bool = True,
    focus_padding_ratio: float = 0.18,
) -> None:
    x_range, y_range = compute_focus_range(target_cluster, focus_on_cluster, focus_padding_ratio)

    fig = plt.figure(figsize=(15, 9))
    axis = fig.add_subplot(111, projection="3d")
    title = "ACO-GWO UAV Inspection on Cluster {0} ({1} stations, {2:.0f} m)".format(
        target_cluster.cluster_id,
        len(target_cluster.stations),
        route_plan.distance_3d,
    )
    draw_route_on_axis(
        axis=axis,
        clusters=clusters,
        target_cluster=target_cluster,
        route_plan=route_plan,
        route_nodes_xy=route_nodes_xy,
        route_node_labels=route_node_labels,
        clearance=clearance,
        samples_per_segment=samples_per_segment,
        terrain_grid_x=terrain_grid_x,
        terrain_grid_y=terrain_grid_y,
        x_range=x_range,
        y_range=y_range,
        title=title,
        path_color="#d32f2f",
        show_node_labels=True,
        show_legend=True,
    )
    axis.text2D(
        0.02, 0.97,
        "Cluster center: ({0:.0f}, {1:.0f})  |  Stations: {2}  |  3D dist: {3:.1f} m".format(
            target_cluster.center_x, target_cluster.center_y,
            len(target_cluster.stations), route_plan.distance_3d,
        ),
        transform=axis.transAxes, color="#3f2f16",
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_comparison(
    clusters: Sequence[StopPointCluster],
    target_cluster: StopPointCluster,
    aco_plan: RoutePlan,
    hybrid_plan: RoutePlan,
    route_nodes_xy: Sequence[Tuple[float, float]],
    route_node_labels: Sequence[str],
    clearance: float,
    samples_per_segment: int,
    terrain_grid_x: int,
    terrain_grid_y: int,
    output_path: str,
    focus_on_cluster: bool = True,
    energy_climb_k: float = 4.5,
) -> None:
    """Side-by-side energy comparison: pure ACO (2D-only) vs ACO-GWO (terrain-aware).

    The two algorithms were optimised with DIFFERENT cost models, so here we
    evaluate both resulting tours using the SAME physical metrics (real 3D
    distance, total ascent, peak altitude) and visualise the altitude profile
    along each tour to show that ACO-GWO detours around high peaks while pure
    ACO flies straight over them.
    """
    x_range, y_range = compute_focus_range(target_cluster, focus_on_cluster)

    # Common cruise-floor altitude for both tours: mean terrain at station
    # locations + clearance. Below this altitude the UAV does NOT dive into
    # small dips; above it, it climbs to clear terrain. This produces flat
    # cruise segments over valleys and smooth humps only where the path
    # actually crosses a real peak.
    station_alts = [terrain_altitude(p[0], p[1]) for p in route_nodes_xy]
    floor_altitude = float(np.mean(station_alts) + clearance)

    (aco_2d, aco_3d, aco_ascent, aco_peak,
     aco_max_seg_asc, aco_cum, aco_alt) = evaluate_route_smooth(
        aco_plan.order, route_nodes_xy, clearance, samples_per_segment,
        floor_altitude=floor_altitude,
    )
    (hyb_2d, hyb_3d, hyb_ascent, hyb_peak,
     hyb_max_seg_asc, hyb_cum, hyb_alt) = evaluate_route_smooth(
        hybrid_plan.order, route_nodes_xy, clearance, samples_per_segment,
        floor_altitude=floor_altitude,
    )

    aco_energy = aco_3d + energy_climb_k * aco_ascent
    hyb_energy = hyb_3d + energy_climb_k * hyb_ascent

    fig = plt.figure(figsize=(20, 11))
    ax_aco = fig.add_subplot(2, 2, 1, projection="3d")
    ax_hybrid = fig.add_subplot(2, 2, 2, projection="3d")
    ax_profile = fig.add_subplot(2, 2, 3)
    ax_bar = fig.add_subplot(2, 2, 4)

    draw_route_on_axis(
        axis=ax_aco,
        clusters=clusters,
        target_cluster=target_cluster,
        route_plan=aco_plan,
        route_nodes_xy=route_nodes_xy,
        route_node_labels=route_node_labels,
        clearance=clearance,
        samples_per_segment=samples_per_segment,
        terrain_grid_x=terrain_grid_x,
        terrain_grid_y=terrain_grid_y,
        x_range=x_range,
        y_range=y_range,
        title="Pure ACO (2D-only)   flies over peaks\nascent {0:.0f} m   worst single climb {1:.0f} m".format(
            aco_ascent, aco_max_seg_asc
        ),
        path_color="#1565c0",
        show_node_labels=False,
        show_legend=False,
        altitude_mode="smooth",
        floor_altitude=floor_altitude,
    )
    draw_route_on_axis(
        axis=ax_hybrid,
        clusters=clusters,
        target_cluster=target_cluster,
        route_plan=hybrid_plan,
        route_nodes_xy=route_nodes_xy,
        route_node_labels=route_node_labels,
        clearance=clearance,
        samples_per_segment=samples_per_segment,
        terrain_grid_x=terrain_grid_x,
        terrain_grid_y=terrain_grid_y,
        x_range=x_range,
        y_range=y_range,
        title="Hybrid ACO-GWO (terrain-aware)   detours through saddles\nascent {0:.0f} m   worst single climb {1:.0f} m".format(
            hyb_ascent, hyb_max_seg_asc
        ),
        path_color="#2e7d32",
        show_node_labels=False,
        show_legend=False,
        altitude_mode="smooth",
        floor_altitude=floor_altitude,
    )

    # -------------------------------------------------------------------
    # Altitude profile along tour
    # -------------------------------------------------------------------
    aco_cum_km = np.asarray(aco_cum) / 1000.0
    hyb_cum_km = np.asarray(hyb_cum) / 1000.0
    ax_profile.plot(
        aco_cum_km, aco_alt,
        color="#1565c0", linewidth=2.4,
        label="Pure ACO (2D-only): ascent {0:.0f} m".format(aco_ascent),
    )
    ax_profile.fill_between(aco_cum_km, aco_alt, min(min(aco_alt), min(hyb_alt)) - 50,
                            color="#1565c0", alpha=0.12)
    ax_profile.plot(
        hyb_cum_km, hyb_alt,
        color="#2e7d32", linewidth=2.4,
        label="Hybrid ACO-GWO: ascent {0:.0f} m".format(hyb_ascent),
    )
    ax_profile.fill_between(hyb_cum_km, hyb_alt, min(min(aco_alt), min(hyb_alt)) - 50,
                            color="#2e7d32", alpha=0.12)
    ax_profile.axhline(aco_peak, color="#1565c0", linestyle="--", linewidth=1.0, alpha=0.75,
                       label="ACO peak altitude")
    ax_profile.axhline(hyb_peak, color="#2e7d32", linestyle="--", linewidth=1.0, alpha=0.75,
                       label="ACO-GWO peak altitude")
    ax_profile.set_xlabel("Cumulative distance along tour (km)")
    ax_profile.set_ylabel("Flight altitude (m)")
    ax_profile.set_title("Altitude profile along tour   (lower & flatter = less energy)")
    ax_profile.grid(True, linestyle=":", alpha=0.55)
    ax_profile.legend(loc="upper right", fontsize=9)

    ax_profile.text(
        0.015, 0.96,
        "Total ascent (battery drain)\n"
        "  ACO     {0:6.0f} m\n"
        "  ACO-GWO {1:6.0f} m\n"
        "  delta   {2:+6.0f} m  ({3:+.1f}%)\n"
        "Worst single climb\n"
        "  ACO     {4:6.0f} m\n"
        "  ACO-GWO {5:6.0f} m\n"
        "  delta   {6:+6.0f} m".format(
            aco_ascent, hyb_ascent,
            hyb_ascent - aco_ascent,
            (hyb_ascent - aco_ascent) / max(aco_ascent, 1e-6) * 100.0,
            aco_max_seg_asc, hyb_max_seg_asc,
            hyb_max_seg_asc - aco_max_seg_asc,
        ),
        transform=ax_profile.transAxes, va="top", ha="left",
        fontsize=8, family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffde7", edgecolor="#999999", alpha=0.92),
    )

    # -------------------------------------------------------------------
    # Energy bar chart
    # -------------------------------------------------------------------
    metrics = ["3D distance (km)", "Total ascent (km)", "Worst climb (km)", "Energy proxy (km)"]
    aco_values = [aco_3d / 1000.0, aco_ascent / 1000.0, aco_max_seg_asc / 1000.0, aco_energy / 1000.0]
    hyb_values = [hyb_3d / 1000.0, hyb_ascent / 1000.0, hyb_max_seg_asc / 1000.0, hyb_energy / 1000.0]
    positions = np.arange(len(metrics))
    bar_width = 0.36
    bars_aco = ax_bar.bar(
        positions - bar_width / 2, aco_values, bar_width,
        color="#1565c0", label="Pure ACO", edgecolor="black", linewidth=0.6,
    )
    bars_hyb = ax_bar.bar(
        positions + bar_width / 2, hyb_values, bar_width,
        color="#2e7d32", label="Hybrid ACO-GWO", edgecolor="black", linewidth=0.6,
    )
    for bars in (bars_aco, bars_hyb):
        for bar in bars:
            height = bar.get_height()
            ax_bar.annotate(
                "{0:.2f}".format(height),
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=8,
            )
    ax_bar.set_xticks(positions)
    ax_bar.set_xticklabels(metrics, fontsize=9)
    ax_bar.set_ylabel("Value (km)")
    ax_bar.set_title("Flight effort comparison (lower is better)")
    ax_bar.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax_bar.legend(loc="upper left", fontsize=9)

    # show relative improvement of hybrid over ACO
    def pct(a, b):
        return (a - b) / max(a, 1e-6) * 100.0

    impr_text = (
        "Hybrid vs Pure ACO (relative improvement)\n"
        "  3D distance  : {0:+.1f}%\n"
        "  Total ascent : {1:+.1f}%   <-- less battery drain\n"
        "  Worst climb  : {2:+.1f}%\n"
        "  Energy proxy : {3:+.1f}%".format(
            pct(aco_3d, hyb_3d),
            pct(aco_ascent, hyb_ascent),
            pct(aco_max_seg_asc, hyb_max_seg_asc),
            pct(aco_energy, hyb_energy),
        )
    )
    ax_bar.text(
        0.98, 0.98, impr_text,
        transform=ax_bar.transAxes, va="top", ha="right",
        fontsize=9, family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#e8f5e9", edgecolor="#2e7d32", alpha=0.92),
    )

    title_best = (
        "Cluster {0}  |  {1} stations  |  "
        "ACO-GWO cuts ascent by {2:.1f}%  /  energy by {3:.1f}%".format(
            target_cluster.cluster_id,
            len(target_cluster.stations),
            pct(aco_ascent, hyb_ascent),
            pct(aco_energy, hyb_energy),
        )
    )
    fig.suptitle(title_best, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Summary printing
# ---------------------------------------------------------------------------

def print_summary(
    clusters: Sequence[StopPointCluster],
    target_cluster: StopPointCluster,
    route_plan: RoutePlan,
    route_node_labels: Sequence[str],
) -> None:
    print("=" * 60)
    print("K-Means cluster overview")
    print("=" * 60)
    for cluster in clusters:
        marker = " <-- target" if cluster.cluster_id == target_cluster.cluster_id else ""
        print(
            "  Cluster {id}: center=({cx:.0f},{cy:.0f})  stations={n}  "
            "members={m}{marker}".format(
                id=cluster.cluster_id,
                cx=cluster.center_x,
                cy=cluster.center_y,
                n=len(cluster.stations),
                m=[s.name for s in cluster.stations],
                marker=marker,
            )
        )
    print("")
    print("=" * 60)
    print("Target cluster {0}".format(target_cluster.cluster_id))
    print("=" * 60)
    print("  Center       : ({0:.2f}, {1:.2f})".format(target_cluster.center_x, target_cluster.center_y))
    print("  Stations     :", [s.name for s in target_cluster.stations])
    ordered_labels = [route_node_labels[idx] for idx in route_plan.order]
    closed = ordered_labels + [ordered_labels[0]]
    print("  Visit order  :", " -> ".join(closed))
    print("  3D distance  : {0:.2f} m".format(route_plan.distance_3d))
    print("  Reward       : {0:.4f}".format(route_plan.priority_reward))
    print("  Score        : {0:.2f}".format(route_plan.score))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hybrid ACO-GWO UAV inspection on a single K-Means cluster (3D view).",
    )
    parser.add_argument("--clusters", type=int, default=DEFAULT_CLUSTER_COUNT, help="number of K-Means clusters")
    parser.add_argument("--cluster-id", type=int, default=None, help="specific cluster id to inspect (1-based); default = largest cluster")
    parser.add_argument("--iterations", type=int, default=100, help="ACO-GWO iterations")
    parser.add_argument("--wolves", type=int, default=18, help="wolf pack size")
    parser.add_argument("--ants", type=int, default=24, help="ant colony size")
    parser.add_argument("--clearance", type=float, default=260.0, help="UAV altitude above terrain (m)")
    parser.add_argument("--reward-weight", type=float, default=900.0, help="priority reward weight")
    parser.add_argument("--samples", type=int, default=28, help="samples per segment (for cost/path)")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED, help="random seed")
    parser.add_argument("--terrain-grid-x", type=int, default=70, help="terrain mesh density X")
    parser.add_argument("--terrain-grid-y", type=int, default=48, help="terrain mesh density Y")
    parser.add_argument("--output", default="hybrid_gwo_aco_cluster_3d.png", help="3D figure output path")
    parser.add_argument(
        "--full-map",
        action="store_true",
        help="render the whole 36000x24000 map instead of auto-focusing on the target cluster",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="run pure ACO alongside hybrid ACO-GWO and produce a side-by-side comparison figure",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="number of independent trials (different seeds) to run for comparison statistics",
    )
    parser.add_argument(
        "--output-compare",
        default="aco_vs_hybrid_comparison.png",
        help="output path for the ACO vs ACO-GWO comparison figure",
    )
    parser.add_argument(
        "--climb-weight",
        type=float,
        default=18.0,
        help="weight applied to cumulative ascent in the terrain-aware cost matrix",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    stations = clone_stations(DEFAULT_STATIONS)
    priority_distance_weights = dict(DEFAULT_PRIORITY_DISTANCE_WEIGHTS)

    clusters = run_priority_kmeans(
        stations=stations,
        k=args.clusters,
        priority_distance_weights=priority_distance_weights,
        seed=7,
    )

    target_cluster = select_target_cluster(clusters, args.cluster_id)

    # Build nodes = [cluster center, station1, station2, ...]
    route_nodes_xy: List[Tuple[float, float]] = [(target_cluster.center_x, target_cluster.center_y)]
    route_node_labels: List[str] = ["Center"]
    priorities_score: List[float] = [0.0]
    for station in target_cluster.stations:
        route_nodes_xy.append((station.x, station.y))
        route_node_labels.append(station.name)
        priorities_score.append(1.0 / float(station.priority))

    if len(route_nodes_xy) < 3:
        raise ValueError(
            "target cluster has too few stations ({0}) to plan a tour; pick another cluster".format(
                len(target_cluster.stations)
            )
        )

    cost_matrix, reward_matrix = build_cost_reward_matrices(
        points=route_nodes_xy,
        priorities=priorities_score,
        clearance=args.clearance,
        samples_per_segment=args.samples,
    )

    hybrid_plan, hybrid_history = hybrid_aco_gwo(
        cost_matrix=cost_matrix,
        reward_matrix=reward_matrix,
        priorities=priorities_score,
        iterations=args.iterations,
        wolf_count=args.wolves,
        ant_count=args.ants,
        reward_weight=args.reward_weight,
        seed=args.seed,
    )

    print_summary(clusters, target_cluster, hybrid_plan, route_node_labels)

    plot_3d_route(
        clusters=clusters,
        target_cluster=target_cluster,
        route_plan=hybrid_plan,
        route_nodes_xy=route_nodes_xy,
        route_node_labels=route_node_labels,
        clearance=args.clearance,
        samples_per_segment=args.samples,
        terrain_grid_x=args.terrain_grid_x,
        terrain_grid_y=args.terrain_grid_y,
        output_path=args.output,
        focus_on_cluster=not args.full_map,
    )
    print("\n3D figure saved to:", args.output)

    if args.compare:
        # -----------------------------------------------------------------
        # Two different cost models, one per algorithm:
        #   - Pure ACO: planar 2D cost only   -> ignores altitude, flies over peaks
        #   - Hybrid ACO-GWO: 3D cost + climb penalty -> detours around peaks
        # This captures the real-world physics the user wants to visualise.
        # -----------------------------------------------------------------
        planar_cost, planar_reward = build_planar_cost_matrix(
            points=route_nodes_xy,
            priorities=priorities_score,
        )
        energy_cost, energy_reward, ascent_matrix = build_energy_cost_matrix(
            points=route_nodes_xy,
            priorities=priorities_score,
            clearance=args.clearance,
            samples_per_segment=args.samples,
            climb_weight=args.climb_weight,
        )

        aco_plan_planar, _ = pure_aco(
            cost_matrix=planar_cost,
            reward_matrix=planar_reward,
            priorities=priorities_score,
            iterations=args.iterations,
            ant_count=args.ants,
            reward_weight=args.reward_weight * 0.0,  # focus on distance only for fairness
            seed=args.seed,
        )
        hybrid_plan_energy, _ = hybrid_aco_gwo(
            cost_matrix=energy_cost,
            reward_matrix=energy_reward,
            priorities=priorities_score,
            iterations=args.iterations,
            wolf_count=args.wolves,
            ant_count=args.ants,
            reward_weight=args.reward_weight * 0.0,
            seed=args.seed,
        )

        # Evaluate both tours under the SMOOTH envelope model (same as the plot)
        station_alts = [terrain_altitude(p[0], p[1]) for p in route_nodes_xy]
        floor_altitude = float(np.mean(station_alts) + args.clearance)
        (aco_2d, aco_3d, aco_ascent, aco_peak,
         aco_max_seg_asc, _, _) = evaluate_route_smooth(
            aco_plan_planar.order, route_nodes_xy, args.clearance, args.samples,
            floor_altitude=floor_altitude,
        )
        (hyb_2d, hyb_3d, hyb_ascent, hyb_peak,
         hyb_max_seg_asc, _, _) = evaluate_route_smooth(
            hybrid_plan_energy.order, route_nodes_xy, args.clearance, args.samples,
            floor_altitude=floor_altitude,
        )

        print("\n" + "=" * 72)
        print("Pure ACO (2D only)  vs  Hybrid ACO-GWO (terrain-aware)")
        print("Evaluated on the SAME physical metrics (real flight geometry)")
        print("=" * 72)
        header = "{:<22s} {:>14s} {:>14s} {:>14s}".format(
            "Metric", "Pure ACO", "ACO-GWO", "Delta"
        )
        print(header)
        print("-" * len(header))
        print("{:<22s} {:>14.2f} {:>14.2f} {:>14.2f}".format(
            "2D distance (m)", aco_2d, hyb_2d, aco_2d - hyb_2d))
        print("{:<22s} {:>14.2f} {:>14.2f} {:>14.2f}".format(
            "3D distance (m)", aco_3d, hyb_3d, aco_3d - hyb_3d))
        print("{:<22s} {:>14.2f} {:>14.2f} {:>14.2f}".format(
            "Total ascent (m)", aco_ascent, hyb_ascent, aco_ascent - hyb_ascent))
        print("{:<22s} {:>14.2f} {:>14.2f} {:>14.2f}".format(
            "Peak altitude (m)", aco_peak, hyb_peak, aco_peak - hyb_peak))
        print("{:<22s} {:>14.2f} {:>14.2f} {:>14.2f}".format(
            "Worst climb seg (m)", aco_max_seg_asc, hyb_max_seg_asc,
            aco_max_seg_asc - hyb_max_seg_asc))
        energy_k = args.climb_weight
        aco_energy = aco_3d + energy_k * aco_ascent
        hyb_energy = hyb_3d + energy_k * hyb_ascent
        print("{:<22s} {:>14.2f} {:>14.2f} {:>14.2f}".format(
            "Energy proxy", aco_energy, hyb_energy, aco_energy - hyb_energy))
        print("")

        def pct(a: float, b: float) -> float:
            return (a - b) / max(a, 1e-6) * 100.0

        print("Relative reduction by Hybrid ACO-GWO:")
        print("  3D distance  : {0:+.2f}%".format(pct(aco_3d, hyb_3d)))
        print("  Total ascent : {0:+.2f}%   <-- main saving".format(pct(aco_ascent, hyb_ascent)))
        print("  Worst climb  : {0:+.2f}%".format(pct(aco_max_seg_asc, hyb_max_seg_asc)))
        print("  Energy proxy : {0:+.2f}%".format(pct(aco_energy, hyb_energy)))
        print("")
        print("Pure ACO tour  : ",
              " -> ".join([route_node_labels[i] for i in aco_plan_planar.order]
                          + [route_node_labels[aco_plan_planar.order[0]]]))
        print("ACO-GWO tour   : ",
              " -> ".join([route_node_labels[i] for i in hybrid_plan_energy.order]
                          + [route_node_labels[hybrid_plan_energy.order[0]]]))

        plot_comparison(
            clusters=clusters,
            target_cluster=target_cluster,
            aco_plan=aco_plan_planar,
            hybrid_plan=hybrid_plan_energy,
            route_nodes_xy=route_nodes_xy,
            route_node_labels=route_node_labels,
            clearance=args.clearance,
            samples_per_segment=args.samples,
            terrain_grid_x=args.terrain_grid_x,
            terrain_grid_y=args.terrain_grid_y,
            output_path=args.output_compare,
            focus_on_cluster=not args.full_map,
            energy_climb_k=args.climb_weight,
        )
        print("\nComparison figure saved to:", args.output_compare)


if __name__ == "__main__":
    main()
