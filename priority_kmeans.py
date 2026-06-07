import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from station_data import BaseStation


DEFAULT_PRIORITY_DISTANCE_WEIGHTS = {
    1: 2.00,
    2: 1.00,
    3: 0.50,
}


@dataclass
class StopPointCluster:
    cluster_id: int
    center_x: float
    center_y: float
    stations: List[BaseStation]
    representative_station: BaseStation
    weighted_cost: float
    # For K-Medoids: the candidate point used as center (road node name / index).
    # Left as None when the cluster was produced by K-Means (continuous centroid).
    medoid_name: Optional[str] = None
    medoid_index: Optional[int] = None


def euclidean_distance(point: BaseStation, center: Tuple[float, float]) -> float:
    return math.hypot(point.x - center[0], point.y - center[1])


def weighted_distance(
    station: BaseStation,
    center: Tuple[float, float],
    priority_distance_weights: Dict[int, float],
) -> float:
    distance_weight = priority_distance_weights.get(station.priority, 1.0)
    return euclidean_distance(station, center) * distance_weight


def centroid_pull_weight(station: BaseStation, priority_distance_weights: Dict[int, float]) -> float:
    # Standard weighted k-means convention: a larger distance weight means the
    # station pulls the centroid more strongly toward itself, so the pull IS the
    # distance weight (higher priority -> larger weight -> stronger pull).
    return priority_distance_weights.get(station.priority, 1.0)


def choose_initial_centers(
    stations: Sequence[BaseStation],
    k: int,
    priority_distance_weights: Dict[int, float],
    rng: random.Random,
) -> List[Tuple[float, float]]:
    first_station = rng.choice(list(stations))
    centers = [(first_station.x, first_station.y)]

    while len(centers) < k:
        distance_squares = []
        for station in stations:
            min_distance = min(weighted_distance(station, center, priority_distance_weights) for center in centers)
            distance_squares.append(min_distance * min_distance)

        total = sum(distance_squares)
        if total <= 0:
            station = rng.choice(list(stations))
            centers.append((station.x, station.y))
            continue

        threshold = rng.random() * total
        cumulative = 0.0
        for station, distance_square in zip(stations, distance_squares):
            cumulative += distance_square
            if cumulative >= threshold:
                centers.append((station.x, station.y))
                break

    return centers


def assign_clusters(
    stations: Sequence[BaseStation],
    centers: Sequence[Tuple[float, float]],
    priority_distance_weights: Dict[int, float],
) -> List[List[BaseStation]]:
    assignments = [[] for _ in centers]
    for station in stations:
        best_index = min(
            range(len(centers)),
            key=lambda index: weighted_distance(station, centers[index], priority_distance_weights),
        )
        assignments[best_index].append(station)
    return assignments


def compute_centroid(
    members: Sequence[BaseStation],
    priority_distance_weights: Dict[int, float],
) -> Tuple[float, float]:
    total_weight = 0.0
    weighted_x = 0.0
    weighted_y = 0.0

    for station in members:
        pull = centroid_pull_weight(station, priority_distance_weights)
        total_weight += pull
        weighted_x += station.x * pull
        weighted_y += station.y * pull

    if total_weight <= 0:
        return members[0].x, members[0].y
    return weighted_x / total_weight, weighted_y / total_weight


def find_farthest_station(
    stations: Sequence[BaseStation],
    centers: Sequence[Tuple[float, float]],
    priority_distance_weights: Dict[int, float],
) -> BaseStation:
    return max(
        stations,
        key=lambda station: min(
            weighted_distance(station, center, priority_distance_weights) for center in centers
        ),
    )


def build_cluster_result(
    cluster_id: int,
    center: Tuple[float, float],
    members: Sequence[BaseStation],
    priority_distance_weights: Dict[int, float],
) -> StopPointCluster:
    # The centroid is already biased toward high-priority stations; pick the
    # representative by plain Euclidean distance so it is the real station that
    # sits closest to the (priority-biased) center, without double-weighting.
    representative_station = min(
        members,
        key=lambda station: euclidean_distance(station, center),
    )
    weighted_cost = sum(weighted_distance(station, center, priority_distance_weights) for station in members)
    ordered_members = sorted(members, key=lambda station: (station.priority, station.name))
    return StopPointCluster(
        cluster_id=cluster_id,
        center_x=center[0],
        center_y=center[1],
        stations=ordered_members,
        representative_station=representative_station,
        weighted_cost=weighted_cost,
    )


def run_priority_kmeans(
    stations: Sequence[BaseStation],
    k: int,
    priority_distance_weights: Dict[int, float],
    max_iterations: int = 100,
    tolerance: float = 1e-3,
    seed: int = 7,
) -> List[StopPointCluster]:
    if not stations:
        raise ValueError("stations cannot be empty")
    if k <= 0:
        raise ValueError("k must be positive")
    if k > len(stations):
        raise ValueError("k cannot be greater than the number of stations")

    rng = random.Random(seed)
    centers = choose_initial_centers(stations, k, priority_distance_weights, rng)

    for _ in range(max_iterations):
        assignments = assign_clusters(stations, centers, priority_distance_weights)
        new_centers = []
        for members in assignments:
            if members:
                new_centers.append(compute_centroid(members, priority_distance_weights))
            else:
                farthest_station = find_farthest_station(stations, centers, priority_distance_weights)
                new_centers.append((farthest_station.x, farthest_station.y))

        max_shift = max(
            math.hypot(old_center[0] - new_center[0], old_center[1] - new_center[1])
            for old_center, new_center in zip(centers, new_centers)
        )
        centers = new_centers
        if max_shift <= tolerance:
            break

    final_assignments = assign_clusters(stations, centers, priority_distance_weights)
    results = []
    for cluster_id, (center, members) in enumerate(zip(centers, final_assignments), start=1):
        results.append(build_cluster_result(cluster_id, center, members, priority_distance_weights))

    results.sort(key=lambda cluster: (cluster.center_x, cluster.center_y))
    for index, cluster in enumerate(results, start=1):
        cluster.cluster_id = index
    return results


# -----------------------------------------------------------------------------
# K-Medoids variant: the cluster center MUST be one of the given candidate
# points (e.g. road-network nodes). Useful when the cluster center represents
# a physically reachable stop for the inspection vehicle.
# -----------------------------------------------------------------------------


def _point_distance(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(ax - bx, ay - by)


def _total_weighted_cost(
    members: Sequence[BaseStation],
    candidate: Tuple[float, float],
    priority_distance_weights: Dict[int, float],
) -> float:
    total = 0.0
    cx, cy = candidate
    for station in members:
        w = priority_distance_weights.get(station.priority, 1.0)
        total += w * _point_distance(station.x, station.y, cx, cy)
    return total


def _best_medoid_for_members(
    members: Sequence[BaseStation],
    candidates: Sequence[Tuple[float, float]],
    priority_distance_weights: Dict[int, float],
    forbidden: Optional[set] = None,
) -> Tuple[int, float]:
    """Pick the candidate index that minimizes sum w_i * d(x_i, c) for members."""
    best_idx = -1
    best_cost = float("inf")
    for idx, cand in enumerate(candidates):
        if forbidden is not None and idx in forbidden:
            continue
        cost = _total_weighted_cost(members, cand, priority_distance_weights)
        if cost < best_cost:
            best_cost = cost
            best_idx = idx
    return best_idx, best_cost


def _nearest_candidate_index(
    px: float, py: float,
    candidates: Sequence[Tuple[float, float]],
    excluded: set,
) -> int:
    best_idx = -1
    best_d = float("inf")
    for idx, (cx, cy) in enumerate(candidates):
        if idx in excluded:
            continue
        d = _point_distance(px, py, cx, cy)
        if d < best_d:
            best_d = d
            best_idx = idx
    return best_idx


def _choose_initial_medoid_indices(
    stations: Sequence[BaseStation],
    k: int,
    candidates: Sequence[Tuple[float, float]],
    priority_distance_weights: Dict[int, float],
    rng: random.Random,
) -> List[int]:
    """Station-driven k-medoids++ initialization.

    Classic k-means++ probability is computed in STATION space (so we put
    initial medoids near dense/important station clusters), then each chosen
    station is snapped to its nearest un-used candidate node on the road.
    This is far more robust than sampling in candidate space alone, which
    can leave medoids stranded where no stations live.
    """
    chosen: List[int] = []
    chosen_set: set = set()
    station_list = list(stations)

    first_station = rng.choice(station_list)
    first_idx = _nearest_candidate_index(
        first_station.x, first_station.y, candidates, chosen_set
    )
    chosen.append(first_idx)
    chosen_set.add(first_idx)

    while len(chosen) < k:
        chosen_points = [candidates[i] for i in chosen]
        distance_squares: List[float] = []
        for station in station_list:
            w = priority_distance_weights.get(station.priority, 1.0)
            min_d = min(
                _point_distance(station.x, station.y, p[0], p[1])
                for p in chosen_points
            ) * w
            distance_squares.append(min_d * min_d)

        total = sum(distance_squares)
        if total <= 0:
            pick_station = rng.choice(station_list)
        else:
            threshold = rng.random() * total
            cumulative = 0.0
            pick_station = station_list[0]
            for station, d2 in zip(station_list, distance_squares):
                cumulative += d2
                if cumulative >= threshold:
                    pick_station = station
                    break

        next_idx = _nearest_candidate_index(
            pick_station.x, pick_station.y, candidates, chosen_set
        )
        if next_idx < 0:
            for idx in range(len(candidates)):
                if idx not in chosen_set:
                    next_idx = idx
                    break
        chosen.append(next_idx)
        chosen_set.add(next_idx)
    return chosen


def assign_clusters_by_points(
    stations: Sequence[BaseStation],
    center_points: Sequence[Tuple[float, float]],
) -> List[List[BaseStation]]:
    """Assign each station to the nearest center by raw Euclidean distance.

    Priority weights are a constant multiplier per station, so the argmin over
    candidate centers is unaffected -- plain Euclidean is both correct and
    faster here.
    """
    assignments: List[List[BaseStation]] = [[] for _ in center_points]
    for station in stations:
        best_idx = 0
        best_d = float("inf")
        for idx, (cx, cy) in enumerate(center_points):
            d = _point_distance(station.x, station.y, cx, cy)
            if d < best_d:
                best_d = d
                best_idx = idx
        assignments[best_idx].append(station)
    return assignments


def run_priority_kmedoids(
    stations: Sequence[BaseStation],
    k: int,
    candidates: Sequence[Tuple[float, float]],
    candidate_names: Optional[Sequence[str]] = None,
    priority_distance_weights: Optional[Dict[int, float]] = None,
    max_iterations: int = 50,
    seed: int = 7,
) -> List[StopPointCluster]:
    """Priority-weighted K-Medoids over a discrete candidate set (e.g. road nodes).

    Each cluster center is forced to be one of the provided candidate points,
    guaranteeing the center is a real, reachable location.

    Objective: min sum_k sum_{i in C_k} w_{p_i} * ||x_i - m_k||
    where m_k is drawn from `candidates`.
    """
    if priority_distance_weights is None:
        priority_distance_weights = dict(DEFAULT_PRIORITY_DISTANCE_WEIGHTS)
    if not stations:
        raise ValueError("stations cannot be empty")
    if k <= 0:
        raise ValueError("k must be positive")
    if k > len(stations):
        raise ValueError("k cannot be greater than the number of stations")
    if len(candidates) < k:
        raise ValueError("candidates must contain at least k points")

    rng = random.Random(seed)
    medoid_indices = _choose_initial_medoid_indices(
        stations, k, candidates, priority_distance_weights, rng
    )

    for _ in range(max_iterations):
        medoid_points = [candidates[i] for i in medoid_indices]
        assignments = assign_clusters_by_points(stations, medoid_points)

        # Update: pick best candidate per cluster, avoiding collisions.
        used: set = set()
        new_indices: List[int] = [-1] * k

        order = sorted(range(k), key=lambda i: -len(assignments[i]))
        for cluster_idx in order:
            members = assignments[cluster_idx]
            if members:
                best_idx, _ = _best_medoid_for_members(
                    members, candidates, priority_distance_weights, forbidden=used
                )
                if best_idx < 0:
                    best_idx = medoid_indices[cluster_idx]
            else:
                far_idx = medoid_indices[cluster_idx]
                far_dist = -1.0
                for cand_idx, cand in enumerate(candidates):
                    if cand_idx in used:
                        continue
                    min_d = min(
                        _point_distance(cand[0], cand[1],
                                        candidates[c][0], candidates[c][1])
                        for c in medoid_indices if c != -1
                    )
                    if min_d > far_dist:
                        far_dist = min_d
                        far_idx = cand_idx
                best_idx = far_idx
            new_indices[cluster_idx] = best_idx
            used.add(best_idx)

        if new_indices == medoid_indices:
            break
        medoid_indices = new_indices

    final_points = [candidates[i] for i in medoid_indices]
    final_assignments = assign_clusters_by_points(stations, final_points)

    results: List[StopPointCluster] = []
    for cluster_id, (mi, point, members) in enumerate(
        zip(medoid_indices, final_points, final_assignments), start=1
    ):
        cluster = build_cluster_result(cluster_id, point, members, priority_distance_weights)
        cluster.medoid_index = mi
        if candidate_names is not None and 0 <= mi < len(candidate_names):
            cluster.medoid_name = candidate_names[mi]
        results.append(cluster)

    results.sort(key=lambda c: (c.center_x, c.center_y))
    for index, cluster in enumerate(results, start=1):
        cluster.cluster_id = index
    return results
