"""Shared road-network data: mountain inspection road layout used across tools.

Exports:
- ROAD_NODES, ROAD_PATHS: raw network definition (same layout as uav_map.py).
- build_road_polylines(): interpolated polylines for plotting / nearest lookups.
- nearest_point_on_polyline(), nearest_point_on_roads(): point-to-road queries.
"""

import math
from typing import Dict, List, Sequence, Tuple


Point = Tuple[float, float]


ROAD_NODES: Dict[str, Point] = {
    "A0": (0, 11000),     "A1": (4200, 10600),  "A2": (9000, 10350),  "A3": (14000, 10450),
    "A4": (19500, 10800), "A5": (24800, 10650), "A6": (30100, 9950),  "A7": (36000, 9300),
    "B0": (9800, 0),      "B1": (10000, 2800),  "B2": (10800, 6300),  "B3": (12100, 9800),
    "B4": (14000, 10450), "B5": (15100, 13800), "B6": (15800, 17600), "B7": (16400, 21400),
    "B8": (16800, 24000),
    "C0": (0, 4200),      "C1": (4200, 5200),   "C2": (8600, 7100),   "C3": (12100, 9800),
    "C4": (16500, 12100), "C5": (21200, 14500), "C6": (26000, 16900), "C7": (31500, 19200),
    "C8": (36000, 21000),
    "D0": (0, 18800),     "D1": (4200, 18000),  "D2": (8200, 16800),  "D3": (11800, 15200),
    "D4": (15100, 13800), "D5": (19200, 12600), "D6": (23800, 12200), "D7": (28700, 12800),
    "D8": (34000, 14600), "D9": (36000, 15200),
    "E0": (25500, 0),     "E1": (26800, 2200),  "E2": (28700, 4600),  "E3": (31500, 7200),
    "E4": (33800, 8500),
    "G0": (0, 1700),      "G1": (3600, 2100),   "G2": (7200, 1800),   "G3": (9800, 0),
    "H0": (9800, 0),      "H1": (13200, 1400),  "H2": (17800, 1900),  "H3": (22400, 1300),
    "H4": (25500, 0),
    "J1": (17600, 3400),  "J2": (17000, 5200),  "J3": (16900, 7100),  "J4": (17600, 8800),
    "J5": (18600, 9850),
    "K1": (27300, 6000),  "K2": (25700, 7600),  "K3": (24400, 9300),
    "I0": (25500, 0),     "I1": (28700, 1200),  "I2": (31800, 2300),  "I3": (34200, 1700),
    "I4": (36000, 2400),
    "F1": (6100, 8200),   "F2": (10300, 12900), "F3": (22000, 12300), "F4": (26700, 12800),
    "F5": (28600, 14900), "F6": (9800, 18800),  "F7": (25700, 14200), "F8": (28400, 16500),
    "F9": (5200, 8700),
    "L1": (19300, 22300), "L2": (23000, 23200), "L3": (26700, 22900), "L4": (29600, 21400),
}


ROAD_PATHS: List[List[str]] = [
    ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7"],
    ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"],
    ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"],
    ["D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9"],
    ["E0", "E1", "E2", "E3", "E4", "A7"],
    ["A1", "F1", "B3"],
    ["A2", "F2", "D4"],
    ["A4", "F3", "C5"],
    ["A5", "F4", "F5", "C6"],
    ["D2", "F6", "B6"],
    ["D6", "F7", "F8", "C7"],
    ["C1", "F9", "D1"],
    ["G0", "G1", "G2", "G3"],
    ["H0", "H1", "H2", "H3", "H4"],
    ["I0", "I1", "I2", "I3", "I4"],
    ["H2", "J1", "J2", "J3", "J4", "J5", "A4"],
    ["E2", "K1", "K2", "K3", "A5"],
    ["G2", "B1"],
    ["H2", "B1", "E1"],
    ["I2", "E2"],
    ["B7", "L1", "L2", "L3", "L4", "C7"],
]


def _catmull_rom_interpolate(points: Sequence[Point], steps_per_segment: int) -> List[Point]:
    """Centripetal-style Catmull-Rom interpolation (same formula as uav_map.py)."""
    if len(points) < 2:
        return list(points)
    expanded: List[Point] = [points[0], *points, points[-1]]
    result: List[Point] = []
    for idx in range(1, len(expanded) - 2):
        p0 = expanded[idx - 1]
        p1 = expanded[idx]
        p2 = expanded[idx + 1]
        p3 = expanded[idx + 2]
        for step in range(steps_per_segment):
            t = step / steps_per_segment
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            result.append((x, y))
    result.append(points[-1])
    return result


def build_road_polylines(steps_per_segment: int = 20) -> List[List[Point]]:
    """Return one densely-sampled polyline per road path (for drawing and queries)."""
    polylines: List[List[Point]] = []
    for node_names in ROAD_PATHS:
        anchors = [ROAD_NODES[name] for name in node_names]
        polylines.append(_catmull_rom_interpolate(anchors, steps_per_segment))
    return polylines


def _project_point_onto_segment(
    px: float, py: float,
    ax: float, ay: float,
    bx: float, by: float,
) -> Tuple[float, float, float]:
    """Closest point on segment AB to P, plus squared distance."""
    dx = bx - ax
    dy = by - ay
    seg_len2 = dx * dx + dy * dy
    if seg_len2 <= 1e-12:
        ex, ey = ax, ay
    else:
        t = ((px - ax) * dx + (py - ay) * dy) / seg_len2
        t = max(0.0, min(1.0, t))
        ex = ax + dx * t
        ey = ay + dy * t
    ddx = px - ex
    ddy = py - ey
    return ex, ey, ddx * ddx + ddy * ddy


def nearest_point_on_polyline(
    px: float, py: float,
    polyline: Sequence[Point],
) -> Tuple[Point, float, int]:
    """Return (nearest_point, distance, segment_index) for a single polyline."""
    best_point: Point = polyline[0]
    best_dist2 = float("inf")
    best_seg = 0
    for i in range(len(polyline) - 1):
        ax, ay = polyline[i]
        bx, by = polyline[i + 1]
        ex, ey, d2 = _project_point_onto_segment(px, py, ax, ay, bx, by)
        if d2 < best_dist2:
            best_dist2 = d2
            best_point = (ex, ey)
            best_seg = i
    return best_point, math.sqrt(best_dist2), best_seg


def nearest_point_on_roads(
    px: float, py: float,
    polylines: Sequence[Sequence[Point]],
) -> Tuple[Point, float, int, int]:
    """Return (nearest_point, distance, road_index, segment_index) across all roads."""
    best_point: Point = polylines[0][0]
    best_dist = float("inf")
    best_road = 0
    best_seg = 0
    for road_idx, polyline in enumerate(polylines):
        point, dist, seg = nearest_point_on_polyline(px, py, polyline)
        if dist < best_dist:
            best_dist = dist
            best_point = point
            best_road = road_idx
            best_seg = seg
    return best_point, best_dist, best_road, best_seg
