"""Geometry, direction classification, and line-crossing utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

Point = Tuple[int, int]
FloatPoint = Tuple[float, float]


@dataclass(frozen=True)
class CountingLine:
    """A finite directional counting gate defined by two endpoints."""

    name: str
    p1: Point
    p2: Point
    positive_label: str = "Inbound"
    negative_label: str = "Outbound"

    def midpoint(self) -> Point:
        """Return integer midpoint of the counting line."""
        return ((self.p1[0] + self.p2[0]) // 2, (self.p1[1] + self.p2[1]) // 2)

    def unit_normal(self) -> FloatPoint:
        """Return the unit normal vector pointing toward the positive cross-product side.

        In image coordinates (x right, y down), for vector d = p2 - p1,
        cross(d, v) = d.x * v.y - d.y * v.x > 0 when v points along (-d.y, d.x).
        """
        dx = float(self.p2[0] - self.p1[0])
        dy = float(self.p2[1] - self.p1[1])
        length = math.hypot(dx, dy)
        if length == 0.0:
            return (0.0, 0.0)
        return (-dy / length, dx / length)


def cross_product(a: FloatPoint, b: FloatPoint, c: FloatPoint) -> float:
    """Compute 2D cross product (b - a) x (c - a)."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: FloatPoint, b: FloatPoint, c: FloatPoint, eps: float = 1e-9) -> bool:
    """Return True if point c lies on bounding box of segment ab."""
    return (
        min(a[0], b[0]) - eps <= c[0] <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= c[1] <= max(a[1], b[1]) + eps
    )


def segments_intersect(
    a1: FloatPoint, a2: FloatPoint, b1: FloatPoint, b2: FloatPoint, eps: float = 1e-9
) -> bool:
    """Return True if closed segments a1-a2 and b1-b2 intersect."""
    d1 = cross_product(b1, b2, a1)
    d2 = cross_product(b1, b2, a2)
    d3 = cross_product(a1, a2, b1)
    d4 = cross_product(a1, a2, b2)

    if ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and (
        (d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)
    ):
        return True

    if abs(d1) <= eps and _on_segment(b1, b2, a1, eps):
        return True
    if abs(d2) <= eps and _on_segment(b1, b2, a2, eps):
        return True
    if abs(d3) <= eps and _on_segment(a1, a2, b1, eps):
        return True
    if abs(d4) <= eps and _on_segment(a1, a2, b2, eps):
        return True

    return False


def check_line_crossing(
    prev_pt: FloatPoint,
    curr_pt: FloatPoint,
    line: CountingLine,
    eps: float = 1e-6,
) -> Optional[str]:
    """Check whether movement from prev_pt to curr_pt crosses a finite counting line.

    Returns:
        line.positive_label if crossing from negative side to positive side,
        line.negative_label if crossing from positive side to negative side,
        or None if no crossing occurred.
    """
    if prev_pt == curr_pt:
        return None

    prev_side = cross_product(line.p1, line.p2, prev_pt)
    curr_side = cross_product(line.p1, line.p2, curr_pt)

    # Require strict sign change (or moving onto/across) so stationary points don't trigger.
    if prev_side <= eps and curr_side > eps:
        if segments_intersect(prev_pt, curr_pt, line.p1, line.p2):
            return line.positive_label
    elif prev_side >= -eps and curr_side < -eps:
        if segments_intersect(prev_pt, curr_pt, line.p1, line.p2):
            return line.negative_label

    return None


def classify_direction(
    trajectory: Sequence[FloatPoint],
    min_displacement: float = 6.0,
    lookback: int = 8,
) -> Tuple[str, Tuple[float, float]]:
    """Classify the 8-way compass/screen direction from a trajectory of (x, y) centroids.

    In image coordinates, +x is East (Right) and +y is South (Down).

    Returns:
        (direction_label, (dx, dy)) where direction_label is one of:
        'Stationary', 'N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'.
    """
    if len(trajectory) < 2:
        return "Stationary", (0.0, 0.0)

    start_idx = max(0, len(trajectory) - lookback)
    x0, y0 = trajectory[start_idx]
    x1, y1 = trajectory[-1]
    dx = float(x1 - x0)
    dy = float(y1 - y0)

    if math.hypot(dx, dy) < min_displacement:
        return "Stationary", (dx, dy)

    # Convert image y-down to standard mathematical y-up angle for intuitive compass sectors.
    angle_deg = math.degrees(math.atan2(-dy, dx))
    # Map angle in [-180, 180] to 8 sectors centered on E (0 deg), NE (45 deg), N (90 deg), ...
    sectors = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    idx = int(((angle_deg + 22.5) % 360.0) // 45.0)
    return sectors[idx], (dx, dy)


def point_in_polygon(point: FloatPoint, polygon: Sequence[Point]) -> bool:
    """Return True if point is inside or on the boundary of polygon using ray casting."""
    if len(polygon) < 3:
        return True

    px, py = point
    n = len(polygon)

    # Boundary check first so edge points are consistently treated as inside.
    for i in range(n):
        a = polygon[i]
        b = polygon[(i + 1) % n]
        if abs(cross_product(a, b, point)) <= 1e-6 and _on_segment(a, b, point, 1e-6):
            return True

    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / ((yj - yi) if (yj - yi) != 0 else 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i

    return inside


def parse_counting_lines(raw_lines: Iterable[dict]) -> List[CountingLine]:
    """Parse counting line dictionaries loaded from JSON into CountingLine objects."""
    lines: List[CountingLine] = []
    for idx, item in enumerate(raw_lines, start=1):
        p1 = (int(item["p1"][0]), int(item["p1"][1]))
        p2 = (int(item["p2"][0]), int(item["p2"][1]))
        lines.append(
            CountingLine(
                name=str(item.get("name", f"Line {idx}")),
                p1=p1,
                p2=p2,
                positive_label=str(item.get("positive_label", "Inbound")),
                negative_label=str(item.get("negative_label", "Outbound")),
            )
        )
    return lines
