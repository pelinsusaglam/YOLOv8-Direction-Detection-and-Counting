"""Unit tests for geometry, direction estimation, and line-crossing counting."""

import json
from pathlib import Path

import numpy as np
import pytest

from detect_and_count import load_roi_and_lines, scale_point
from select_roi import render_roi_overlay, save_config
from src.geometry import (
    CountingLine,
    check_line_crossing,
    classify_direction,
    parse_counting_lines,
    point_in_polygon,
    segments_intersect,
)


def test_segments_intersect_basic_and_non_intersecting() -> None:
    assert segments_intersect((0, 0), (10, 10), (0, 10), (10, 0)) is True
    assert segments_intersect((0, 0), (5, 0), (0, 2), (5, 2)) is False
    # Collinear overlapping
    assert segments_intersect((0, 0), (10, 0), (5, 0), (15, 0)) is True
    # Collinear disjoint
    assert segments_intersect((0, 0), (4, 0), (6, 0), (10, 0)) is False


def test_check_line_crossing_directions_and_bounds() -> None:
    line = CountingLine(
        name="Southbound",
        p1=(100, 400),
        p2=(500, 400),
        positive_label="Inbound",
        negative_label="Outbound",
    )
    # Moving downward in image coordinates crosses from negative to positive side
    assert check_line_crossing((250, 380), (250, 420), line) == "Inbound"
    # Moving upward crosses from positive to negative side
    assert check_line_crossing((250, 420), (250, 380), line) == "Outbound"
    # Crossing outside the finite segment x-range [100, 500] must NOT trigger
    assert check_line_crossing((700, 380), (700, 420), line) is None
    # Stationary point must NOT trigger
    assert check_line_crossing((250, 400), (250, 400), line) is None


def test_check_line_crossing_exact_on_line_intermediate() -> None:
    line = CountingLine(name="Gate", p1=(0, 100), p2=(200, 100), positive_label="In", negative_label="Out")
    assert check_line_crossing((50, 90), (50, 100), line) is None
    assert check_line_crossing((50, 100), (50, 110), line) == "In"


def test_classify_direction_8_way() -> None:
    assert classify_direction([(10, 10)])[0] == "Stationary"
    assert classify_direction([(10, 10), (11, 11)])[0] == "Stationary"
    assert classify_direction([(0, 0), (0, 20)])[0] == "S"
    assert classify_direction([(0, 20), (0, 0)])[0] == "N"
    assert classify_direction([(0, 0), (20, 0)])[0] == "E"
    assert classify_direction([(20, 0), (0, 0)])[0] == "W"
    assert classify_direction([(0, 0), (20, 20)])[0] == "SE"
    assert classify_direction([(20, 20), (0, 0)])[0] == "NW"


def test_point_in_polygon() -> None:
    square = [(10, 10), (100, 10), (100, 100), (10, 100)]
    assert point_in_polygon((50, 50), square) is True
    assert point_in_polygon((10, 50), square) is True  # boundary
    assert point_in_polygon((5, 50), square) is False
    assert point_in_polygon((150, 150), square) is False


def test_parse_and_scale_config(tmp_path: Path) -> None:
    cfg_path = tmp_path / "roi_config.json"
    save_config(
        str(cfg_path),
        frame_shape=(720, 1280, 3),
        polygon_points=[(100, 100), (300, 100), (300, 300), (100, 300)],
        counting_lines=[CountingLine("L1", (100, 200), (300, 200), "In", "Out")],
    )
    loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert len(parse_counting_lines(loaded["counting_lines"])) == 1

    poly, lines = load_roi_and_lines(str(cfg_path), frame_width=640, frame_height=360)
    assert poly[0] == (50, 50)
    assert lines[0].p1 == (50, 100)
    assert lines[0].p2 == (150, 100)
    assert scale_point((100, 200), (1280, 720), (1280, 720)) == (100, 200)


def test_render_roi_overlay_preserves_shape() -> None:
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    line = CountingLine("Lane 1", (50, 200), (300, 200))
    rendered = render_roi_overlay(blank, [(40, 40), (600, 40), (600, 320)], [line], mode="line")
    assert rendered.shape == blank.shape
    assert rendered.sum() > 0
