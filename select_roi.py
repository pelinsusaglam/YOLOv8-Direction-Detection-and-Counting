"""Interactive ROI polygon and directional counting-line selector.

Replaces the original Google Colab ROI snippet with a standalone OpenCV tool
supporting both ROI polygon selection and directional counting lines, undo/reset,
and JSON + PNG export.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import imutils
import numpy as np

from src.geometry import CountingLine, Point, parse_counting_lines

FONT = cv2.FONT_HERSHEY_SIMPLEX


def load_video_frame(video_path: str, width: int = 1280, frame_index: int = 0) -> np.ndarray:
    """Load and optionally resize a single frame from a video file."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    try:
        if frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = cap.read()
        if not ret or frame is None:
            raise RuntimeError(f"Failed to read frame {frame_index} from: {video_path}")
        if width > 0:
            frame = imutils.resize(frame, width=width)
        return frame
    finally:
        cap.release()


def draw_counting_line(
    canvas: np.ndarray,
    line: CountingLine,
    color: Tuple[int, int, int] = (0, 220, 255),
    thickness: int = 3,
) -> None:
    """Draw a counting line with endpoints and a directional normal arrow."""
    cv2.line(canvas, line.p1, line.p2, color, thickness, cv2.LINE_AA)
    cv2.circle(canvas, line.p1, 5, (0, 255, 0), -1, cv2.LINE_AA)
    cv2.circle(canvas, line.p2, 5, (0, 140, 255), -1, cv2.LINE_AA)

    mid = line.midpoint()
    nx, ny = line.unit_normal()
    arrow_tip = (int(round(mid[0] + nx * 42)), int(round(mid[1] + ny * 42)))
    cv2.arrowedLine(canvas, mid, arrow_tip, (0, 255, 128), 2, cv2.LINE_AA, tipLength=0.3)

    label = f"{line.name} (+:{line.positive_label} / -:{line.negative_label})"
    (tw, _), _ = cv2.getTextSize(label, FONT, 0.55, 1)
    max_x = max(10, canvas.shape[1] - tw - 12)
    text_x = min(max(10, min(line.p1[0], line.p2[0])), max_x)
    text_y = max(25, min(line.p1[1], line.p2[1]) - 10)
    text_pos = (text_x, text_y)
    cv2.putText(canvas, label, text_pos, FONT, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, label, text_pos, FONT, 0.55, color, 1, cv2.LINE_AA)


def render_roi_overlay(
    base_frame: np.ndarray,
    polygon_points: Sequence[Point],
    counting_lines: Sequence[CountingLine],
    pending_line_start: Point | None = None,
    mode: str | None = None,
) -> np.ndarray:
    """Render ROI polygon, counting lines, and optional interactive HUD onto a frame copy."""
    canvas = base_frame.copy()

    if len(polygon_points) >= 3:
        pts_np = np.array(polygon_points, dtype=np.int32)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [pts_np], (255, 180, 0))
        cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0, canvas)
        cv2.polylines(canvas, [pts_np], isClosed=True, color=(255, 200, 0), thickness=2, lineType=cv2.LINE_AA)
    elif len(polygon_points) == 2:
        cv2.line(canvas, polygon_points[0], polygon_points[1], (255, 200, 0), 2, cv2.LINE_AA)

    for idx, pt in enumerate(polygon_points, start=1):
        cv2.circle(canvas, pt, 5, (0, 0, 255), -1, cv2.LINE_AA)
        pt_label = f"P{idx} {pt}"
        (tw, _), _ = cv2.getTextSize(pt_label, FONT, 0.45, 1)
        tx = min(max(8, pt[0] + 6), max(8, canvas.shape[1] - tw - 8))
        ty = max(18, pt[1] - 6)
        cv2.putText(canvas, pt_label, (tx, ty), FONT, 0.45, (0, 0, 255), 1, cv2.LINE_AA)

    for line in counting_lines:
        draw_counting_line(canvas, line)

    if pending_line_start is not None:
        cv2.circle(canvas, pending_line_start, 6, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"Start {pending_line_start} - click 2nd point",
            (pending_line_start[0] + 8, pending_line_start[1] - 8),
            FONT,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if mode is not None:
        help_lines = [
            f"Mode: {mode.upper()} | [m] toggle mode | [Left-Click] add point",
            "[Right-Click/z] undo | [r] reset | [s/Enter/ESC] save & exit | [q] quit",
        ]
        cv2.rectangle(canvas, (10, 10), (740, 68), (20, 20, 20), -1)
        for i, text in enumerate(help_lines):
            cv2.putText(canvas, text, (20, 32 + i * 24), FONT, 0.55, (240, 240, 240), 1, cv2.LINE_AA)

    return canvas


def save_config(
    output_config_path: str,
    frame_shape: Tuple[int, int, int],
    polygon_points: Sequence[Point],
    counting_lines: Sequence[CountingLine],
) -> None:
    """Persist ROI polygon and counting lines to a JSON file."""
    height, width = frame_shape[:2]
    payload: Dict[str, object] = {
        "frame_size": {"width": width, "height": height},
        "roi_polygon": [[int(x), int(y)] for x, y in polygon_points],
        "counting_lines": [
            {
                "name": line.name,
                "p1": [int(line.p1[0]), int(line.p1[1])],
                "p2": [int(line.p2[0]), int(line.p2[1])],
                "positive_label": line.positive_label,
                "negative_label": line.negative_label,
            }
            for line in counting_lines
        ],
    }
    out_path = Path(output_config_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_interactive_selector(args: argparse.Namespace) -> None:
    """Launch the interactive OpenCV window to annotate ROI polygons and counting lines."""
    base_frame = load_video_frame(args.source, width=args.width, frame_index=args.frame_index)

    polygon_points: List[Point] = []
    counting_lines: List[CountingLine] = []
    pending_line_start: List[Point] = []
    state = {"mode": args.mode}

    if args.load_config and Path(args.load_config).exists():
        cfg = json.loads(Path(args.load_config).read_text(encoding="utf-8"))
        polygon_points.extend((int(p[0]), int(p[1])) for p in cfg.get("roi_polygon", []))
        counting_lines.extend(parse_counting_lines(cfg.get("counting_lines", [])))

    window_name = "ROI & Counting Line Selector"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    def undo_last() -> None:
        if state["mode"] == "line":
            if pending_line_start:
                pending_line_start.clear()
            elif counting_lines:
                counting_lines.pop()
        else:
            if polygon_points:
                polygon_points.pop()

    def mouse_callback(event: int, x: int, y: int, flags: int, param: object) -> None:
        del flags, param
        if event == cv2.EVENT_LBUTTONDOWN:
            pt = (int(x), int(y))
            print(f"[{state['mode']}] Selected point: {pt}")
            if state["mode"] == "polygon":
                polygon_points.append(pt)
            else:
                if not pending_line_start:
                    pending_line_start.append(pt)
                else:
                    p1 = pending_line_start.pop()
                    idx = len(counting_lines) + 1
                    counting_lines.append(
                        CountingLine(
                            name=f"Lane {idx}",
                            p1=p1,
                            p2=pt,
                            positive_label="Inbound",
                            negative_label="Outbound",
                        )
                    )
        elif event == cv2.EVENT_RBUTTONDOWN:
            undo_last()

    cv2.setMouseCallback(window_name, mouse_callback)

    try:
        while True:
            display = render_roi_overlay(
                base_frame,
                polygon_points=polygon_points,
                counting_lines=counting_lines,
                pending_line_start=pending_line_start[0] if pending_line_start else None,
                mode=state["mode"],
            )
            cv2.imshow(window_name, display)
            key = cv2.waitKey(20) & 0xFF

            if key in (27, 13, ord("s")):  # ESC, Enter, or 's'
                clean_export = render_roi_overlay(
                    base_frame,
                    polygon_points=polygon_points,
                    counting_lines=counting_lines,
                    pending_line_start=None,
                    mode=None,
                )
                out_img = Path(args.output_image)
                out_img.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_img), clean_export)
                save_config(args.output_config, base_frame.shape, polygon_points, counting_lines)
                print(f"Saved annotated frame to {out_img}")
                print(f"Saved ROI configuration to {args.output_config}")
                break
            elif key == ord("q"):
                print("Exited without saving.")
                break
            elif key == ord("m"):
                state["mode"] = "polygon" if state["mode"] == "line" else "line"
                pending_line_start.clear()
                print(f"Switched mode to: {state['mode']}")
            elif key == ord("z"):
                undo_last()
            elif key == ord("r"):
                polygon_points.clear()
                counting_lines.clear()
                pending_line_start.clear()
                print("Reset all points and lines.")
    finally:
        cv2.destroyAllWindows()


def render_from_config(args: argparse.Namespace) -> None:
    """Render an annotated ROI preview image directly from an existing JSON config."""
    base_frame = load_video_frame(args.source, width=args.width, frame_index=args.frame_index)
    cfg = json.loads(Path(args.load_config).read_text(encoding="utf-8"))
    polygon_points = [(int(p[0]), int(p[1])) for p in cfg.get("roi_polygon", [])]
    counting_lines = parse_counting_lines(cfg.get("counting_lines", []))

    annotated = render_roi_overlay(
        base_frame,
        polygon_points=polygon_points,
        counting_lines=counting_lines,
        pending_line_start=None,
        mode=None,
    )
    out_img = Path(args.output_image)
    out_img.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img), annotated)
    print(f"Rendered ROI preview to {out_img}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive ROI polygon and directional counting-line selector."
    )
    parser.add_argument(
        "--source",
        default="inference/vehicles.mp4",
        help="Path to input video file.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Resize frame width while preserving aspect ratio (0 keeps original).",
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        default=0,
        help="Frame index to extract for ROI selection.",
    )
    parser.add_argument(
        "--mode",
        choices=("line", "polygon"),
        default="line",
        help="Initial selection mode.",
    )
    parser.add_argument(
        "--output-image",
        default="roi.png",
        help="Path to save the annotated ROI preview image.",
    )
    parser.add_argument(
        "--output-config",
        default="roi_config.json",
        help="Path to save ROI polygon and counting lines JSON.",
    )
    parser.add_argument(
        "--load-config",
        default="",
        help="Optional existing ROI config JSON to preload or render.",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Render --output-image from --load-config headlessly without opening a window.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.render_only:
        if not cli_args.load_config:
            raise ValueError("--render-only requires --load-config")
        render_from_config(cli_args)
    else:
        run_interactive_selector(cli_args)
