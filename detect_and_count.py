"""Real-time Vehicle Direction Detection and Counting using YOLOv8 + ByteTrack."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import imutils
import numpy as np
from ultralytics import YOLO

from src.geometry import (
    CountingLine,
    Point,
    check_line_crossing,
    classify_direction,
    parse_counting_lines,
    point_in_polygon,
)

FONT = cv2.FONT_HERSHEY_SIMPLEX

# Distinct BGR colors for tracks and direction labels
COLOR_INBOUND = (0, 200, 255)   # Amber/Gold
COLOR_OUTBOUND = (80, 220, 100)  # Emerald Green
COLOR_NEUTRAL = (230, 180, 60)   # Sky Blue
COLOR_ROI = (255, 190, 0)


def scale_point(pt: Point, src_size: Tuple[int, int], dst_size: Tuple[int, int]) -> Point:
    """Scale (x, y) point from src_size (w, h) to dst_size (w, h)."""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    if src_w <= 0 or src_h <= 0 or (src_w == dst_w and src_h == dst_h):
        return pt
    return (int(round(pt[0] * dst_w / src_w)), int(round(pt[1] * dst_h / src_h)))


def load_roi_and_lines(
    config_path: Optional[str],
    frame_width: int,
    frame_height: int,
) -> Tuple[List[Point], List[CountingLine]]:
    """Load ROI polygon and counting lines from JSON, or create a sensible default."""
    if config_path and Path(config_path).exists():
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        src_size_cfg = cfg.get("frame_size", {})
        src_w = int(src_size_cfg.get("width", frame_width))
        src_h = int(src_size_cfg.get("height", frame_height))
        src_size = (src_w, src_h)
        dst_size = (frame_width, frame_height)

        polygon = [
            scale_point((int(p[0]), int(p[1])), src_size, dst_size)
            for p in cfg.get("roi_polygon", [])
        ]
        raw_lines = parse_counting_lines(cfg.get("counting_lines", []))
        lines = [
            CountingLine(
                name=line.name,
                p1=scale_point(line.p1, src_size, dst_size),
                p2=scale_point(line.p2, src_size, dst_size),
                positive_label=line.positive_label,
                negative_label=line.negative_label,
            )
            for line in raw_lines
        ]
        if lines:
            return polygon, lines

    # Fallback: single horizontal full-width counting line at 62% frame height
    y_line = int(frame_height * 0.62)
    default_line = CountingLine(
        name="Main Gate",
        p1=(40, y_line),
        p2=(frame_width - 40, y_line),
        positive_label="Inbound",
        negative_label="Outbound",
    )
    return [], [default_line]


def draw_label_pill(
    canvas: np.ndarray,
    text: str,
    origin: Point,
    bg_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = (20, 20, 20),
    font_scale: float = 0.5,
) -> None:
    """Draw a compact filled pill label above or at origin (x, y)."""
    (tw, th), baseline = cv2.getTextSize(text, FONT, font_scale, 1)
    x, y = origin
    x1 = max(0, x)
    y1 = max(0, y - th - baseline - 6)
    x2 = min(canvas.shape[1] - 1, x1 + tw + 10)
    y2 = min(canvas.shape[0] - 1, y1 + th + baseline + 6)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), bg_color, -1)
    cv2.putText(canvas, text, (x1 + 5, y2 - baseline - 2), FONT, font_scale, text_color, 1, cv2.LINE_AA)


def draw_dashboard(
    canvas: np.ndarray,
    total_count: int,
    counting_lines: Sequence[CountingLine],
    line_counts: Dict[str, Dict[str, int]],
    class_counts: Dict[str, int],
    active_tracks: int,
    fps: float,
) -> None:
    """Render a semi-transparent analytics summary panel in the top-left corner."""
    rows: List[Tuple[str, Tuple[int, int, int]]] = [
        ("DIRECTION DETECTION & COUNTING", (255, 255, 255)),
        (f"Total Counted: {total_count}  |  Active: {active_tracks}  |  FPS: {fps:.1f}", (0, 220, 255)),
    ]
    for line in counting_lines:
        counts = line_counts[line.name]
        pos_val = counts.get(line.positive_label, 0)
        neg_val = counts.get(line.negative_label, 0)
        if pos_val > 0 and neg_val == 0:
            line_summary = f"{line.name} ({line.positive_label}): {pos_val}"
        elif neg_val > 0 and pos_val == 0:
            line_summary = f"{line.name} ({line.negative_label}): {neg_val}"
        else:
            line_summary = (
                f"{line.name}: {line.positive_label}={pos_val}, {line.negative_label}={neg_val}"
            )
        rows.append((line_summary, (180, 245, 180)))

    if class_counts:
        cls_text = " | ".join(f"{k}: {v}" for k, v in sorted(class_counts.items()))
        rows.append((f"Classes -> {cls_text}", (220, 220, 220)))

    panel_w = 480
    panel_h = 22 + len(rows) * 24
    overlay = canvas.copy()
    cv2.rectangle(overlay, (14, 14), (14 + panel_w, 14 + panel_h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)
    cv2.rectangle(canvas, (14, 14), (14 + panel_w, 14 + panel_h), (70, 90, 110), 1)

    for i, (text, color) in enumerate(rows):
        scale = 0.56 if i == 0 else 0.50
        thickness = 2 if i == 0 else 1
        cv2.putText(canvas, text, (26, 40 + i * 24), FONT, scale, color, thickness, cv2.LINE_AA)


def process_video(args: argparse.Namespace) -> Dict[str, object]:
    """Run YOLOv8 tracking, direction estimation, and line-crossing counting on a video."""
    source_str = str(args.source)
    source: object = int(source_str) if source_str.isdigit() else source_str

    if not isinstance(source, int) and not Path(source_str).exists():
        raise FileNotFoundError(f"Input video not found: {source_str}")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source_str}")

    writer: Optional[cv2.VideoWriter] = None
    model = YOLO(args.model)

    trajectories: Dict[int, Deque[Point]] = defaultdict(lambda: deque(maxlen=args.trail_length))
    counted_ids: Dict[str, Set[int]] = defaultdict(set)
    line_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    class_counts: Dict[str, int] = defaultdict(int)
    track_crossing_tag: Dict[int, str] = {}
    line_flash_frames: Dict[str, int] = defaultdict(int)

    snapshot_targets = set(args.snapshot_frames or [])
    snapshot_dir = Path(args.snapshot_dir) if args.snapshot_dir else None
    if snapshot_dir and snapshot_targets:
        snapshot_dir.mkdir(parents=True, exist_ok=True)

    frame_idx = 0
    total_count = 0
    start_time = time.perf_counter()
    roi_polygon: List[Point] = []
    counting_lines: List[CountingLine] = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if args.width > 0:
                frame = imutils.resize(frame, width=args.width)

            frame_h, frame_w = frame.shape[:2]
            if frame_idx == 0:
                roi_polygon, counting_lines = load_roi_and_lines(args.config, frame_w, frame_h)
                if args.output:
                    out_path = Path(args.output)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    src_fps = cap.get(cv2.CAP_PROP_FPS)
                    fps_out = src_fps if src_fps and src_fps > 0 else 25.0
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_path), fourcc, fps_out, (frame_w, frame_h))

            results = model.track(
                frame,
                persist=True,
                tracker=args.tracker,
                conf=args.conf,
                classes=args.classes,
                verbose=False,
            )

            canvas = frame.copy()

            # Draw ROI polygon if configured and enabled
            if roi_polygon and len(roi_polygon) >= 3 and not args.ignore_roi_polygon:
                pts_np = np.array(roi_polygon, dtype=np.int32)
                roi_overlay = canvas.copy()
                cv2.fillPoly(roi_overlay, [pts_np], COLOR_ROI)
                cv2.addWeighted(roi_overlay, 0.10, canvas, 0.90, 0, canvas)
                cv2.polylines(canvas, [pts_np], isClosed=True, color=COLOR_ROI, thickness=2, lineType=cv2.LINE_AA)

            active_tracks = 0
            boxes = results[0].boxes if results else None
            if boxes is not None and boxes.id is not None:
                xyxy_list = boxes.xyxy.cpu().numpy()
                track_ids = boxes.id.int().cpu().tolist()
                cls_ids = boxes.cls.int().cpu().tolist()
                confs = boxes.conf.cpu().tolist()
                names = results[0].names

                for box, track_id, cls_id, conf in zip(xyxy_list, track_ids, cls_ids, confs):
                    x1, y1, x2, y2 = map(int, box)
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    centroid = (cx, cy)

                    if roi_polygon and not args.ignore_roi_polygon:
                        if not point_in_polygon(centroid, roi_polygon):
                            continue

                    active_tracks += 1
                    trajectories[track_id].append(centroid)
                    direction_label, (dx, dy) = classify_direction(trajectories[track_id])
                    class_name = str(names.get(cls_id, cls_id))

                    # Check directional crossings against all configured lines
                    if len(trajectories[track_id]) >= 2:
                        prev_pt = trajectories[track_id][-2]
                        curr_pt = trajectories[track_id][-1]
                        for line in counting_lines:
                            if track_id in counted_ids[line.name]:
                                continue
                            crossed = check_line_crossing(prev_pt, curr_pt, line)
                            if crossed is not None:
                                counted_ids[line.name].add(track_id)
                                line_counts[line.name][crossed] += 1
                                class_counts[class_name] += 1
                                total_count += 1
                                track_crossing_tag[track_id] = crossed
                                line_flash_frames[line.name] = 8

                    # Choose track color based on motion/crossing direction
                    tag = track_crossing_tag.get(track_id)
                    if tag in ("Inbound", "Southbound") or direction_label in ("S", "SE", "SW"):
                        color = COLOR_INBOUND
                    elif tag in ("Outbound", "Northbound") or direction_label in ("N", "NE", "NW"):
                        color = COLOR_OUTBOUND
                    else:
                        color = COLOR_NEUTRAL

                    # Draw bounding box and centroid
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
                    cv2.circle(canvas, centroid, 4, color, -1, cv2.LINE_AA)

                    # Draw motion trajectory trail and direction vector arrow
                    pts = list(trajectories[track_id])
                    if len(pts) >= 2:
                        cv2.polylines(
                            canvas,
                            [np.array(pts, dtype=np.int32)],
                            isClosed=False,
                            color=color,
                            thickness=2,
                            lineType=cv2.LINE_AA,
                        )
                    if direction_label != "Stationary":
                        norm = max(1.0, float(np.hypot(dx, dy)))
                        arrow_end = (int(cx + dx / norm * 28), int(cy + dy / norm * 28))
                        cv2.arrowedLine(canvas, centroid, arrow_end, (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.35)

                    label_parts = [f"#{track_id} {class_name}", direction_label]
                    if tag:
                        label_parts.append(tag)
                    elif args.show_conf:
                        label_parts.append(f"{conf:.2f}")
                    draw_label_pill(canvas, " | ".join(label_parts), (x1, y1), color)

            # Draw counting lines and per-line count badges
            for line in counting_lines:
                flashing = line_flash_frames[line.name] > 0
                if flashing:
                    line_flash_frames[line.name] -= 1
                line_color = (255, 255, 255) if flashing else (0, 220, 255)
                cv2.line(canvas, line.p1, line.p2, line_color, 4 if flashing else 3, cv2.LINE_AA)

                mid = line.midpoint()
                nx, ny = line.unit_normal()
                arrow_tip = (int(round(mid[0] + nx * 36)), int(round(mid[1] + ny * 36)))
                cv2.arrowedLine(canvas, mid, arrow_tip, (0, 255, 128), 2, cv2.LINE_AA, tipLength=0.35)

                pos_c = line_counts[line.name].get(line.positive_label, 0)
                neg_c = line_counts[line.name].get(line.negative_label, 0)
                badge = f"{line.name}: +{pos_c} / -{neg_c}"
                badge_x = min(line.p1[0], line.p2[0])
                badge_y = min(line.p1[1], line.p2[1]) - 8
                draw_label_pill(canvas, badge, (badge_x, badge_y), (30, 30, 30), line_color, font_scale=0.52)

            elapsed = max(1e-6, time.perf_counter() - start_time)
            avg_fps = (frame_idx + 1) / elapsed
            draw_dashboard(
                canvas,
                total_count=total_count,
                counting_lines=counting_lines,
                line_counts=line_counts,
                class_counts=class_counts,
                active_tracks=active_tracks,
                fps=avg_fps,
            )

            if writer is not None:
                writer.write(canvas)

            if snapshot_dir and frame_idx in snapshot_targets:
                snap_path = snapshot_dir / f"frame_{frame_idx:04d}.jpg"
                cv2.imwrite(str(snap_path), canvas)

            if args.show:
                cv2.imshow("Direction Detection and Counting", canvas)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                    break

            frame_idx += 1
            if args.max_frames and frame_idx >= args.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    elapsed_total = max(1e-6, time.perf_counter() - start_time)
    summary: Dict[str, object] = {
        "source": source_str,
        "model": args.model,
        "frames_processed": frame_idx,
        "elapsed_seconds": round(elapsed_total, 2),
        "average_fps": round(frame_idx / elapsed_total, 2),
        "total_counted": total_count,
        "line_counts": {name: dict(counts) for name, counts in line_counts.items()},
        "class_counts": dict(class_counts),
    }

    if args.save_summary:
        summary_path = Path(args.save_summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect, track, and count objects with movement direction estimation."
    )
    parser.add_argument("--source", default="inference/vehicles.mp4", help="Video path or camera index.")
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics YOLO weights path or model name.")
    parser.add_argument("--tracker", default="bytetrack.yaml", help="Ultralytics tracker configuration.")
    parser.add_argument("--config", default="roi_config.json", help="Path to ROI/counting-line JSON config.")
    parser.add_argument("--output", default="output/result.mp4", help="Output annotated video path (empty to disable).")
    parser.add_argument("--save-summary", default="output/summary.json", help="Path to write JSON counting summary.")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold.")
    parser.add_argument(
        "--classes",
        type=int,
        nargs="+",
        default=[2, 3, 5, 7],
        help="COCO class IDs to track (default: 2=car, 3=motorcycle, 5=bus, 7=truck).",
    )
    parser.add_argument("--width", type=int, default=1280, help="Resize frame width (0 keeps original resolution).")
    parser.add_argument("--trail-length", type=int, default=25, help="Number of trajectory points to retain per track.")
    parser.add_argument("--ignore-roi-polygon", action="store_true", help="Ignore roi_polygon filter if present.")
    parser.add_argument("--show-conf", action="store_true", help="Include detection confidence in track labels.")
    parser.add_argument("--show", action="store_true", help="Display real-time OpenCV preview window.")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame limit for quick runs (0 = full video).")
    parser.add_argument("--snapshot-dir", default="", help="Optional directory to save specific frame snapshots.")
    parser.add_argument(
        "--snapshot-frames",
        type=int,
        nargs="*",
        default=[],
        help="Frame indices to save into --snapshot-dir.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    summary_result = process_video(parse_args())
    print(json.dumps(summary_result, indent=2))
