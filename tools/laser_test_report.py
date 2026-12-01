"""Evaluate the laser looks of the laser test (docs/LASER_CHECK.md, card L4).

Reads a copy of the planner database and copies of the look pictures, and
writes a Markdown report with the criteria K1 to K3:

- K1: the stripe is found and single on the plate and the part;
- K2: the part height from the laser against the caliper value;
- K3: the part shift between looks against the commanded test offsets, and the
  absolute distance between the part centre and the cup axis, raw and with the
  plate correction of the run applied (translation only).

The part outline is the largest yellow blob left of the plate edge, fitted
with an ellipse; this suits the yellow Chips_v2 part of the first test only.

Runs in ``.venv-camera`` (OpenCV), from the repository root:

    .venv-camera\\Scripts\\python.exe tools\\laser_test_report.py ^
        --database tmp\\laser_check\\db\\planner.sqlite3 ^
        --assets tmp\\laser_looks --disk-mm 9.0 ^
        --output artifacts\\laser_test\\report-2026-11-26.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from robot_planner import laser_line  # noqa: E402
from robot_planner.charuco_worker import projection_distortion  # noqa: E402
from robot_planner.laser_service import analyze_capture  # noqa: E402
from robot_planner.touch_calibration import (  # noqa: E402
    controller_to_model,
    model_to_controller,
)

# Image columns right of this are beside the plate in the first test's view.
PLATE_EDGE_U = 815
# Yellow in OpenCV HSV (hue 0..180); the stripe over yellow turns orange.
YELLOW_LOW = (8, 90, 90)
YELLOW_HIGH = (40, 255, 255)


def part_centre_px(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, YELLOW_LOW, YELLOW_HIGH)
    mask[:, PLATE_EDGE_U:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    (u, v), (a, b), _ = cv2.fitEllipse(max(contours, key=cv2.contourArea))
    return np.array([[u, v]]), (a, b)


def evaluate(database: Path, assets: Path, disk_mm: float):
    db = sqlite3.connect(str(database))
    calibration = json.loads(
        db.execute("SELECT value FROM settings WHERE key='laser_calibration'").fetchone()[0]
    )
    corrections = {
        json.loads(p)["asset_id"]: json.loads(p)
        for (p,) in db.execute("SELECT payload FROM events WHERE type='PlateCorrectionApplied'")
    }
    looks = []
    for (payload,) in db.execute(
        "SELECT payload FROM events WHERE type='PhysicalLaserLook' ORDER BY sequence"
    ):
        event = json.loads(payload)
        bundle = assets / f"{event['look_asset_id']}.rgbd"
        if not (bundle / "color.png").is_file():
            looks.append({"offset_mm": event["offset_mm"], "missing": str(bundle)})
            continue
        report = json.loads((bundle / "report.json").read_text(encoding="utf-8"))
        intrinsic = report.get("projection_intrinsic") or report["intrinsics"]["rgb_intrinsic"]
        distortion, _ = projection_distortion(report)
        tcp_mm = event["tcp"]["controller_pose_raw"]["xyz_mm"]
        analysis = analyze_capture(
            bundle, calibration, {"camera_to_base": event["camera_to_base"], "tcp_controller_mm": tcp_mm}
        )
        surface = analysis.get("surface_base_z_m")
        # Heights along the stripe over the part, relative to the surface.
        image = cv2.imread(str(bundle / "color.png"))
        line = laser_line.detect_line(image[:, :, ::-1].copy())
        pixels = line["points_px"]
        matrix = np.asarray(event["camera_to_base"])
        rotation, translation = matrix[:3, :3], matrix[:3, 3]
        base = laser_line.triangulate(pixels, intrinsic, distortion, calibration["plane_camera"])
        base = base @ rotation.T + translation
        found = part_centre_px(image)
        look = {
            "offset_mm": event["offset_mm"],
            "line_found": analysis["line_found"],
            "second_line_fraction": analysis["second_line_fraction"],
            "surface_z_mm": None if surface is None else surface * 1000,
        }
        if found is not None and surface is not None:
            centre_px, axes = found
            u0 = centre_px[0, 0]
            radius = max(axes) / 2
            over = (np.abs(pixels[:, 0] - u0) < radius * 0.95) & np.isfinite(base[:, 2])
            heights = (base[over, 2] - surface) * 1000
            look["part_points"] = int(over.sum())
            look["disk_mm"] = float(np.median(heights)) if over.any() else None
            look["highest_mm"] = float(np.max(heights)) if over.any() else None
            # The part centre on the plane of the disk top.
            plane_z = surface + disk_mm / 1000
            normal = rotation.T @ np.array([0.0, 0.0, 1.0])
            point = laser_line.triangulate(
                centre_px, intrinsic, distortion, np.r_[normal, plane_z - translation[2]]
            )
            point = (point @ rotation.T + translation)[0]
            tcp = np.array(controller_to_model(tcp_mm))
            look["part_minus_axis_raw_mm"] = list(
                np.array(model_to_controller([point[0] - tcp[0], point[1] - tcp[1], 0.0]))[:2]
            )
            correction = corrections.get(event["source_asset_id"])
            if correction:
                shift = np.array(correction["translation_m"])
                look["part_minus_axis_corrected_mm"] = list(
                    np.array(
                        model_to_controller(
                            [point[0] + shift[0] - tcp[0], point[1] + shift[1] - tcp[1], 0.0]
                        )
                    )[:2]
                )
        looks.append(look)
    return calibration, looks


def markdown(calibration, looks, disk_mm):
    lines = [
        "# Laser test report",
        "",
        f"Laser calibration: RMS {calibration['rms_mm']:.3f} mm, {calibration['count']} points, "
        f"{calibration['sensitivity_mm_per_px']:.3f} mm per px, tilt {calibration['tilt_deg']:.2f} deg.",
        f"Caliper height of the part disk: {disk_mm:.1f} mm.",
        "",
        "| Offset (mm) | Stripe | Second line | Surface Z (mm) | Disk (mm) | Highest (mm) | Part - axis raw (mm) | Part - axis corrected (mm) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def fmt(value, digits=2):
        if value is None:
            return "-"
        if isinstance(value, (list, tuple)):
            return ", ".join(f"{v:.{digits}f}" for v in value)
        return f"{value:.{digits}f}"

    for look in looks:
        if "missing" in look:
            lines.append(f"| {fmt(look['offset_mm'], 1)} | picture missing | | | | | | |")
            continue
        lines.append(
            f"| {fmt(look['offset_mm'], 1)} | {'yes' if look['line_found'] else 'no'} | "
            f"{look['second_line_fraction']:.2f} | {fmt(look['surface_z_mm'])} | {fmt(look.get('disk_mm'))} | "
            f"{fmt(look.get('highest_mm'))} | {fmt(look.get('part_minus_axis_raw_mm'))} | "
            f"{fmt(look.get('part_minus_axis_corrected_mm'))} |"
        )
    usable = [look for look in looks if look.get("part_minus_axis_raw_mm") is not None]
    zero = next((look for look in usable if look["offset_mm"] == [0.0, 0.0]), None)
    lines += ["", "K3, shift between looks against the commanded offset (controller X, Y):", ""]
    if zero is None:
        lines.append("No look with offset 0; K3 not evaluated.")
    else:
        reference = np.array(zero["part_minus_axis_raw_mm"])
        worst = 0.0
        for look in usable:
            measured = np.array(look["part_minus_axis_raw_mm"]) - reference
            expected = -np.array(look["offset_mm"])
            error = measured - expected
            worst = max(worst, float(np.max(np.abs(error))))
            lines.append(
                f"- offset {fmt(look['offset_mm'], 1)}: measured shift {fmt(list(measured))}, "
                f"expected {fmt(list(expected))}, error {fmt(list(error))}"
            )
        lines.append("")
        lines.append(f"Largest error {worst:.2f} mm; K3 limit 1.0 mm: {'met' if worst <= 1.0 else 'not met'}.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--disk-mm", type=float, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    calibration, looks = evaluate(args.database, args.assets, args.disk_mm)
    text = markdown(calibration, looks, args.disk_mm)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
