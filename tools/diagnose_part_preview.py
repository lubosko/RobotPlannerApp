"""Explain why the last part preview did or did not find the learned part.

Reads the planner database and the last preview capture, repeats the detection
and the matching, and prints every candidate with the numbers the decision uses.
It changes nothing and talks to nothing.

Run it with the installed Python, from a window that may read the data
directory (the same elevated window that runs the local server works):

    "C:\\Program Files\\Robot Planner\\python\\python.exe" tools\\diagnose_part_preview.py

An exported capture can be checked without the database.  Point --capture at the
folder that holds `<id>.rgbd`, the sample images, `part_profile.json` and
`cell_inspect_a.json`:

    python tools\\diagnose_part_preview.py --capture recordings\\preview_debug\\<id>

The printed `direct_score` and `polar_score` are exactly the numbers
`PhysicalMoveAll._classify_candidates` used, because it computes them.
"""

import argparse
import json
from pathlib import Path
import shutil
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot_planner.physical import PhysicalMoveAll, PhysicalRunError  # noqa: E402
from robot_planner.rgbd import RgbdError, _components, detect_parts, foreground_map  # noqa: E402


def load_capture(args):
    """Profile, cell, capture and bundle, from the database or from an export."""

    if args.capture:
        folder = args.capture
        if not folder.is_dir():
            raise SystemExit(f"No such capture folder: {folder}")
        bundles = list(folder.glob("*.rgbd"))
        if not bundles:
            raise SystemExit(f"No <id>.rgbd bundle in {folder}")
        bundle = bundles[0]
        asset_id = bundle.name[: -len(".rgbd")]
        profile = json.loads((folder / "part_profile.json").read_text(encoding="utf-8"))
        inspect_a = json.loads((folder / "cell_inspect_a.json").read_text(encoding="utf-8"))
        cell = {"name": "exported cell_inspect_a", "inspect_a": inspect_a}
        capture = {"asset_id": asset_id, "location": "A", "capture": {"timestamp": "exported", "aligned": True}}
        return capture, bundle, profile, cell

    database = sqlite3.connect(f"file:{args.data / 'planner.sqlite3'}?mode=ro", uri=True)
    captures = database.execute(
        # Captures from the Parts view (teaching, limits measurement) are logged
        # as TeachingImageAdded; they are taken at inspect_a like a preview.
        "select payload from events where type in ('PhysicalRgbdCaptured', 'TeachingImageAdded')"
        " order by sequence desc"
    ).fetchall()
    if args.asset:
        captures = [row for row in captures if json.loads(row[0])["asset_id"].startswith(args.asset)]
    if not captures:
        raise SystemExit("No such preview capture in the database")
    capture = json.loads(captures[0][0])
    profiles = [
        (kind, revision, json.loads(payload))
        for kind, revision, payload in database.execute("select kind, revision, payload from profiles")
    ]
    objects = [
        (revision, value)
        for kind, revision, value in profiles
        if kind == "objects" and value.get("status") == "verified"
        and (not args.object or value.get("name") == args.object)
    ]
    cells = [value for kind, _, value in profiles if kind == "cells" and value.get("status") == "verified"]
    if not objects or not cells:
        raise SystemExit("A verified part profile and a verified cell profile are needed")
    bundle = args.data / "assets" / f"{capture['asset_id']}.rgbd"
    return capture, bundle, objects[-1][1], cells[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(r"C:\ProgramData\RobotPlanner"))
    parser.add_argument("--object", help="Part profile name; default: the newest verified one")
    parser.add_argument("--export", type=Path, help="Copy the capture, the samples and the profiles into this folder")
    parser.add_argument("--asset", help="Asset id (or its beginning) of the capture to check; default: the last one")
    parser.add_argument("--capture", type=Path, help="Check one exported capture folder instead of the database")
    args = parser.parse_args()

    capture, bundle, part, cell = load_capture(args)
    print(f"capture {capture['asset_id']} at {capture['capture'].get('timestamp')}, location {capture.get('location')}")
    print(f"bundle {bundle}")
    print(
        f"part '{part['name']}' r{part.get('revision')}: dimensions_mm {part['dimensions_mm']} "
        f"tolerances_mm {part['tolerances_mm']} confidence_min {part['confidence_min']} "
        f"orientations {part.get('orientations')} samples {len(part.get('samples') or [])}"
    )
    print(f"cell '{cell['name']}': detection_region {cell['inspect_a'].get('detection_region')}")

    try:
        detection = detect_parts(
            bundle,
            {"camera_to_base": cell["inspect_a"]["camera_to_base"]},
            cell["inspect_a"].get("detection_region"),
        )
    except RgbdError as error:
        raise SystemExit(f"Detection failed: {error.code}")
    summary = {key: value for key, value in detection.items() if key != "candidates"}
    print(f"detection: {len(detection['candidates'])} candidates, {json.dumps(summary, default=str)[:400]}")

    # Foreground that belongs to no candidate is what makes a scene "uncertain".
    mapping = foreground_map(bundle, cell["inspect_a"].get("detection_region"))
    origin_x, origin_y = mapping["origin"]
    blobs = [pixels for pixels in _components(mapping["foreground"], 1) if len(pixels) < 180]
    blobs.sort(key=len, reverse=True)
    print(
        f"unassigned foreground: {sum(len(pixels) for pixels in blobs)} px in {len(blobs)} blobs "
        f"(the scene is uncertain from 60 px); sizes {[len(pixels) for pixels in blobs[:15]]}"
    )
    for pixels in blobs[:8]:
        ys, xs = pixels[:, 0] + origin_y, pixels[:, 1] + origin_x
        print(
            f"    blob {len(pixels)} px at x {int(xs.min())}..{int(xs.max())} y {int(ys.min())}..{int(ys.max())}"
        )

    asset = {"asset_id": capture["asset_id"], "bundle": bundle, "capture": {"aligned": True}}
    try:
        classification = PhysicalMoveAll._classify_candidates(asset, detection["candidates"], part)
    except PhysicalRunError as error:
        raise SystemExit(f"Matching failed: {error.code}")

    for reference in classification["references"]:
        state = "part located by depth" if reference["located"] else (
            "depth bundle without a part in the ROI" if reference["depth_bundle"] else "no depth bundle"
        )
        print(
            f"sample {reference['asset_id'][:8]}: {state}, roi {[round(value, 3) for value in reference['roi']]}"
            + (f", crop {reference['bbox_px'][2]}x{reference['bbox_px'][3]} px" if reference["located"] else "")
        )
    for entry in classification["candidates"]:
        print(
            f"candidate {entry['candidate_id']}: bbox_px {entry['bbox_px']} clipped {entry['clipped']} "
            f"size_mm {entry['dimensions_mm']} footprint_diameter_mm {entry['footprint_diameter_mm']} "
            f"detection_confidence {entry['detection_confidence']}"
        )
        print(
            f"    size_ok {entry['size_ok']} (rectangle {entry['rectangle_ok']}, disc {entry['disc_ok']}, "
            f"height {entry['height_ok']}) direct_score {entry['direct_score']} polar_score "
            f"{entry['polar_score']} score {entry['score']} -> {entry['verdict']}"
        )
    print(
        f"matches {len(classification['matches'])} uncertain {classification['uncertain_count']} "
        f"unmatched {classification['unmatched_count']} clipped {classification['clipped_count']}"
    )
    print(
        "A candidate matches when its size is inside the tolerance as a rectangle or as a disc, "
        f"both detection confidence and match score reach {part['confidence_min']}, "
        "and the part is not cut by the edge of the detection region."
    )
    for match in classification["matches"]:
        print(f"  match {match['candidate_id']}: match_score {match['match_score']} bbox_px {match['bbox_px']}")

    if args.export:
        # Copies for offline analysis; the originals stay where they are.
        target = args.export / capture["asset_id"]
        target.mkdir(parents=True, exist_ok=True)
        shutil.copytree(bundle, target / bundle.name, dirs_exist_ok=True)
        for sample in part["samples"]:
            asset_id = sample["asset_id"]
            for name in (f"{asset_id}.png", f"sample-{asset_id}.png"):
                source = bundle.parent / name
                if source.exists():
                    shutil.copy2(source, target / f"sample-{asset_id}.png")
                    break
            # The sample depth is what lets the check locate the part inside the
            # hand-drawn ROI; copy it when the account may read it.
            sample_bundle = bundle.parent / f"{asset_id}.rgbd"
            if sample_bundle.is_dir():
                try:
                    shutil.copytree(sample_bundle, target / f"sample-{asset_id}.rgbd", dirs_exist_ok=True)
                except OSError as error:
                    print(f"sample bundle {asset_id} could not be copied: {error}")
        (target / "part_profile.json").write_text(json.dumps(part, indent=2), encoding="utf-8")
        (target / "cell_inspect_a.json").write_text(json.dumps(cell["inspect_a"], indent=2), encoding="utf-8")
        print(f"exported to {target}")


if __name__ == "__main__":
    main()
