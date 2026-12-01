"""Build a runtime URDF view without mutating an immutable robot package."""

from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET


def tool_transform(tcp_mm_deg: list[float]) -> tuple[list[float], list[float]]:
    """Convert ESTUN X/Y/Z/A/B/C into URDF XYZ and roll/pitch/yaw."""
    if not isinstance(tcp_mm_deg, list) or len(tcp_mm_deg) != 6:
        raise ValueError("TOOL_TCP_INVALID")
    values = [float(value) for value in tcp_mm_deg]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("TOOL_TCP_INVALID")
    x, y, z, a, b, c = values
    return [x / 1000.0, y / 1000.0, z / 1000.0], [
        math.radians(c),
        math.radians(b),
        math.radians(a),
    ]


def build_runtime_urdf(
    model_directory: Path,
    flange_link: str,
    tool_profile: dict | None = None,
) -> str:
    """Return URDF XML with an optional active TCP frame."""
    root = ET.fromstring((Path(model_directory) / "robot.urdf").read_bytes())
    for joint in list(root.findall("joint")):
        if joint.attrib.get("name") == "active_tool_tcp_fixed":
            root.remove(joint)
    for link in list(root.findall("link")):
        if link.attrib.get("name") == "active_tcp":
            root.remove(link)
    if tool_profile:
        xyz, rpy = tool_transform(tool_profile["tcp_mm_deg"])
        ET.SubElement(root, "link", {"name": "active_tcp"})
        joint = ET.SubElement(
            root,
            "joint",
            {"name": "active_tool_tcp_fixed", "type": "fixed"},
        )
        ET.SubElement(joint, "parent", {"link": flange_link})
        ET.SubElement(joint, "child", {"link": "active_tcp"})
        ET.SubElement(
            joint,
            "origin",
            {
                "xyz": " ".join(format(value, ".12g") for value in xyz),
                "rpy": " ".join(format(value, ".12g") for value in rpy),
            },
        )
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def rewrite_mesh_urls(urdf: str) -> str:
    """Use one package URI namespace for browser and Foxglove assets."""
    root = ET.fromstring(urdf)
    for mesh in root.findall(".//mesh"):
        relative = mesh.attrib.get("filename", "").replace("\\", "/")
        parts = [part for part in relative.split("/") if part]
        if (
            not parts
            or relative.startswith("/")
            or any(part in (".", "..") for part in parts)
            or ":" in parts[0]
        ):
            raise ValueError("ROBOT_MODEL_PATH_INVALID")
        mesh.attrib["filename"] = (
            f"package://robot-planner-model/{'/'.join(parts)}"
        )
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode", xml_declaration=True)
