"""Portable robot model catalog with defensive package validation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import time
from uuid import uuid4
from typing import Any
import xml.etree.ElementTree as ET
from zipfile import BadZipFile, ZipFile


PACKAGE_SCHEMA = "robot-planner.robot-model/v1"
MODEL_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9.-]{1,79}$")
VERSION_PATTERN = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-[0-9A-Za-z.-]+)?$")
MAX_ENTRIES = 512
MAX_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
MAX_FILE_BYTES = 128 * 1024 * 1024
MAX_COMPRESSION_RATIO = 200


class RobotModelError(ValueError):
    """A package or catalog operation failed validation."""

    def __init__(self, code: str, details: Any | None = None):
        super().__init__(code)
        self.code = code
        self.details = details


@dataclass(frozen=True)
class PackageInspection:
    manifest: dict[str, Any]
    report: dict[str, Any]
    package_hash: str
    paths: tuple[str, ...]


def _json_object(data: bytes, code: str) -> dict[str, Any]:
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RobotModelError(code) from error
    if not isinstance(value, dict):
        raise RobotModelError(code)
    return value


def _safe_member_name(name: str) -> str:
    if "\\" in name or "\x00" in name:
        raise RobotModelError("UNSAFE_PACKAGE_PATH", name)
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(part in ("", ".", "..") for part in path.parts):
        raise RobotModelError("UNSAFE_PACKAGE_PATH", name)
    return path.as_posix()


def _read_member(archive: ZipFile, name: str) -> bytes:
    info = archive.getinfo(name)
    if info.file_size > MAX_FILE_BYTES:
        raise RobotModelError("PACKAGE_FILE_TOO_LARGE", name)
    data = archive.read(info)
    if len(data) != info.file_size:
        raise RobotModelError("PACKAGE_TRUNCATED", name)
    return data


def _checksum_file(data: bytes) -> dict[str, str]:
    checksums: dict[str, str] = {}
    try:
        lines = data.decode("ascii").splitlines()
    except UnicodeDecodeError as error:
        raise RobotModelError("INVALID_CHECKSUM_FILE") from error
    for line in lines:
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not match:
            raise RobotModelError("INVALID_CHECKSUM_FILE")
        name = _safe_member_name(match.group(2))
        if name in checksums:
            raise RobotModelError("DUPLICATE_CHECKSUM", name)
        checksums[name] = match.group(1)
    return checksums


def _float_list(value: Any, length: int, code: str) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise RobotModelError(code)
    result = []
    for item in value:
        if type(item) not in (int, float) or not math.isfinite(item):
            raise RobotModelError(code)
        result.append(float(item))
    return result


def _validate_manifest(manifest: dict[str, Any]) -> None:
    required = {
        "schema_version",
        "model_id",
        "version",
        "manufacturer",
        "model",
        "variant",
        "status",
        "topology",
        "base_link",
        "flange_link",
        "tool_link",
        "joints",
    }
    if not required.issubset(manifest):
        raise RobotModelError("MANIFEST_FIELDS_MISSING", sorted(required - set(manifest)))
    if manifest["schema_version"] != PACKAGE_SCHEMA:
        raise RobotModelError("UNSUPPORTED_PACKAGE_SCHEMA")
    if not isinstance(manifest["model_id"], str) or not MODEL_ID_PATTERN.fullmatch(manifest["model_id"]):
        raise RobotModelError("INVALID_MODEL_ID")
    if not isinstance(manifest["version"], str) or not VERSION_PATTERN.fullmatch(manifest["version"]):
        raise RobotModelError("INVALID_MODEL_VERSION")
    if manifest["status"] not in ("draft", "validated"):
        raise RobotModelError("INVALID_MODEL_STATUS")
    if manifest["topology"] != "serial":
        raise RobotModelError("UNSUPPORTED_TOPOLOGY")
    for field in ("manufacturer", "model", "variant", "base_link", "flange_link", "tool_link"):
        if not isinstance(manifest[field], str) or not manifest[field].strip() or len(manifest[field]) > 160:
            raise RobotModelError("INVALID_MANIFEST_FIELD", field)
    joints = manifest["joints"]
    if not isinstance(joints, list) or not 1 <= len(joints) <= 16:
        raise RobotModelError("INVALID_JOINT_LIST")
    names: set[str] = set()
    for index, joint in enumerate(joints):
        if not isinstance(joint, dict):
            raise RobotModelError("INVALID_JOINT", index)
        required_joint = {"name", "type", "lower", "upper", "velocity"}
        if not required_joint.issubset(joint):
            raise RobotModelError("INVALID_JOINT", index)
        name = joint["name"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise RobotModelError("DUPLICATE_OR_INVALID_JOINT", name)
        names.add(name)
        if joint["type"] not in ("revolute", "prismatic"):
            raise RobotModelError("UNSUPPORTED_JOINT_TYPE", name)
        lower, upper, velocity = (_float_list([joint[key]], 1, "INVALID_JOINT_LIMIT")[0] for key in ("lower", "upper", "velocity"))
        if lower >= upper or velocity <= 0:
            raise RobotModelError("INVALID_JOINT_LIMIT", name)
    allowed_contacts = manifest.get("allowed_contacts", [])
    if not isinstance(allowed_contacts, list) or any(
        not isinstance(pair, list)
        or len(pair) != 2
        or not all(isinstance(link, str) and link for link in pair)
        for pair in allowed_contacts
    ):
        raise RobotModelError("INVALID_ALLOWED_CONTACTS")


def _strip_namespace(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _validate_urdf(data: bytes, manifest: dict[str, Any], paths: set[str]) -> dict[str, Any]:
    upper = data[:4096].upper()
    if b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
        raise RobotModelError("UNSAFE_URDF_XML")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as error:
        raise RobotModelError("INVALID_URDF") from error
    if _strip_namespace(root.tag) != "robot":
        raise RobotModelError("INVALID_URDF")
    links: dict[str, ET.Element] = {}
    joints: dict[str, dict[str, Any]] = {}
    children: dict[str, list[str]] = {}
    child_parent: dict[str, str] = {}
    for element in root:
        tag = _strip_namespace(element.tag)
        if tag == "link":
            name = element.attrib.get("name", "")
            if not name or name in links:
                raise RobotModelError("DUPLICATE_OR_INVALID_LINK", name)
            links[name] = element
        elif tag == "joint":
            name = element.attrib.get("name", "")
            kind = element.attrib.get("type", "")
            parent_element = element.find("parent")
            child_element = element.find("child")
            parent = parent_element.attrib.get("link", "") if parent_element is not None else ""
            child = child_element.attrib.get("link", "") if child_element is not None else ""
            if not name or name in joints or kind not in ("fixed", "revolute", "prismatic") or not parent or not child:
                raise RobotModelError("INVALID_URDF_JOINT", name)
            if child in child_parent:
                raise RobotModelError("BRANCHED_OR_MULTIPARENT_CHAIN", child)
            child_parent[child] = parent
            children.setdefault(parent, []).append(child)
            limit = element.find("limit")
            parsed_limit = None
            if kind != "fixed":
                axis_element = element.find("axis")
                try:
                    axis = [
                        float(value)
                        for value in (
                            axis_element.attrib.get("xyz", "").split()
                            if axis_element is not None
                            else []
                        )
                    ]
                except ValueError as error:
                    raise RobotModelError("INVALID_URDF_AXIS", name) from error
                magnitude_squared = sum(value * value for value in axis)
                if (
                    len(axis) != 3
                    or not all(math.isfinite(value) for value in axis)
                    or not math.isclose(magnitude_squared, 1.0, rel_tol=1e-6, abs_tol=1e-6)
                ):
                    raise RobotModelError("INVALID_URDF_AXIS", name)
                if limit is None:
                    raise RobotModelError("URDF_LIMIT_MISSING", name)
                try:
                    parsed_limit = {
                        "lower": float(limit.attrib["lower"]),
                        "upper": float(limit.attrib["upper"]),
                        "velocity": float(limit.attrib["velocity"]),
                    }
                except (KeyError, ValueError) as error:
                    raise RobotModelError("INVALID_URDF_LIMIT", name) from error
                if not all(math.isfinite(value) for value in parsed_limit.values()):
                    raise RobotModelError("INVALID_URDF_LIMIT", name)
            joints[name] = {"type": kind, "parent": parent, "child": child, "limit": parsed_limit}
    if not links or any(value not in links for value in (*child_parent, *child_parent.values())):
        raise RobotModelError("URDF_LINK_MISSING")
    for parent, child_links in children.items():
        if len(child_links) > 1:
            raise RobotModelError("BRANCHED_CHAIN", parent)
    base = manifest["base_link"]
    flange = manifest["flange_link"]
    tool = manifest["tool_link"]
    if base not in links or flange not in links or tool not in links:
        raise RobotModelError("MANIFEST_LINK_MISSING")
    if any(link not in links for pair in manifest.get("allowed_contacts", []) for link in pair):
        raise RobotModelError("ALLOWED_CONTACT_LINK_MISSING")
    visited: set[str] = set()
    current = base
    while current in children:
        if current in visited:
            raise RobotModelError("URDF_CYCLE")
        visited.add(current)
        current = children[current][0]
    if current in visited or len(visited) + 1 != len(links):
        raise RobotModelError("DISCONNECTED_OR_CYCLIC_CHAIN")
    expected = {joint["name"]: joint for joint in manifest["joints"]}
    movable = {name: joint for name, joint in joints.items() if joint["type"] != "fixed"}
    if set(expected) != set(movable):
        raise RobotModelError("JOINT_LIST_MISMATCH")
    for name, expected_joint in expected.items():
        actual = movable[name]
        if actual["type"] != expected_joint["type"]:
            raise RobotModelError("JOINT_TYPE_MISMATCH", name)
        for key in ("lower", "upper", "velocity"):
            if not math.isclose(actual["limit"][key], float(expected_joint[key]), rel_tol=1e-9, abs_tol=1e-9):
                raise RobotModelError("JOINT_LIMIT_MISMATCH", {"joint": name, "field": key})
    mesh_paths: list[str] = []
    for mesh in root.iter():
        if _strip_namespace(mesh.tag) != "mesh":
            continue
        filename = mesh.attrib.get("filename", "")
        for prefix in ("package://", "model://"):
            if filename.startswith(prefix):
                filename = filename[len(prefix):]
        filename = filename.lstrip("./")
        safe = _safe_member_name(filename)
        if safe not in paths:
            raise RobotModelError("MESH_NOT_FOUND", safe)
        if not safe.lower().endswith((".stl", ".obj")):
            raise RobotModelError("UNSUPPORTED_MESH_FORMAT", safe)
        mesh_paths.append(safe)
    return {"links": len(links), "joints": len(movable), "meshes": sorted(set(mesh_paths))}


def _validate_reference_poses(data: bytes, manifest: dict[str, Any]) -> dict[str, Any]:
    document = _json_object(data, "INVALID_REFERENCE_POSES")
    for field in ("position_tolerance_m", "orientation_tolerance_rad"):
        value = document.get(field)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise RobotModelError("INVALID_REFERENCE_TOLERANCE", field)
    poses = document.get("poses")
    if not isinstance(poses, list) or not poses:
        raise RobotModelError("REFERENCE_POSES_REQUIRED")
    names = [joint["name"] for joint in manifest["joints"]]
    for pose in poses:
        if not isinstance(pose, dict) or not isinstance(pose.get("name"), str):
            raise RobotModelError("INVALID_REFERENCE_POSE")
        positions = pose.get("joint_positions")
        if not isinstance(positions, dict) or set(positions) != set(names):
            raise RobotModelError("REFERENCE_JOINTS_MISMATCH", pose.get("name"))
        for joint in manifest["joints"]:
            value = positions[joint["name"]]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise RobotModelError("INVALID_REFERENCE_JOINT", joint["name"])
            if not joint["lower"] <= value <= joint["upper"]:
                raise RobotModelError("REFERENCE_JOINT_OUT_OF_LIMIT", joint["name"])
        flange = pose.get("flange_pose")
        if not isinstance(flange, dict):
            raise RobotModelError("REFERENCE_FLANGE_POSE_MISSING", pose.get("name"))
        _float_list(flange.get("position_m"), 3, "INVALID_REFERENCE_FLANGE_POSE")
        quaternion = _float_list(flange.get("orientation_xyzw"), 4, "INVALID_REFERENCE_FLANGE_POSE")
        if not math.isclose(sum(value * value for value in quaternion), 1.0, rel_tol=1e-5, abs_tol=1e-5):
            raise RobotModelError("INVALID_REFERENCE_QUATERNION")
    return {
        "reference_poses": len(poses),
        "position_tolerance_m": float(document["position_tolerance_m"]),
        "orientation_tolerance_rad": float(document["orientation_tolerance_rad"]),
    }


def _validate_bindings(
    archive: ZipFile, paths: set[str], manifest: dict[str, Any]
) -> dict[str, Any]:
    binding_paths = sorted(
        path
        for path in paths
        if path.startswith("bindings/") and path.endswith(".json") and path.count("/") == 1
    )
    if not binding_paths:
        raise RobotModelError("CONTROLLER_BINDING_REQUIRED")
    expected = manifest["joints"]
    for path in binding_paths:
        binding = _json_object(_read_member(archive, path), "INVALID_CONTROLLER_BINDING")
        if binding.get("schema_version") != 1 or not isinstance(binding.get("joints"), list):
            raise RobotModelError("INVALID_CONTROLLER_BINDING", path)
        entries = binding["joints"]
        if [entry.get("name") for entry in entries if isinstance(entry, dict)] != [
            joint["name"] for joint in expected
        ]:
            raise RobotModelError("CONTROLLER_BINDING_JOINT_MISMATCH", path)
        indices = []
        for entry, joint in zip(entries, expected):
            required_unit = "rad" if joint["type"] == "revolute" else "m"
            if entry.get("unit") != required_unit or entry.get("sign") not in (-1, 1):
                raise RobotModelError("CONTROLLER_BINDING_UNIT_OR_SIGN_INVALID", entry.get("name"))
            index = entry.get("index")
            if type(index) is not int or index < 0:
                raise RobotModelError("CONTROLLER_BINDING_INDEX_INVALID", entry.get("name"))
            indices.append(index)
            offset = entry.get("zero_offset")
            if type(offset) not in (int, float) or not math.isfinite(offset):
                raise RobotModelError("CONTROLLER_BINDING_OFFSET_INVALID", entry.get("name"))
        if len(indices) != len(set(indices)):
            raise RobotModelError("CONTROLLER_BINDING_INDEX_DUPLICATE", path)
    return {"bindings": [PurePosixPath(path).stem for path in binding_paths]}


def inspect_package(path: Path) -> PackageInspection:
    try:
        with ZipFile(path) as archive:
            infos = archive.infolist()
            if not infos or len(infos) > MAX_ENTRIES:
                raise RobotModelError("INVALID_PACKAGE_ENTRY_COUNT")
            paths: dict[str, str] = {}
            uncompressed = 0
            for info in infos:
                name = _safe_member_name(info.filename)
                folded = name.casefold()
                if folded in paths:
                    raise RobotModelError("DUPLICATE_PACKAGE_PATH", name)
                paths[folded] = name
                if info.flag_bits & 0x1:
                    raise RobotModelError("ENCRYPTED_PACKAGE_ENTRY", name)
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise RobotModelError("SYMLINK_PACKAGE_ENTRY", name)
                uncompressed += info.file_size
                if info.file_size > MAX_FILE_BYTES or uncompressed > MAX_UNCOMPRESSED_BYTES:
                    raise RobotModelError("PACKAGE_TOO_LARGE")
                if info.compress_size and info.file_size / info.compress_size > MAX_COMPRESSION_RATIO:
                    raise RobotModelError("SUSPICIOUS_COMPRESSION_RATIO", name)
            actual_paths = set(paths.values())
            required = {"manifest.json", "robot.urdf", "provenance.json", "SHA256SUMS", "validation/reference_poses.json"}
            if not required.issubset(actual_paths):
                raise RobotModelError("PACKAGE_FILES_MISSING", sorted(required - actual_paths))
            manifest = _json_object(_read_member(archive, "manifest.json"), "INVALID_MANIFEST")
            _validate_manifest(manifest)
            provenance = _json_object(_read_member(archive, "provenance.json"), "INVALID_PROVENANCE")
            if not isinstance(provenance.get("sources"), list) or not isinstance(provenance.get("license"), str):
                raise RobotModelError("INVALID_PROVENANCE")
            checksums = _checksum_file(_read_member(archive, "SHA256SUMS"))
            payload_paths = actual_paths - {"SHA256SUMS"}
            if set(checksums) != payload_paths:
                raise RobotModelError("CHECKSUM_COVERAGE_MISMATCH")
            for name, expected in checksums.items():
                actual = hashlib.sha256(_read_member(archive, name)).hexdigest()
                if actual != expected:
                    raise RobotModelError("CHECKSUM_MISMATCH", name)
            urdf_report = _validate_urdf(_read_member(archive, "robot.urdf"), manifest, actual_paths)
            pose_report = _validate_reference_poses(
                _read_member(archive, "validation/reference_poses.json"), manifest
            )
            binding_report = _validate_bindings(archive, actual_paths, manifest)
    except (BadZipFile, KeyError, OSError) as error:
        if isinstance(error, RobotModelError):
            raise
        raise RobotModelError("INVALID_PACKAGE") from error
    package_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    report = {
        "structural": "passed",
        "checksums": "passed",
        **urdf_report,
        **pose_report,
        **binding_report,
        "mujoco": "pending",
        "validated_at_ns": time.time_ns(),
    }
    return PackageInspection(manifest, report, package_hash, tuple(sorted(actual_paths)))


def validate_with_mujoco(directory: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    try:
        import mujoco
        from .mujoco_engine import MuJoCoRobot, SimulationError
    except ImportError as error:
        raise RobotModelError("MUJOCO_NOT_INSTALLED") from error
    try:
        robot = MuJoCoRobot(directory, manifest)
        reference_report = robot.validate_reference_poses(
            directory / "validation" / "reference_poses.json"
        )
    except SimulationError as error:
        raise RobotModelError(error.code, error.details) from error
    result = {
        "mujoco": "passed",
        "mujoco_version": mujoco.__version__,
        "nq": int(robot.model.nq),
        "nv": int(robot.model.nv),
        **reference_report,
    }
    if manifest["status"] == "validated" and result["reference_validation"] != "passed":
        raise RobotModelError("REFERENCE_VALIDATION_FAILED", result["reference_results"])
    return result


class RobotModelCatalog:
    """Persist immutable robot model revisions below the application data root."""

    def __init__(self, database, data_root: Path):
        self.database = database
        self.root = data_root / "robot-models"
        self.root.mkdir(parents=True, exist_ok=True)

    def list(self) -> list[dict[str, Any]]:
        rows = self.database.db.execute(
            "SELECT * FROM robot_models ORDER BY model_id, version"
        ).fetchall()
        return [self._row(row) for row in rows]

    def get(self, model_id: str, version: str) -> dict[str, Any]:
        row = self.database.db.execute(
            "SELECT * FROM robot_models WHERE model_id=? AND version=?", (model_id, version)
        ).fetchone()
        if not row:
            raise RobotModelError("ROBOT_MODEL_NOT_FOUND")
        return self._row(row)

    @staticmethod
    def _row(row) -> dict[str, Any]:
        return {
            "model_id": row["model_id"],
            "version": row["version"],
            "status": row["status"],
            "package_hash": row["package_hash"],
            "manifest": json.loads(row["manifest"]),
            "report": json.loads(row["report"]),
            "created": row["created"],
        }

    def import_package(self, package_path: Path) -> dict[str, Any]:
        inspection = inspect_package(package_path)
        manifest = inspection.manifest
        model_id, version = manifest["model_id"], manifest["version"]
        if self.database.db.execute(
            "SELECT 1 FROM robot_models WHERE model_id=? AND version=?", (model_id, version)
        ).fetchone():
            raise RobotModelError("ROBOT_MODEL_REVISION_EXISTS")
        destination = self.root / model_id / version
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise RobotModelError("ROBOT_MODEL_REVISION_EXISTS")
        # A plain folder, not tempfile: a mkdtemp folder has a private ACL on
        # Windows (Python 3.13+) and would keep it as the model folder after
        # the rename, unreadable for the service account (2026-11-26).
        staging = destination.parent / f".import-{uuid4().hex}"
        staging.mkdir()
        try:
            with ZipFile(package_path) as archive:
                for info in archive.infolist():
                    name = _safe_member_name(info.filename)
                    target = staging.joinpath(*PurePosixPath(name).parts)
                    if info.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(_read_member(archive, info.filename))
            report = dict(inspection.report)
            try:
                report.update(validate_with_mujoco(staging, manifest))
            except RobotModelError as error:
                report["mujoco"] = "failed"
                report["mujoco_error"] = error.code
                report["mujoco_details"] = error.details
                if error.code != "MUJOCO_NOT_INSTALLED":
                    raise
            shutil.copy2(package_path, staging / "package.rpprobot")
            staging.rename(destination)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        with self.database.db:
            self.database.db.execute(
                "INSERT INTO robot_models VALUES(?,?,?,?,?,?,?)",
                (
                    model_id,
                    version,
                    manifest["status"],
                    inspection.package_hash,
                    json.dumps(manifest, separators=(",", ":")),
                    json.dumps(report, separators=(",", ":")),
                    time.time(),
                ),
            )
        return self.get(model_id, version)

    def validate(self, model_id: str, version: str) -> dict[str, Any]:
        record = self.get(model_id, version)
        directory = self.root / model_id / version
        inspection = inspect_package(directory / "package.rpprobot")
        report = dict(inspection.report)
        report.update(validate_with_mujoco(directory, inspection.manifest))
        status = "validated" if inspection.manifest["status"] == "validated" else "draft"
        with self.database.db:
            self.database.db.execute(
                "UPDATE robot_models SET status=?,report=? WHERE model_id=? AND version=?",
                (status, json.dumps(report, separators=(",", ":")), model_id, version),
            )
        return self.get(model_id, version)

    def file(self, model_id: str, version: str, relative: str) -> Path:
        self.get(model_id, version)
        safe = _safe_member_name(relative)
        root = (self.root / model_id / version).resolve()
        path = root.joinpath(*PurePosixPath(safe).parts).resolve()
        if root not in path.parents or not path.is_file():
            raise RobotModelError("ROBOT_MODEL_FILE_NOT_FOUND")
        return path

    def package(self, model_id: str, version: str) -> Path:
        return self.file(model_id, version, "package.rpprobot")
