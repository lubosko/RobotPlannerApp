"""Dora nodes for joint sources, MuJoCo FK/collision, Foxglove, and MCAP."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from pathlib import PurePosixPath
import re
import socket
import time
from urllib.parse import unquote

import pyarrow as pa

from .joint_state import joint_state, validate_joint_state
from robot_planner.runtime_urdf import build_runtime_urdf, tool_transform


def send(node, channel: str, value: dict) -> None:
    node.send_output(channel, pa.array([json.dumps(value, allow_nan=False)]))


def values(node, input_id: str):
    for event in node:
        if event["type"] == "STOP":
            break
        if event["type"] == "INPUT" and event["id"] == input_id:
            yield event


def joint_state_source(node) -> None:
    if os.environ.get("RP_PORT"):
        with socket.create_connection(
            ("127.0.0.1", int(os.environ["RP_PORT"])), timeout=10
        ) as connection:
            connection.settimeout(None)
            with connection.makefile("rwb") as stream:
                stream.write(
                    (json.dumps({"token": os.environ["RP_TOKEN"]}) + "\n").encode()
                )
                stream.flush()
                accepted = json.loads(stream.readline(4096))
                if not accepted.get("accepted"):
                    raise RuntimeError("TELEMETRY_HANDSHAKE_FAILED")
                last_sequence = None
                for _ in values(node, "tick"):
                    stream.write(b'{"operation":"latest"}\n')
                    stream.flush()
                    reply = json.loads(stream.readline(1024 * 1024))
                    value = reply.get("payload")
                    if not value or value.get("sequence") == last_sequence:
                        continue
                    validate_joint_state(value)
                    send(node, "joint_state", value)
                    last_sequence = value["sequence"]
        return
    names = [name for name in os.environ.get("RP_JOINT_NAMES", "joint_1,joint_2,joint_3,joint_4,joint_5,joint_6").split(",") if name]
    model_id = os.environ.get("RP_MODEL_ID", "synthetic-model-v1")
    model_version = os.environ.get("RP_MODEL_VERSION", "1.0.0")
    started = time.monotonic()
    sequence = 0
    for _ in values(node, "tick"):
        elapsed = time.monotonic() - started
        positions = [0.2 * math.sin(elapsed * 0.5 + index * 0.2) for index in range(len(names))]
        velocities = [0.1 * math.cos(elapsed * 0.5 + index * 0.2) for index in range(len(names))]
        send(
            node,
            "joint_state",
            joint_state(
                model_id=model_id,
                model_version=model_version,
                source="simulation",
                sequence=sequence,
                names=names,
                positions=positions,
                velocities=velocities,
            ),
        )
        sequence += 1


def mujoco_simulator(node) -> None:
    directory_value = os.environ.get("RP_MODEL_DIR")
    robot = None
    if directory_value:
        from robot_planner.mujoco_engine import MuJoCoRobot

        directory = Path(directory_value)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        robot = MuJoCoRobot(directory, manifest)
    tool_profile = None
    if os.environ.get("RP_TOOL_PROFILE_JSON"):
        tool_profile = json.loads(os.environ["RP_TOOL_PROFILE_JSON"])
    for event in values(node, "joint_state"):
        value = json.loads(event["value"][0].as_py())
        validate_joint_state(value)
        if robot:
            if value["names"] != robot.names:
                raise ValueError("JOINT_STATE_MODEL_MISMATCH")
            robot.set_positions(value["positions"])
            pose = robot.pose()
            position = pose.position_m
            orientation = pose.orientation_xyzw
            if tool_profile:
                from robot_planner.calibration import transform_from_pose

                import numpy as np

                flange = np.asarray(transform_from_pose(position, orientation))
                xyz, rpy = tool_transform(tool_profile["tcp_mm_deg"])
                roll, pitch, yaw = rpy
                cr, sr = math.cos(roll), math.sin(roll)
                cp, sp = math.cos(pitch), math.sin(pitch)
                cy, sy = math.cos(yaw), math.sin(yaw)
                rotation = np.asarray(
                    [
                        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                        [-sp, cp * sr, cp * cr],
                    ]
                )
                local = np.eye(4)
                local[:3, :3] = rotation
                local[:3, 3] = xyz
                active_tcp = flange @ local
                quaternion = np.empty(4)
                import mujoco

                mujoco.mju_mat2Quat(quaternion, active_tcp[:3, :3].reshape(-1))
                position = active_tcp[:3, 3].tolist()
                orientation = [
                    float(quaternion[1]),
                    float(quaternion[2]),
                    float(quaternion[3]),
                    float(quaternion[0]),
                ]
            value["tcp"] = {
                "position_m": position,
                "orientation_xyzw": orientation,
            }
            value["active_tool"] = (
                {
                    "id": tool_profile.get("id"),
                    "revision": tool_profile.get("revision"),
                    "controller_tool_id": tool_profile.get("controller_tool_id"),
                }
                if tool_profile
                else None
            )
            value["collisions"] = robot.collisions()
            value["limits_ok"] = True
        else:
            value["tcp"] = None
            value["collisions"] = []
            value["limits_ok"] = True
        send(node, "state", value)


def _foxglove_message(value):
    from foxglove.messages import JointState, JointStates, Timestamp

    timestamp = value["source_time_ns"] or value["received_time_ns"]
    return JointStates(
        timestamp=Timestamp(sec=timestamp // 1_000_000_000, nsec=timestamp % 1_000_000_000),
        joints=[
            JointState(
                name=name,
                position=value["positions"][index],
                velocity=None if value["velocities"] is None else value["velocities"][index],
            )
            for index, name in enumerate(value["names"])
        ],
    )


def foxglove_bridge(node) -> None:
    import foxglove

    model_directory_value = os.environ.get("RP_MODEL_DIR")
    model_directory = Path(model_directory_value).resolve() if model_directory_value else None
    urdf = None
    allowed_assets = set()
    if model_directory and (model_directory / "robot.urdf").is_file():
        manifest = json.loads(
            (model_directory / "manifest.json").read_text(encoding="utf-8")
        )
        tool_profile = (
            json.loads(os.environ["RP_TOOL_PROFILE_JSON"])
            if os.environ.get("RP_TOOL_PROFILE_JSON")
            else None
        )
        urdf = build_runtime_urdf(
            model_directory, manifest["flange_link"], tool_profile
        )
        mesh_pattern = re.compile(r'filename=["\']([^"\']+)["\']')
        for relative in mesh_pattern.findall(urdf):
            normalized = PurePosixPath(relative.replace("\\", "/"))
            if not normalized.is_absolute() and ".." not in normalized.parts:
                allowed_assets.add(normalized.as_posix())
        urdf = mesh_pattern.sub(
            lambda match: f'filename="package://robot-planner-model/{PurePosixPath(match.group(1).replace(chr(92), "/")).as_posix()}"',
            urdf,
        )

    def asset_handler(uri):
        prefix = "package://robot-planner-model/"
        if not model_directory or not uri.startswith(prefix):
            return None
        relative = PurePosixPath(unquote(uri[len(prefix):]))
        if relative.is_absolute() or ".." in relative.parts:
            return None
        name = relative.as_posix()
        if name not in allowed_assets:
            return None
        path = (model_directory / Path(*relative.parts)).resolve()
        if model_directory not in path.parents or not path.is_file():
            return None
        return path.read_bytes()

    status_path_value = os.environ.get("RP_STATUS_PATH")

    class RobotDescriptionListener(foxglove.ServerListener):
        def parameter_values(self, param_names):
            if urdf and (not param_names or "/robot_description" in param_names):
                return [foxglove.Parameter("/robot_description", value=urdf)]
            return []

        def on_get_parameters(self, client, param_names, request_id=None):
            return self.parameter_values(param_names)

        def on_set_parameters(self, client, parameters, request_id=None):
            return self.parameter_values(
                [parameter.name for parameter in parameters]
            )

    last_status_write = 0.0

    def write_status(state, force=False, **values):
        nonlocal last_status_write
        if not status_path_value:
            return
        now = time.monotonic()
        if not force and now - last_status_write < 1.0:
            return
        path = Path(status_path_value)
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        payload = json.dumps(
            {"state": state, "updated_time_ns": time.time_ns(), **values},
            indent=2,
        )
        try:
            temporary.write_text(payload, encoding="utf-8")
            for attempt in range(5):
                try:
                    os.replace(temporary, path)
                    last_status_write = now
                    return
                except PermissionError:
                    if attempt == 4:
                        break
                    time.sleep(0.05 * (attempt + 1))
        except OSError:
            pass
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    try:
        server = foxglove.start_server(
            name="Robot Planner",
            host=os.environ.get("RP_FOXGLOVE_HOST", "0.0.0.0"),
            port=int(os.environ.get("RP_FOXGLOVE_PORT", "8765")),
            capabilities=[foxglove.Capability.Parameters],
            server_listener=RobotDescriptionListener(),
            asset_handler=asset_handler,
            message_backlog_size=64,
        )
        if urdf:
            server.publish_parameter_values(
                [foxglove.Parameter("/robot_description", value=urdf)]
            )
        write_status(
            "starting",
            force=True,
            startup_phase="loading_model",
            last_sequence=None,
            last_message_ns=None,
        )
    except Exception as error:
        write_status("degraded", force=True, error_code="FOXGLOVE_START_FAILED")
        raise RuntimeError("FOXGLOVE_START_FAILED") from error
    try:
        for event in values(node, "state"):
            value = json.loads(event["value"][0].as_py())
            validate_joint_state(value)
            foxglove.log(
                "/robot/joint_states",
                _foxglove_message(value),
                log_time=value["received_time_ns"],
            )
            foxglove.log("/robot/planner_state", value, log_time=value["received_time_ns"])
            write_status(
                "running",
                startup_phase="streaming",
                last_sequence=value["sequence"],
                last_message_ns=value["received_time_ns"],
            )
    finally:
        server.stop()


def mcap_recorder(node) -> None:
    import foxglove

    output = Path(os.environ.get("RP_MCAP_PATH", "robot-state.mcap"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with foxglove.open_mcap(str(output), allow_overwrite=False):
        for event in values(node, "state"):
            value = json.loads(event["value"][0].as_py())
            validate_joint_state(value)
            foxglove.log(
                "/robot/joint_states",
                _foxglove_message(value),
                log_time=value["received_time_ns"],
            )
            foxglove.log("/robot/planner_state", value, log_time=value["received_time_ns"])


def main() -> None:
    from dora import Node

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "role",
        choices=["joint_state_source", "mujoco_simulator", "foxglove_bridge", "mcap_recorder"],
    )
    role = parser.parse_args().role
    {
        "joint_state_source": joint_state_source,
        "mujoco_simulator": mujoco_simulator,
        "foxglove_bridge": foxglove_bridge,
        "mcap_recorder": mcap_recorder,
    }[role](Node())


if __name__ == "__main__":
    main()
