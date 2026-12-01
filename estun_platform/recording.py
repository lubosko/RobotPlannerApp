"""Offline MCAP export. No controller imports, transport, or actuation."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
import math
from pathlib import Path

from foxglove.messages import (
    Color, FrameTransform, JointState, JointStates, Pose, Quaternion, SceneEntity, SceneUpdate,
    SpherePrimitive, Timestamp, Vector3,
)
from mcap.reader import make_reader
from mcap.writer import Writer


def json_bytes(value: dict) -> bytes:
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode("utf-8")


def json_schema(name: str, properties: dict) -> tuple[str, str, bytes]:
    return name, "jsonschema", json_bytes({
        "$schema": "http://json-schema.org/draft-07/schema#", "type": "object",
        "properties": properties, "required": list(properties),
    })


def export_report(report: dict, path: Path) -> None:
    """Export actual mock ledger timestamps plus a separate synthetic 5s animation."""
    if report.get("simulation_only") is not True or not report.get("events"):
        raise ValueError("Only non-empty simulation reports are supported")
    request, events = report["request"], report["events"]
    times = [event["received_time_ns"] for event in events]
    if any(type(t) is not int or t < 0 for t in times):
        raise ValueError("Invalid event timestamp")
    start = min(times)
    context = {key: request[key] for key in (
        "run_id", "task_id", "request_id", "scene_revision", "calibration_revision", "model_revision")}
    context.update(schema_version=1, simulation_only=True)
    records = []

    def custom(topic, name, timestamp, payload, sequence=0):
        data = dict(context, received_time_ns=timestamp, source_time_ns=None, **payload)
        properties = {key: {"type": "string"} for key in context if key.endswith("id") or key.endswith("revision")}
        properties.update(schema_version={"type": "integer"}, simulation_only={"type": "boolean"},
                          received_time_ns={"type": "integer"}, source_time_ns={"type": ["integer", "null"]})
        if topic == "/estun/joint_states":
            properties.update(names={"type": "array", "items": {"type": "string"}, "minItems": 6, "maxItems": 6},
                              positions_rad={"type": "array", "items": {"type": "number"}, "minItems": 6, "maxItems": 6})
        records.append((timestamp, sequence, topic, "json", json_schema(name, properties), json_bytes(data)))

    def native(topic, timestamp, message, sequence=0):
        schema = message.get_schema()
        records.append((timestamp, sequence, topic, schema.encoding,
                        (schema.name, schema.encoding, schema.data), message.encode()))

    custom("/system/run_metadata", "estun.RunMetadata.v1", start, dict(
        software_version="0.1.0", sdk_version=version("foxglove-sdk"), mcap_version=version("mcap"),
        clock="Ledger UTC epoch ns; monotonic_ns is meaningful only within its host clock domain",
        model_validated=False, animation="Synthetic axes and marker, NOT ER7 FK or a planned path",
        units={"position": "m", "joint_position": "rad", "quaternion": "xyzw"}))
    custom("/estun/commands", "estun.Command.v1", start, dict(request=request))
    for event in events:
        custom("/task/state", "estun.TaskState.v1", event["received_time_ns"], dict(event=event), event["sequence"])

    def stamp(ns):
        return Timestamp(sec=ns // 1_000_000_000, nsec=ns % 1_000_000_000)

    native("/tf_static", start, FrameTransform(timestamp=stamp(start), parent_frame_id="world",
           child_frame_id="base_link", translation=Vector3(), rotation=Quaternion(w=1)))
    for i in range(101):
        timestamp = start + i * 50_000_000
        phase = i / 100 * 2 * math.pi
        custom("/estun/joint_states", "estun.SyntheticJointState.v1", timestamp, dict(
            names=[f"joint_{j}" for j in range(1, 7)],
            positions_rad=[0.2 * math.sin(phase + j * 0.2) for j in range(6)],
            synthetic=True), i)
        native(
            "/robot/joint_states",
            timestamp,
            JointStates(
                timestamp=stamp(timestamp),
                joints=[
                    JointState(
                        name=f"joint_{joint + 1}",
                        position=0.2 * math.sin(phase + joint * 0.2),
                    )
                    for joint in range(6)
                ],
            ),
            i,
        )
        native("/simulation/scene", timestamp, SceneUpdate(entities=[SceneEntity(
            timestamp=stamp(timestamp), frame_id="base_link", id="synthetic-marker-not-robot",
            spheres=[SpherePrimitive(pose=Pose(position=Vector3(x=0.3 + 0.1 * math.sin(phase), y=0, z=0.2),
                                               orientation=Quaternion(w=1)),
                                     size=Vector3(x=0.04, y=0.04, z=0.04), color=Color(r=1, g=0.5, b=0, a=1))])]), i)

    # Exclusive creation prevents accidental loss of an existing recording.
    with path.open("xb") as stream:
        writer = Writer(stream, enable_crcs=True, enable_data_crcs=True)
        writer.start(profile="", library="estun-ai-platform/0.1.0")
        channels = {}
        for timestamp, sequence, topic, encoding, schema, data in sorted(records, key=lambda r: r[0]):
            if topic not in channels:
                name, schema_encoding, schema_data = schema
                schema_id = writer.register_schema(name=name, encoding=schema_encoding, data=schema_data)
                channels[topic] = writer.register_channel(topic=topic, message_encoding=encoding,
                                                          schema_id=schema_id, metadata={"simulation_only": "true"})
            writer.add_message(channel_id=channels[topic], log_time=timestamp,
                               publish_time=timestamp, sequence=sequence, data=data)
        writer.finish()


def inspect_recording(path: Path) -> dict:
    """Read and validate a file without loading execution code or opening sockets."""
    counts = Counter()
    schemas = {}
    first, last = None, None
    with path.open("rb") as stream:
        reader = make_reader(stream, validate_crcs=True)
        for schema, channel, message in reader.iter_messages():
            if schema is None:
                raise ValueError(f"Missing schema: {channel.topic}")
            counts[channel.topic] += 1
            schemas[channel.topic] = schema.name
            first = message.log_time if first is None else min(first, message.log_time)
            last = message.log_time if last is None else max(last, message.log_time)
    return dict(message_count=sum(counts.values()), topics=dict(counts), schemas=schemas,
                start_time_ns=first, end_time_ns=last, actuation_enabled=False)


def export_moveall(report: dict, path: Path) -> None:
    """Record the actual synthetic workflow events, without invented robot motion."""
    if report.get("simulation_only") is not True or not report.get("events"):
        raise ValueError("A non-empty simulation report is required")
    request = report["request"]
    schema_name, encoding, schema_data = json_schema("estun.MoveAllEvent.v1", {
        "schema_version": {"type": "integer"}, "simulation_only": {"type": "boolean"},
        "run_id": {"type": "string"}, "task_id": {"type": "string"},
        "type": {"type": "string"}, "payload": {"type": "object"},
        "sequence": {"type": "integer"}, "received_time_ns": {"type": "integer"},
    })
    with path.open("xb") as stream:
        writer = Writer(stream, enable_crcs=True, enable_data_crcs=True)
        writer.start(library="estun-ai-platform/0.1.0")
        schema_id = writer.register_schema(name=schema_name, encoding=encoding, data=schema_data)
        channels = {}
        first_time = min(event["received_time_ns"] for event in report["events"])
        metadata = dict(sequence=0, received_time_ns=first_time, type="RunMetadata",
                        payload=dict(request=request, grid=report["grid"], model_validated=False,
                                     source="simulated-cell", units={"position": "m"}))
        for event in [metadata, *report["events"]]:
            topic = {"RunMetadata": "/system/run_metadata", "SceneCaptured": "/scene/state",
                     "SkillRequested": "/robot/commands", "SkillResult": "/robot/command_results"}.get(
                         event["type"], "/task/events")
            if topic not in channels:
                channels[topic] = writer.register_channel(topic=topic, message_encoding="json", schema_id=schema_id)
            message = dict(event, schema_version=1, simulation_only=True, run_id=request["run_id"], task_id=request["task_id"])
            writer.add_message(channel_id=channels[topic], log_time=event["received_time_ns"],
                               publish_time=event["received_time_ns"], sequence=event["sequence"], data=json_bytes(message))
        writer.finish()


def export_physical_run(report: dict, path: Path) -> None:
    """Export physical evidence without inventing controller or camera data."""
    if report.get("physical_motion") is not True or not report.get("events"):
        raise ValueError("A non-empty physical report is required")
    schema_name, encoding, schema_data = json_schema(
        "robot_planner.PhysicalEvidence.v1",
        {
            "schema_version": {"type": "integer"},
            "run_id": {"type": "string"},
            "type": {"type": "string"},
            "payload": {"type": "object"},
            "sequence": {"type": "integer"},
            "received_time_ns": {"type": "integer"},
        },
    )
    topics = {
        "PhysicalJointState": "/robot/joint_states_raw",
        "PhysicalRgbdCaptured": "/camera/rgbd_references",
        "PhysicalSceneCaptured": "/perception/detections",
        "PhysicalSkillRequested": "/robot/skill_commands",
        "PhysicalSkillCompleted": "/robot/skill_results",
        "EstunSkillDispatched": "/robot/skill_commands",
        "EstunSkillResult": "/robot/skill_results",
        "PhysicalPartTransferred": "/task/transfers",
        "PhysicalRunFinished": "/task/state",
    }
    with path.open("xb") as stream:
        writer = Writer(stream, enable_crcs=True, enable_data_crcs=True)
        writer.start(library="robot-planner/0.5.3")
        schema_id = writer.register_schema(
            name=schema_name, encoding=encoding, data=schema_data
        )
        channels = {}
        for event in report["events"]:
            topic = topics.get(event["type"], "/task/events")
            if topic not in channels:
                channels[topic] = writer.register_channel(
                    topic=topic, message_encoding="json", schema_id=schema_id
                )
            message = {
                "schema_version": 1,
                "run_id": report["run_id"],
                "type": event["type"],
                "payload": event["payload"],
                "sequence": event["sequence"],
                "received_time_ns": event["timestamp_ns"],
            }
            writer.add_message(
                channel_id=channels[topic],
                log_time=event["timestamp_ns"],
                publish_time=event["timestamp_ns"],
                sequence=event["sequence"],
                data=json_bytes(message),
            )
        writer.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    export = actions.add_parser("export")
    export.add_argument("report", type=Path)
    export.add_argument("output", type=Path)
    inspect = actions.add_parser("inspect")
    inspect.add_argument("recording", type=Path)
    args = parser.parse_args()
    if args.action == "export":
        export_report(json.loads(args.report.read_text(encoding="utf-8")), args.output)
        path = args.output
    else:
        path = args.recording
    print(json.dumps(inspect_recording(path), indent=2))


if __name__ == "__main__":
    main()
