import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ("foxglove", "mcap", "mcap_protobuf"))
if AVAILABLE:
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory
    from estun_platform.recording import export_report, inspect_recording


@unittest.skipUnless(AVAILABLE, "Install requirements-observability.txt to test MCAP")
class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "test.mcap"
        self.start = 1_789_000_000_000_000_000
        self.report = dict(simulation_only=True, request=dict(
            run_id="run-1", task_id="task-1", request_id="request-1",
            scene_revision="scene-1", calibration_revision="unvalidated", model_revision="unvalidated"),
            events=[dict(received_time_ns=self.start, sequence=1, state="prepared", monotonic_ns=123),
                    dict(received_time_ns=self.start + 10, sequence=2, state="unknown", monotonic_ns=133)])

    def tearDown(self):
        self.directory.cleanup()

    def test_complete_file_has_schemas_context_and_crc(self):
        export_report(self.report, self.path)
        summary = inspect_recording(self.path)
        self.assertEqual(summary["message_count"], 308)
        self.assertEqual(summary["end_time_ns"] - summary["start_time_ns"], 5_000_000_000)
        self.assertFalse(summary["actuation_enabled"])
        self.assertEqual(summary["schemas"]["/simulation/scene"], "foxglove.SceneUpdate")
        self.assertEqual(summary["schemas"]["/robot/joint_states"], "foxglove.JointStates")
        with self.path.open("rb") as stream:
            metadata = list(make_reader(stream).iter_messages(topics=["/system/run_metadata"]))
        data = json.loads(metadata[0][2].data)
        self.assertFalse(data["model_validated"])
        self.assertEqual(data["request_id"], "request-1")

    def test_ledger_timestamps_sequence_and_unknown_state_preserved(self):
        export_report(self.report, self.path)
        with self.path.open("rb") as stream:
            messages = list(make_reader(stream).iter_messages(topics=["/task/state"]))
        self.assertEqual([m.log_time for _, _, m in messages], [self.start, self.start + 10])
        self.assertEqual([m.sequence for _, _, m in messages], [1, 2])
        self.assertEqual(json.loads(messages[-1][2].data)["event"]["state"], "unknown")

    def test_native_3d_messages_decode_without_external_schemas(self):
        export_report(self.report, self.path)
        with self.path.open("rb") as stream:
            decoded = list(make_reader(stream, decoder_factories=[DecoderFactory()]).iter_decoded_messages(
                topics=["/simulation/scene", "/tf_static"]))
        transforms = [item.decoded_message for item in decoded if item.channel.topic == "/tf_static"]
        self.assertEqual(transforms[0].parent_frame_id, "world")
        self.assertEqual(transforms[0].child_frame_id, "base_link")
        self.assertEqual(transforms[0].rotation.w, 1)
        scenes = [item.decoded_message for item in decoded if item.channel.topic == "/simulation/scene"]
        self.assertEqual(len(scenes), 101)
        first = scenes[0].entities[0]
        self.assertEqual(first.frame_id, "base_link")
        self.assertIn("not-robot", first.id)
        self.assertEqual(first.spheres[0].pose.orientation.w, 1)
        self.assertNotEqual(first.spheres[0].pose.position.x, scenes[25].entities[0].spheres[0].pose.position.x)

    def test_existing_recording_is_not_overwritten(self):
        self.path.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            export_report(self.report, self.path)
        self.assertEqual(self.path.read_bytes(), b"keep")

    def test_non_simulation_report_rejected_before_file_creation(self):
        self.report["simulation_only"] = False
        with self.assertRaises(ValueError):
            export_report(self.report, self.path)
        self.assertFalse(self.path.exists())

    def test_multiple_exports_do_not_mix_contexts(self):
        export_report(self.report, self.path)
        self.report["request"]["run_id"] = "run-2"
        other = self.path.with_name("other.mcap")
        export_report(self.report, other)
        with other.open("rb") as stream:
            data = [json.loads(message.data) for _, channel, message in make_reader(stream).iter_messages()
                    if channel.message_encoding == "json"]
        self.assertTrue(all(item["run_id"] == "run-2" for item in data))


if __name__ == "__main__":
    unittest.main()
