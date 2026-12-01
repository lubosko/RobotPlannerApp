"""Dependency-free pick conversion, frame evidence and commissioning checks."""

import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
import zipfile
import xml.etree.ElementTree as ET

from robot_planner.robot_link import SKILLS, encode_pick_parameters, lower_pick_point
from robot_planner.link_codecs import format_reply, parse_frame
from robot_planner.link_v2 import V2Session


ROOT = Path(__file__).resolve().parents[1]
MODEL_FRAME = {"model_id": "estun.er7-910-mi", "version": "0.1.3"}


def pick_params(position=None):
    return {
        "position_base_m": position or [0.2388703, 0.3906311, 0.4187373],
        "orientation_xyzw": [0, 0, 0, 1], "approach_m": 0.1,
        "grasp_offset_m": [0, 0, 0], "candidate_id": "sample",
    }


def multiply(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def transform(position=(0, 0, 0), axis=(0, 0, 1), angle=0):
    x, y, z = axis
    c, s, v = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    return [
        [c + x*x*v, x*y*v - z*s, x*z*v + y*s, position[0]],
        [y*x*v + z*s, c + y*y*v, y*z*v - x*s, position[1]],
        [z*x*v - y*s, z*y*v + x*s, c + z*z*v, position[2]],
        [0, 0, 0, 1],
    ]


class PickConversionTests(unittest.TestCase):
    def test_sample_units_orientation_and_rounding(self):
        params = pick_params()
        self.assertEqual(encode_pick_parameters(params, MODEL_FRAME),
                         (39063, -23887, 41874, 0, 0, 0, 10000, 0))
        params["orientation_xyzw"] = [1, 0, 0, 0]
        self.assertEqual(encode_pick_parameters(params, MODEL_FRAME)[3:6], (0, 0, 0))
        params["position_base_m"] = [0.000005, -0.000005, 0.015205]
        params["approach_m"] = 0.001005
        self.assertEqual(encode_pick_parameters(params, MODEL_FRAME), (-1, -1, 1521, 0, 0, 0, 101, 0))

    def test_limits_round_trip_and_maximum_frame(self):
        for y in (-0.33081, 0.39889):
            for x in (-1, 1):
                for z in (0.0152, 1):
                    params = pick_params([-y, x, z])
                    params["approach_m"] = 1
                    encoded = encode_pick_parameters(params, MODEL_FRAME)
                    self.assertEqual(encoded[:3], (int(x*100000), round(y*100000), round(z*100000)))
                    self.assertEqual([-encoded[1]/100000, encoded[0]/100000, encoded[2]/100000], params["position_base_m"])
                    raw = format_reply(3, 999999999, 999999999, 3, encoded)
                    self.assertLessEqual(len(raw), 80)
                    self.assertEqual(len(raw[1:-1].split(b",")), 12)

    def test_outside_limits_rejected_before_rounding(self):
        for position in ([0.330810001, 0, 0.1], [-0.398890001, 0, 0.1], [0, 0, 0.015199999]):
            with self.assertRaisesRegex(Exception, "ESTUN_PICK_TARGET_OUT_OF_RANGE"):
                encode_pick_parameters(pick_params(position), MODEL_FRAME)

    def test_pick_depth_lowers_the_point_and_keeps_the_stop_above_the_part(self):
        params = pick_params([0.2388703, 0.3906311, 0.0187])
        lowered = lower_pick_point(params, 0.003)
        encoded = encode_pick_parameters(lowered, MODEL_FRAME)
        self.assertEqual(encoded[2], 1570)
        self.assertEqual(encoded[6], 10300)
        self.assertEqual(encoded[2] + encoded[6], 1870 + 10000)
        self.assertEqual(params["position_base_m"][2], 0.0187)
        self.assertEqual(lower_pick_point(params, 0.0), params)
        # A descent that would pass the floor stops at the floor (seen on the
        # cell: top measured at 17.6 mm, 3 mm deeper would be 14.6 mm).
        clamped = encode_pick_parameters(lower_pick_point(pick_params([0.2, 0.39, 0.0176]), 0.003), MODEL_FRAME)
        self.assertEqual(clamped[2], 1520)
        self.assertEqual(clamped[2] + clamped[6], 1760 + 10000)
        # A top measured below the floor is still refused.
        with self.assertRaisesRegex(Exception, "ESTUN_PICK_TARGET_OUT_OF_RANGE"):
            encode_pick_parameters(lower_pick_point(pick_params([0.2, 0.39, 0.0150]), 0.003), MODEL_FRAME)

    def test_unknown_model_and_undefined_offsets_are_refused(self):
        for frame in (None, {}, {**MODEL_FRAME, "version": "0.1.4"}, {**MODEL_FRAME, "model_id": "other"}):
            with self.assertRaisesRegex(Exception, "ESTUN_PICK_FRAME_UNVERIFIED"):
                encode_pick_parameters(pick_params(), frame)
        params = pick_params()
        params["grasp_offset_m"] = [0, 0, 0.01]
        with self.assertRaisesRegex(Exception, "ESTUN_SKILL_PARAMS_UNSUPPORTED"):
            encode_pick_parameters(params, MODEL_FRAME)
        params = pick_params()
        params["approach_m"] = 0
        with self.assertRaisesRegex(Exception, "ESTUN_SKILL_PARAMS_INVALID"):
            encode_pick_parameters(params, MODEL_FRAME)

    def test_actual_package_forward_kinematics_against_controller_sample(self):
        # Read-only serial URDF FK, independent of MuJoCo and conversion code.
        if not (ROOT / "out/ER7-910-MI Model-0.1.3.rpprobot").is_file():
            self.skipTest("the ER7 model package is not part of this repository")
        with zipfile.ZipFile(ROOT / "out/ER7-910-MI Model-0.1.3.rpprobot") as package:
            binding = json.loads(package.read("bindings/estun_socket.json"))
            urdf = ET.fromstring(package.read("robot.urdf"))
        axes = [31.8592, 12.9204, 36.448, -3.7199, 39.5384, -197.6848]
        t = transform()
        for index, joint in enumerate(urdf.findall("joint")):
            origin = joint.find("origin")
            xyz = list(map(float, origin.get("xyz").split()))
            roll, pitch, yaw = map(float, origin.get("rpy").split())
            t = multiply(t, transform(xyz))
            for axis, angle in (((0, 0, 1), yaw), ((0, 1, 0), pitch), ((1, 0, 0), roll)):
                t = multiply(t, transform(axis=axis, angle=angle))
            if index < 6:
                mapping = binding["joints"][index]
                q = mapping["sign"] * math.radians(axes[mapping["index"]]) + mapping["zero_offset"]
                t = multiply(t, transform(axis=list(map(float, joint.find("axis").get("xyz").split())), angle=q))
            if joint.find("child").get("link") == "flange_link":
                flange = t
        world = multiply(transform(axis=(0, 0, 1), angle=-math.pi/2), flange)
        predicted = [world[i][3]*1000 for i in range(3)]
        expected = [390.6311, -238.8703, 418.7373]
        residual = math.dist(predicted, expected)
        self.assertAlmostEqual(predicted[0], 389.84492664, places=6)
        self.assertAlmostEqual(predicted[1], -237.85616475, places=6)
        self.assertAlmostEqual(predicted[2], 418.3668819, places=6)
        self.assertGreater(residual, 1)
        self.assertLess(residual, 2)
        orientation = transform()
        for axis, angle in (((0, 0, 1), -52.3963), ((0, 1, 0), -0.2483), ((1, 0, 0), -177.3791)):
            orientation = multiply(orientation, transform(axis=axis, angle=math.radians(angle)))
        trace = sum(world[k][i]*orientation[k][i] for i in range(3) for k in range(3))
        error_deg = math.degrees(math.acos(max(-1, min(1, (trace-1)/2))))
        self.assertLess(error_deg, 0.003)
        tool_world = multiply(transform(axis=(0, 0, 1), angle=-math.pi/2), t)
        self.assertGreater(math.dist([tool_world[i][3]*1000 for i in range(3)], expected), 100)


class PickSessionTests(unittest.TestCase):
    def test_parameters_reach_command_and_keep_identity(self):
        session = V2Session()
        session.receive(parse_frame(b"[1,2,7910,12,2,0,0,0]"))
        params = pick_params()
        command = session.enqueue("pick-uuid", "approach_pick", params, MODEL_FRAME)
        params["position_base_m"][0] = 4
        reply = session.receive(parse_frame(b"[2,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;]"))
        self.assertEqual(reply, b"[3,1,1,3,39063,-23887,41874,0,0,0,10000,0]")
        session.written(reply)
        session.receive(parse_frame(b"[2,2,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0;]"))
        self.assertEqual(command.result["command_id"], "pick-uuid")
        self.assertEqual(command.result["state"], "completed")

    def test_refusals_do_not_reserve_sequence_or_command(self):
        for features in (0, 1, 2, 3):
            for skill in SKILLS:
                session = V2Session()
                session.receive(parse_frame(f"[1,2,7910,12,{features},0,0,0]".encode()))
                if skill == "approach_pick" and features & 2:
                    continue
                with self.assertRaisesRegex(Exception, "ESTUN_SKILL_PARAMS_UNSUPPORTED"):
                    session.enqueue("uuid", skill, pick_params(), MODEL_FRAME)
                self.assertEqual(session.sequence, 0)
                self.assertIsNone(session.command)
        session = V2Session()
        session.receive(parse_frame(b"[1,2,7910,12,2,0,0,0]"))
        for params in ({}, pick_params([0, 0, 0.01])):
            with self.assertRaises(Exception):
                session.enqueue("uuid", "approach_pick", params, MODEL_FRAME)
            self.assertEqual(session.sequence, 0)
            self.assertIsNone(session.command)


class PickAuthorizationTests(unittest.TestCase):
    def test_actual_authorizer_without_optional_core_dependencies(self):
        # Compile only the production method, avoiding core's optional imports.
        tree = ast.parse((ROOT / "robot_planner/core.py").read_text(encoding="utf-8"))
        planner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Planner")
        method = next(node for node in planner.body if isinstance(node, ast.FunctionDef) and node.name == "_commissioning_skill_authorized")
        namespace = {"SKILLS": SKILLS}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "core.py", "exec"), namespace)
        authorize = namespace[method.name]
        channel = {"connected": True, "features": ["inband_params_v1"], "age_ms": 100}
        station = {"adapter": "estun_socket"}
        settings = {}
        core = SimpleNamespace(
            robot_link=SimpleNamespace(status=lambda: {"channels": {"command": channel}}),
            workstation=lambda: station,
            database=SimpleNamespace(setting=lambda key, default=False: settings.get(key, default)),
            _commissioning_prerequisite_blockers=lambda: [],
        )
        for skill in ("approach_pick", "pick", "retreat", "drop"):
            self.assertTrue(authorize(core, skill, {}))
            self.assertEqual(authorize(core, skill, pick_params()), skill == "approach_pick")
            for age in (None, 3001):
                channel["age_ms"] = age
                self.assertFalse(authorize(core, skill, {}))
            channel["age_ms"] = 3000
            self.assertTrue(authorize(core, skill, {}))
            channel["features"] = ["taught_poses_v1"]
            self.assertFalse(authorize(core, skill, {}))
            channel["features"] = ["inband_params_v1"]
            channel["connected"] = False
            self.assertFalse(authorize(core, skill, {}))
            channel["connected"] = True
            settings["maintenance"] = True
            self.assertFalse(authorize(core, skill, {}))
            settings["maintenance"] = False
            station["adapter"] = "other"
            self.assertFalse(authorize(core, skill, {}))
            station["adapter"] = "estun_socket"
        self.assertFalse(authorize(core, "safe_home", {}))
        channel["features"] = ["taught_poses_v1"]
        self.assertTrue(authorize(core, "safe_home", {}))
        self.assertFalse(authorize(core, "safe_home", pick_params()))

