"""Host checks for path geometry, chunk timing and seeded reachability."""

import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

from robot_planner.path_plan import (
    PathPlanError, chunks, run_points, length_m, estimate_seconds,
    chunk_timeout_s, reachability,
)


def profile():
    return dict(z_mode="per_point", height_above_surface_m=0.01,
                approach_m=0.05, speed_mm_s=20,
                points=[dict(surface_base_m=[0, 0, 0.02], process=True),
                        dict(surface_base_m=[0.1, 0, 0.02])])


class FakeRobot:
    def __init__(self, solutions):
        self.solutions = iter(solutions)
        self.calls = []

    def inverse_kinematics(self, position, orientation, seeds=None):
        self.calls.append((list(position), list(orientation), copy.deepcopy(seeds)))
        solution = next(self.solutions)
        if solution is None:
            raise ValueError("IK_SOLUTION_NOT_FOUND")
        return solution


class PathPlanTests(unittest.TestCase):
    def assert_code(self, path, code):
        with self.assertRaises(PathPlanError) as caught:
            run_points(path)
        self.assertEqual(caught.exception.code, code)

    def test_profile_parameter_validation(self):
        for field, values, code in [
            ("points", [None, [], [{}], [{}] * 201], "PATH_POINTS_COUNT"),
            ("z_mode", [None, "bad", []], "PATH_Z_MODE_INVALID"),
            ("height_above_surface_m", [-0.1, 0.201, True, "0", None, float("nan"), float("inf")], "PATH_HEIGHT_INVALID"),
            ("approach_m", [0, 0.009, 0.301, False, None, float("nan")], "PATH_APPROACH_INVALID"),
            ("speed_mm_s", [4, 401, 20.0, True, None, "20"], "PATH_SPEED_INVALID"),
        ]:
            for value in values:
                with self.subTest(field=field, value=value):
                    path = profile()
                    path[field] = value
                    self.assert_code(path, code)
        self.assert_code(None, "PATH_POINTS_COUNT")

    def test_point_validation(self):
        for xyz in [None, [], [0, 0], [0, 0, 0, 0], [True, 0, 0],
                    ["0", 0, 0], [5.001, 0, 0], [-5.001, 0, 0],
                    [0, float("nan"), 0], [0, 0, float("inf")]]:
            path = profile()
            path["points"][0]["surface_base_m"] = xyz
            self.assert_code(path, "PATH_POINT_INVALID")
        for point in [None, [], {}, {"surface_base_m": [0, 0, 1], "process": 1}]:
            path = profile()
            path["points"][0] = point
            self.assert_code(path, "PATH_POINT_INVALID")

    def test_mapping_bounds_and_no_mutation(self):
        path = profile()
        path["height_above_surface_m"] = 0
        path["points"] = [dict(surface_base_m=[-0.39889, -1, 0.0152]),
                          dict(surface_base_m=[0.33081, 1, 1], process=True)]
        original = copy.deepcopy(path)
        result = run_points(path)
        self.assertEqual(path, original)
        np.testing.assert_allclose(result[0]["controller_mm"], [-1000, 398.89, 15.2])
        self.assertEqual([p["process"] for p in result], [False, True])
        self.assertEqual([p["index"] for p in result], [1, 2])
        for x in [-0.398891, 0.330811]:
            path["points"][0]["surface_base_m"][0] = x
            self.assert_code(path, "PATH_OUT_OF_RANGE")
        path = profile()
        path["height_above_surface_m"] = 0
        path["points"][0]["surface_base_m"][2] = 0.015199
        self.assert_code(path, "PATH_BELOW_FLOOR")
        for height in [0, 0.2]:
            for approach in [0.01, 0.3]:
                for speed in [5, 400]:
                    path = profile()
                    path.update(height_above_surface_m=height, approach_m=approach, speed_mm_s=speed)
                    self.assertEqual(len(run_points(path)), 2)

    def test_spacing_after_plane_mode_and_maximum_count(self):
        path = profile()
        path["points"][1]["surface_base_m"] = [0, 0, 0.03]
        self.assertEqual(len(run_points(path)), 2)
        path["z_mode"] = "plane"
        self.assert_code(path, "PATH_POINTS_TOO_CLOSE")
        path = profile()
        for distance, valid in [(0, False), (0.000999, False), (0.001, True)]:
            path["points"][1]["surface_base_m"][0] = distance
            if valid:
                self.assertEqual(len(run_points(path)), 2)
            else:
                self.assert_code(path, "PATH_POINTS_TOO_CLOSE")
        path["points"] = [dict(surface_base_m=[0, i * 0.002, 0.02]) for i in range(200)]
        self.assertEqual(len(run_points(path)), 200)

    def test_plane_fit_and_median_fallbacks(self):
        path = profile()
        path.pop("z_mode")
        path["points"] = [dict(surface_base_m=[x, y, 0.04 + 0.1*x + 0.2*y])
                          for x, y in [(0, 0), (0.1, 0), (0, 0.1), (0.1, 0.1)]]
        result = run_points(path)
        for source, point in zip(path["points"], result):
            np.testing.assert_allclose(point["surface_base_m"], source["surface_base_m"])
        for xy in [[(0, 0), (0.1, 0)], [(0, 0), (0.1, 0.1), (0.2, 0.2)],
                   [(0, 0), (0.1, 0.1), (0.2, 0.2 + 1e-12)]]:
            path["points"] = [dict(surface_base_m=[x, y, 0.02 + i * 0.01]) for i, (x, y) in enumerate(xy)]
            expected = float(np.median([p["surface_base_m"][2] for p in path["points"]]))
            self.assertTrue(all(p["surface_base_m"][2] == expected for p in run_points(path)))

    def test_chunk_boundaries(self):
        for count in [1, 2, 10, 11, 25, 200]:
            parts = chunks(count)
            self.assertEqual([i for c in parts for i in range(c["first"], c["last"]+1)], list(range(1, count+1)))
            self.assertTrue(all(c["last"] - c["first"] < 10 for c in parts))
            self.assertEqual([c["approach"] for c in parts], [True] + [False] * (len(parts)-1))
            self.assertEqual([c["retreat"] for c in parts], [False] * (len(parts)-1) + [True])
        self.assertEqual(len(chunks(11, 3)), 4)
        for count in [0, -1, 201, True, 1.5]:
            with self.assertRaises(PathPlanError):
                chunks(count)
        for size in [0, 11, True, 1.5]:
            with self.assertRaises(ValueError):
                chunks(10, size)

    def test_timing_and_continuation_segment(self):
        points = run_points(profile())
        self.assertAlmostEqual(length_m(points), 0.1)
        self.assertAlmostEqual(estimate_seconds(points, 0.05, 100), 10)
        slow = estimate_seconds(points, 0.05, 10)
        self.assertGreater(slow, estimate_seconds(points, 0.05, 20))
        part = dict(first=2, last=2, approach=False, retreat=True)
        self.assertAlmostEqual(chunk_timeout_s(points, part, 0.05, 10), 225)
        self.assertGreater(chunk_timeout_s(points, part, 0.05, 10), chunk_timeout_s(points, part, 0.05, 20))
        points[1]["speed_mm_s"] = 40
        self.assertAlmostEqual(estimate_seconds(points, 0.05, 100), 6.25)
        self.assertLess(estimate_seconds(points, 0.05, 10), slow)
        self.assertAlmostEqual(chunk_timeout_s(points, part, 0.05, 10), 112.5)
        self.assertEqual(chunk_timeout_s(points, part, 0.05, 100), 30)
        self.assertEqual(length_m([]), 0)
        self.assertEqual(estimate_seconds([], 0.05, 100), 0)
        for override in [0, -1, 101, True]:
            with self.assertRaises(ValueError):
                estimate_seconds(points, 0.05, override)

    def test_reachability_rotates_tcp_and_seeds_in_motion_order(self):
        robot = FakeRobot([[0], [0.1], [0.2], [0.3]])
        points = run_points(profile())
        result = reachability(robot, points, 0.05, [0, 0, math.sqrt(0.5), math.sqrt(0.5)], [0.01, 0, 0])
        self.assertEqual([p["index"] for p in result], [0, 1, 2, 3])
        self.assertTrue(all(p["reachable"] and p["code"] is None for p in result))
        np.testing.assert_allclose([c[0] for c in robot.calls], [[0, -0.01, 0.08], [0, -0.01, 0.03], [0.1, -0.01, 0.03], [0.1, -0.01, 0.08]], atol=1e-12)
        self.assertEqual([c[2] for c in robot.calls], [None, [[0]], [[0.1]], [[0.2]]])

    def test_jump_threshold_and_unreachable(self):
        robot = FakeRobot([[0], [math.radians(30)], [math.radians(61)], None])
        result = reachability(robot, run_points(profile()), 0.05, [0, 0, 0, 1], [0, 0, 0])
        self.assertEqual([p["code"] for p in result], [None, None, "PATH_CONFIGURATION_JUMP", "PATH_UNREACHABLE"])
        self.assertFalse(result[2]["reachable"])
        self.assertIsNone(result[3]["joint_positions"])
        robot = FakeRobot([[0], None, [1], [1.1]])
        result = reachability(robot, run_points(profile()), 0.05, [0, 0, 0, 1], [0, 0, 0])
        self.assertIsNone(result[2]["code"])
        self.assertEqual(robot.calls[2][2], [[0]])

    def test_real_er7_seeded_ik(self):
        try:
            from robot_planner.mujoco_engine import MuJoCoRobot
        except ImportError as error:
            self.skipTest(f"MuJoCo unavailable: {error}")
        package = Path(__file__).resolve().parents[1] / "CAD/1744092286968624/ER7-910-MI Model-0.1.3.rpprobot"
        if not package.is_file():
            self.skipTest("Licensed ER7 0.1.3 package is unavailable")
        from robot_planner.robot_models import inspect_package
        manifest = inspect_package(package).manifest
        with tempfile.TemporaryDirectory() as temporary, ZipFile(package) as archive:
            archive.extractall(temporary)
            root = Path(temporary)
            robot = MuJoCoRobot(root, manifest)
            reference = json.loads((root / "validation/reference_poses.json").read_text(encoding="utf-8"))["poses"][0]
            joints = [reference["joint_positions"][name] for name in robot.names]
            robot.set_positions(joints)
            pose = robot.pose()
            seeded = robot.inverse_kinematics(pose.position_m, pose.orientation_xyzw, seeds=[joints], iterations=1)
            np.testing.assert_allclose(seeded, joints)
            points = [dict(index=1, position_base_m=list(pose.position_m))]
            result = reachability(robot, points, 0.01, pose.orientation_xyzw, [0, 0, 0])
            self.assertTrue(all(p["reachable"] for p in result), result)


if __name__ == "__main__":
    unittest.main()
