"""Host checks for path action validation, ordering and timing."""

import copy
import unittest

from robot_planner.path_plan import (
    PathPlanError, action_params, chunk_timeout_s, chunks, estimate_seconds, run_points,
)
from robot_planner.robot_link import encode_path_action_parameters
from tests.test_path_plan import profile


ACTIONS = [dict(type="set_do", port=21, value=1), dict(type="wait_ms", ms=200),
           dict(type="wait_di", port=10, value=0, timeout_ms=5000)]


class PathPlanActionTests(unittest.TestCase):
    def assert_actions_code(self, actions, code="PATH_ACTION_INVALID"):
        path = profile()
        path["points"][0]["actions"] = actions
        with self.assertRaises(PathPlanError) as caught:
            run_points(path)
        self.assertEqual(caught.exception.code, code)

    def test_missing_empty_and_normalized_actions_without_mutation(self):
        path = profile()
        self.assertEqual([p["actions"] for p in run_points(path)], [[], []])
        path["points"][0]["actions"] = copy.deepcopy(ACTIONS)
        path["points"][1]["actions"] = []
        original = copy.deepcopy(path)
        points = run_points(path)
        self.assertEqual(path, original)
        self.assertEqual([p["actions"] for p in points], [ACTIONS, []])
        points[0]["actions"][0]["value"] = 0
        points[0]["actions"].append(dict(type="wait_ms", ms=1))
        self.assertEqual(path, original)

    def test_invalid_containers_types_and_keys(self):
        for actions in (None, {}, (), "", True, 1):
            with self.subTest(actions=actions):
                self.assert_actions_code(actions)
        for action in (None, [], {}, "wait_ms", True, 1,
                       dict(type=None), dict(type=[]), dict(type={}), dict(type="other")):
            with self.subTest(action=action):
                self.assert_actions_code([action])
        for action in ACTIONS:
            self.assert_actions_code([{**action, "extra": 0}])
            for key in action:
                self.assert_actions_code([{k: v for k, v in action.items() if k != key}])
        for action in (dict(type="wait_ms", ms=1, port=0),
                       dict(type="set_do", port=9, value=1, ms=0),
                       dict(type="wait_di", port=1, value=1, ms=100)):
            self.assert_actions_code([action])

    def test_integer_types_ranges_and_reserved_port(self):
        for action in ACTIONS:
            for field in set(action) - {"type"}:
                for bad in (None, True, False, 1.0, "1", [], {}, float("nan"), float("inf")):
                    with self.subTest(action=action, field=field, bad=bad):
                        self.assert_actions_code([{**action, field: bad}])
        for kind in ("set_do", "wait_di"):
            good = dict(type=kind, port=9, value=0)
            if kind == "wait_di":
                good["timeout_ms"] = 100
            for port in (-1, 0, 65):
                self.assert_actions_code([{**good, "port": port}])
            for value in (-1, 2):
                self.assert_actions_code([{**good, "value": value}])
            if kind == "set_do":
                # SetDO8421 accepts DO 9..256 only (ESTUN Editor instruction table).
                for port in (1, 8):
                    self.assert_actions_code([{**good, "port": port}])
            for port in ((9, 11, 64) if kind == "set_do" else (1, 9, 11, 64)):
                for value in (0, 1):
                    path = profile()
                    path["points"][0]["actions"] = [{**good, "port": port, "value": value}]
                    self.assertEqual(run_points(path)[0]["actions"], path["points"][0]["actions"])
        for ms in (-1, 0, 60001):
            self.assert_actions_code([dict(type="wait_ms", ms=ms)])
        for ms in (-1, 0, 99, 60001):
            self.assert_actions_code([dict(type="wait_di", port=1, value=1, timeout_ms=ms)])
        for value in (0, 1):
            self.assert_actions_code([dict(type="set_do", port=10, value=value)], "PATH_ACTION_PORT_RESERVED")
        path = profile()
        path["points"][0]["actions"] = [dict(type="wait_di", port=10, value=1, timeout_ms=100)]
        run_points(path)
        for ms in (1, 60000):
            path["points"][0]["actions"] = [dict(type="wait_ms", ms=ms)]
            run_points(path)
        for ms in (100, 60000):
            path["points"][0]["actions"] = [dict(type="wait_di", port=64, value=1, timeout_ms=ms)]
            run_points(path)

    def test_per_point_and_path_action_limits(self):
        action = dict(type="wait_ms", ms=1)
        self.assert_actions_code([action] * 9, "PATH_ACTIONS_TOO_MANY")
        path = profile()
        path["points"] = [dict(surface_base_m=[0, i * 0.002, 0.02], actions=[dict(action)] * 8)
                          for i in range(25)]
        points = run_points(path)
        self.assertEqual(sum(len(p["actions"]) for p in points), 200)
        self.assertEqual(len(action_params(points)), 200)
        path["points"].append(dict(surface_base_m=[0, 0.05, 0.02], actions=[action]))
        with self.assertRaisesRegex(PathPlanError, "PATH_ACTIONS_TOO_MANY"):
            run_points(path)

    def test_action_params_preserves_point_and_action_order(self):
        path = profile()
        path["points"][0]["actions"] = copy.deepcopy(ACTIONS)
        path["points"][1]["actions"] = [dict(type="set_do", port=21, value=0)]
        points = run_points(path)
        original = copy.deepcopy(points)
        params = action_params(points)
        self.assertEqual(params, [
            dict(index=1, point=1, type="set_do", port=21, value=1, ms=0),
            dict(index=2, point=1, type="wait_ms", port=0, value=0, ms=200),
            dict(index=3, point=1, type="wait_di", port=10, value=0, ms=5000),
            dict(index=4, point=2, type="set_do", port=21, value=0, ms=0),
        ])
        self.assertEqual(points, original)
        for item in params:
            encode_path_action_parameters(item)
        self.assertEqual(action_params([]), [])
        self.assertEqual(action_params(run_points(profile())), [])
        # Empty points keep their indices in the flattened upload.
        points[0]["actions"] = []
        self.assertEqual(action_params(points), [dict(index=1, point=2, type="set_do", port=21, value=0, ms=0)])

    def test_preview_includes_delays_independent_of_override(self):
        path = profile()
        plain = run_points(path)
        path["points"][0]["actions"] = copy.deepcopy(ACTIONS)
        path["points"][1]["actions"] = [dict(type="wait_ms", ms=60000)]
        points = run_points(path)
        for override in (10, 100):
            self.assertAlmostEqual(estimate_seconds(points, 0.05, override),
                                   estimate_seconds(plain, 0.05, override) + 60.2)
        self.assertEqual(estimate_seconds([], 0.05, 100), 0)

    def test_chunk_timeout_includes_only_target_actions_before_margin(self):
        path = profile()
        path["points"] = [dict(surface_base_m=[0, i * 0.002, 0.02]) for i in range(11)]
        plain = run_points(path)
        path["points"][0]["actions"] = [dict(type="wait_ms", ms=60000)]
        path["points"][9]["actions"] = [dict(type="wait_di", port=1, value=1, timeout_ms=60000)]
        path["points"][10]["actions"] = [dict(type="wait_ms", ms=20000),
                                          dict(type="wait_di", port=2, value=0, timeout_ms=10000)]
        points = run_points(path)
        first, last = chunks(len(points))
        # The first ten points contain 120 seconds of bounded waits.
        self.assertAlmostEqual(chunk_timeout_s(points, first, 0.05, 100), 3 * (3.4 + 120))
        # The preceding point contributes travel but its actions already ran.
        self.assertAlmostEqual(chunk_timeout_s(points, last, 0.05, 100), 3 * (2.6 + 30))
        self.assertEqual(chunk_timeout_s(plain, last, 0.05, 100), 30)
        # Override affects travel only, including the continuation segment.
        self.assertAlmostEqual(chunk_timeout_s(points, last, 0.05, 10), 3 * (26 + 30))
