"""Server side of Path actions (docs/PATH_ACTIONS.md): dry run, sending, failures."""

import unittest

from robot_planner.robot_link import RobotLinkError
from tests import test_path_commands as base

ACTIONS = [
    {"type": "set_do", "port": 21, "value": 1},
    {"type": "wait_ms", "ms": 200},
    {"type": "wait_di", "port": 3, "value": 1, "timeout_ms": 5000},
]


class PathActionServerTests(base.PathCommandTests):
    def action_path(self, count=3, actions_at=(0,)):
        points = [[0.01 * index, 0.40, 0.012] for index in range(count)]
        self.command("paths.capture", {"cell_profile_id": "cell"})
        body = self.body(points)
        for index in actions_at:
            body["points"][index]["actions"] = [dict(action) for action in ACTIONS]
        return self.command("paths.save", {**body, "name": "Glue"})

    def run_path(self, path, **extra):
        return self.command("paths.run", {"path_id": path["id"], "operator_confirmation": base.CONFIRMED, **extra})

    def test_actions_follow_the_points_and_precede_the_chunks(self):
        core = self.prepare()
        path = self.action_path(actions_at=(0, 2))
        sent = self.runnable(core, features=("path_v1", "path_actions_v1"))
        self.run_path(path)
        self.wait_finished(core)
        skills = [skill for skill, _, _ in sent]
        self.assertEqual(skills, ["inspect_a"] + ["path_point"] * 3 + ["path_action"] * 6 + ["path_run", "inspect_a"])
        actions = [params for skill, params, _ in sent if skill == "path_action"]
        self.assertEqual([action["index"] for action in actions], list(range(1, 7)))
        self.assertEqual([action["point"] for action in actions], [1, 1, 1, 3, 3, 3])
        event = [e for e in core.database.events(0, 100000) if e["type"] == "PathRunStarted"][-1]
        self.assertEqual((event["payload"]["dry_run"], event["payload"]["actions"]), (False, 6))

    def test_a_dry_run_sends_no_actions_and_needs_no_action_feature(self):
        core = self.prepare()
        path = self.action_path()
        sent = self.runnable(core, features=("path_v1",))
        self.run_path(path, dry_run=True)
        self.wait_finished(core)
        self.assertNotIn("path_action", [skill for skill, _, _ in sent])

    def test_actions_need_the_action_feature(self):
        core = self.prepare()
        path = self.action_path()
        self.runnable(core, features=("path_v1",))
        refused = self.command("paths.run", {"path_id": path["id"], "operator_confirmation": base.CONFIRMED}, 409)
        self.assertEqual(refused["detail"], "ESTUN_PATH_ACTIONS_UNSUPPORTED")
        refused = self.command("paths.run", {"path_id": path["id"], "operator_confirmation": base.CONFIRMED,
                                             "dry_run": "yes"}, 422)
        self.assertEqual(refused["detail"], "PATH_DRY_RUN_INVALID")

    def test_an_input_timeout_returns_to_inspect_a_without_a_retreat(self):
        core = self.prepare()
        path = self.action_path()
        sent = self.runnable(core, features=("path_v1", "path_actions_v1"))
        original = core.robot_link.dispatch

        def dispatch(skill, params=None, **kwargs):
            original(skill, params, **kwargs)
            if skill == "path_run":
                raise RobotLinkError("ESTUN_PATH_INPUT_TIMEOUT")
            return {"state": "completed"}

        core.robot_link.dispatch = dispatch
        started = self.run_path(path)
        self.wait_finished(core)
        skills = [skill for skill, _, _ in sent]
        self.assertEqual(skills[-2:], ["path_run", "inspect_a"])
        self.assertEqual(skills.count("path_run"), 1)
        job = core.db.execute("SELECT state, reason FROM jobs WHERE id=?", (started["job_id"],)).fetchone()
        self.assertEqual((job["state"], job["reason"]), ("failed", "ESTUN_PATH_INPUT_TIMEOUT"))
        failed = [e for e in core.database.events(0, 100000) if e["type"] == "PathRunFailed"][-1]
        self.assertEqual(failed["payload"]["chunk"], {"first": 1, "last": 3})

    def test_a_later_chunk_failure_retreats_from_the_last_known_point(self):
        core = self.prepare()
        path = self.action_path(count=15)
        sent = self.runnable(core, features=("path_v1", "path_actions_v1"))
        original = core.robot_link.dispatch

        def dispatch(skill, params=None, **kwargs):
            original(skill, params, **kwargs)
            if skill == "path_run" and params["first"] == 11:
                raise RobotLinkError("ESTUN_SKILL_FAILED")
            return {"state": "completed"}

        core.robot_link.dispatch = dispatch
        self.run_path(path)
        self.wait_finished(core)
        runs = [params for skill, params, _ in sent if skill == "path_run"]
        self.assertEqual((runs[-1]["first"], runs[-1]["last"], runs[-1]["retreat"]), (10, 10, True))
        self.assertEqual(sent[-1][0], "inspect_a")

    def test_a_first_chunk_failure_leaves_the_robot_where_it_is(self):
        core = self.prepare()
        path = self.action_path()
        sent = self.runnable(core, features=("path_v1", "path_actions_v1"))
        original = core.robot_link.dispatch

        def dispatch(skill, params=None, **kwargs):
            original(skill, params, **kwargs)
            if skill == "path_run":
                raise RobotLinkError("ESTUN_SKILL_FAILED")
            return {"state": "completed"}

        core.robot_link.dispatch = dispatch
        self.run_path(path)
        self.wait_finished(core)
        self.assertEqual(sent[-1][0], "path_run")


# The inherited tests already run in test_path_commands.
for name in [name for name in dir(base.PathCommandTests) if name.startswith("test_")]:
    if not hasattr(PathActionServerTests, name) or name in base.PathCommandTests.__dict__:
        setattr(PathActionServerTests, name, None)

if __name__ == "__main__":
    unittest.main()
