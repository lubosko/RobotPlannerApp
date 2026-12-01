"""Server side of plan point 7: the tool slot sent to the controller and confirmed."""

import threading
import time
import unittest
from unittest import mock

from robot_planner.core import Rejected
from tests import test_operator_run as base


class ToolSelectionTests(unittest.TestCase):
    setUp = base.OperatorStartTests.setUp
    command = base.OperatorStartTests.command

    def tool(self, number):
        core = self.app.state.planner
        patch = mock.patch.object(core.database, "profile", lambda kind, id, revision=None: {"controller_tool_id": number})
        patch.start()
        self.addCleanup(patch.stop)
        return core

    def test_no_tool_is_sent_to_a_program_without_tool_selection(self):
        core = self.tool(2)
        core._link_features = lambda: ["speeds_v1"]
        sent = []
        core.robot_link.dispatch = lambda skill, params=None, **kw: sent.append((skill, params))
        self.assertIsNone(core._send_tool())
        self.assertEqual(sent, [])

    def test_the_profile_slot_is_sent(self):
        core = self.tool(2)
        core._link_features = lambda: ["tool_select_v1"]
        sent = []
        core.robot_link.dispatch = lambda skill, params=None, **kw: sent.append((skill, params))
        self.assertEqual(core._send_tool(), 2)
        self.assertEqual(sent, [("set_tool", {"number": 2})])

    def test_an_id_outside_1_to_255_is_refused(self):
        for number in (0, 256, "2", None):
            core = self.tool(number)
            core._link_features = lambda: ["tool_select_v1"]
            with self.assertRaises(Rejected) as refused:
                core._tool_number()
            self.assertEqual(refused.exception.code, "CONTROLLER_TOOL_SLOT_INVALID")

    def test_the_readback_is_awaited(self):
        core = self.app.state.planner
        core.controller_joint_state = {"active_tool_id": 1}

        def later():
            time.sleep(0.3)
            core.controller_joint_state = {"active_tool_id": 2}

        threading.Thread(target=later, daemon=True).start()
        self.assertTrue(core._confirm_tool(2, wait_s=2.0))
        self.assertFalse(core._confirm_tool(3, wait_s=0.3))

    def test_the_tool_is_selected_as_soon_as_the_program_connects(self):
        # After every RPP_MAIN start the program has no tool and STATUS says 0
        # (2026-10-27); the server selects it at once.
        core = self.tool(3)
        core._link_features = lambda: ["tool_select_v1"]
        sent = []
        core.robot_link.dispatch = lambda skill, params=None, **kw: sent.append((skill, params))
        core._controller_event("EstunSocketConnected", {"channel": "command", "features": ["tool_select_v1"]})
        deadline = time.monotonic() + 3
        while not sent and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(sent, [("set_tool", {"number": 3})])

    def test_an_older_program_gets_no_tool_on_connect(self):
        core = self.tool(3)
        sent = []
        core.robot_link.dispatch = lambda skill, params=None, **kw: sent.append((skill, params))
        core._controller_event("EstunSocketConnected", {"channel": "command", "features": ["speeds_v1"]})
        time.sleep(0.8)
        self.assertEqual(sent, [])


if __name__ == "__main__":
    unittest.main()
