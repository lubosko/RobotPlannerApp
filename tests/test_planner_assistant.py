"""The MCP assistant through the real application: tokens, binding, guard, proposals."""

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from robot_planner.api import create_app
from robot_planner.assistant import ProposalStore


CONFIRMED = {"automatic_mode": True, "no_alarm": True, "tool_active": True, "workspace_clear": True}


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class AssistantApplicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.app = create_app(Path(self.temp.name), interval=0.01)
        self.client = TestClient(self.app, client=("127.0.0.1", 50001))
        self.client.__enter__()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.client.__exit__, None, None, None)
        credentials = dict(username="technician", password="test-password-123")
        self.assertEqual(self.client.post("/api/v1/setup", json=credentials).status_code, 200)
        login = self.client.post("/api/v1/login", json=credentials).json()
        self.client.headers.update({"x-client-id": str(uuid4()), "x-csrf-token": login["csrf"]})
        self.command("control.acquire")
        created = self.client.post("/api/v1/tokens", json={"name": "Codex laptop"})
        self.assertEqual(created.status_code, 200, created.text)
        self.token = created.json()
        self.planner = self.app.state.planner

    # Helpers ---------------------------------------------------------------

    def command(self, action, params=None, expected=200):
        revision = self.client.get("/api/v1/state").json()["revision"]
        response = self.client.post(
            "/api/v1/commands",
            json=dict(request_id=str(uuid4()), expected_revision=revision, action=action, params=params or {}),
        )
        self.assertEqual(response.status_code, expected, response.text)
        return response.json()

    def mcp(self, method, params=None, token=None):
        message = {"jsonrpc": "2.0", "id": 1, "method": method}
        if params is not None:
            message["params"] = params
        return self.client.post(
            "/mcp",
            json=message,
            headers={"Authorization": f"Bearer {token or self.token['token']}"},
        )

    def tool(self, name, arguments=None):
        response = self.mcp("tools/call", {"name": name, "arguments": arguments or {}})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()["result"]
        return result["isError"], json.loads(result["content"][0]["text"])

    def enable(self):
        return self.command("assistant.enable", {"token_id": self.token["id"]})

    def principal(self):
        with self.planner.lock:
            return self.planner.database.token_principal(self.token["token"])

    def events(self, kind):
        with self.planner.lock:
            return [
                (row["actor"], json.loads(row["payload"]))
                for row in self.planner.db.execute("SELECT * FROM events WHERE type=?", (kind,))
            ]

    def propose_inspect(self):
        self.enable()
        error, result = self.tool("request_motion", {"kind": "move_to_pose", "pose": "inspect_a"})
        self.assertFalse(error, result)
        return result["proposal"]

    # Tokens ----------------------------------------------------------------

    def test_token_is_shown_once_and_listed_without_secret(self):
        self.assertTrue(self.token["token"].startswith("rp_"))
        listed = self.client.get("/api/v1/tokens").json()["tokens"]
        self.assertEqual([item["name"] for item in listed], ["Codex laptop"])
        self.assertNotIn("token", listed[0])
        self.assertNotIn(self.token["token"], json.dumps(listed))
        with self.planner.lock:
            receipts = [row[0] for row in self.planner.db.execute("SELECT result FROM receipts")]
            stored = self.planner.db.execute("SELECT token_hash FROM api_tokens").fetchone()[0]
        self.assertFalse(any(self.token["token"] in (value or "") for value in receipts))
        self.assertNotEqual(stored, self.token["token"])
        self.assertEqual(self.events("AssistantTokenCreated")[0][1]["name"], "Codex laptop")

    def test_token_name_and_csrf_are_checked(self):
        self.assertEqual(self.client.post("/api/v1/tokens", json={"name": " "}).status_code, 422)
        response = self.client.post(
            "/api/v1/tokens", json={"name": "x"}, headers={"x-csrf-token": "wrong"}
        )
        self.assertEqual(response.status_code, 403)

    def test_mcp_refuses_missing_wrong_and_revoked_tokens(self):
        self.assertEqual(self.client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}).status_code, 401)
        self.assertEqual(self.mcp("ping", token="rp_not-a-token").status_code, 401)
        self.assertEqual(self.mcp("ping").status_code, 200)
        self.assertEqual(self.client.post(f"/api/v1/tokens/{self.token['id']}/revoke").json(), {"ok": True})
        self.assertEqual(self.mcp("ping").status_code, 401)
        self.assertEqual(self.client.post("/api/v1/tokens/unknown/revoke").status_code, 404)

    def test_mcp_lists_the_tools_and_reads_the_status(self):
        initialized = self.mcp("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}})
        self.assertIn("instructions", initialized.json()["result"])
        names = {tool["name"] for tool in self.mcp("tools/list").json()["result"]["tools"]}
        self.assertIn("request_motion", names)
        error, status = self.tool("get_status")
        self.assertFalse(error, status)
        self.assertFalse(status["assistant"]["enabled_for_this_token"])
        self.assertIn("hint", status)
        self.enable()
        error, status = self.tool("get_status")
        self.assertTrue(status["assistant"]["enabled_for_this_token"])
        self.assertEqual(status["assistant"]["control_held_by"], "technician")

    # Binding and guard ------------------------------------------------------

    def test_token_needs_the_binding_of_the_person_holding_control(self):
        error, result = self.tool("pause_run")
        self.assertTrue(error)
        self.assertEqual(result["error"], "CONTROL_REQUIRED")
        self.enable()
        state = self.client.get("/api/v1/state").json()["assistant"]
        self.assertEqual(state["binding"]["token_name"], "Codex laptop")
        self.assertTrue(state["binding"]["bound_by_me"])
        error, result = self.tool("pause_run")
        self.assertEqual(result["error"], "NO_ACTIVE_TASK")
        self.command("control.release")
        error, result = self.tool("pause_run")
        self.assertEqual(result["error"], "CONTROL_REQUIRED")
        self.assertIsNone(self.client.get("/api/v1/state").json()["assistant"]["binding"])

    def test_only_own_unrevoked_tokens_can_be_bound(self):
        self.command("assistant.enable", {"token_id": "unknown"}, expected=404)
        self.client.post(f"/api/v1/tokens/{self.token['id']}/revoke")
        self.command("assistant.enable", {"token_id": self.token["id"]}, expected=409)

    def test_guard_refuses_motion_confirmations_and_decisions_from_a_token(self):
        self.enable()
        principal = self.principal()
        client = f"assistant:{principal['token_id']}"
        from robot_planner.core import Rejected

        cases = [
            ("tasks.physical.start", {"operator_confirmation": CONFIRMED}, "ASSISTANT_ACTION_NOT_ALLOWED"),
            ("tasks.physical.one.start", {}, "ASSISTANT_ACTION_NOT_ALLOWED"),
            ("commissioning.skill.test", {"skill": "inspect_a", "confirmed": True}, "ASSISTANT_ACTION_NOT_ALLOWED"),
            ("assistant.proposal.decide", {"proposal_id": "x", "decision": "approve"}, "ASSISTANT_ACTION_NOT_ALLOWED"),
            ("assistant.enable", {"token_id": principal["token_id"]}, "ASSISTANT_ACTION_NOT_ALLOWED"),
            ("control.acquire", {}, "ASSISTANT_ACTION_NOT_ALLOWED"),
            ("tasks.physical.one.preview", {"operator_confirmation": CONFIRMED}, "HUMAN_APPROVAL_REQUIRED"),
            ("assistant.proposal.create", {"kind": "move_to_pose", "confirmed": True}, "HUMAN_APPROVAL_REQUIRED"),
        ]
        for action, params, code in cases:
            with self.subTest(action=action):
                with self.assertRaises(Rejected) as raised:
                    self.planner.command(principal, client, str(uuid4()), self.planner.revision, action, params)
                self.assertEqual(raised.exception.code, code)
        refused = self.events("AssistantActionRefused")
        self.assertEqual(len(refused), len(cases))
        self.assertEqual(refused[0][0], "technician [Codex laptop]")

    # Proposals --------------------------------------------------------------

    def test_motion_waits_for_a_person_with_the_four_confirmations(self):
        with patch("robot_planner.core.Planner._commissioning_skill_authorized", return_value=True), \
                patch("robot_planner.core.Planner._test_commissioning_skill",
                      return_value={"state": "completed"}) as skill:
            proposal = self.propose_inspect()
            self.assertEqual(proposal["status"], "pending")
            skill.assert_not_called()
            pending = self.client.get("/api/v1/state").json()["assistant"]["proposals"]
            self.assertEqual(pending[0]["id"], proposal["id"])
            self.assertEqual(pending[0]["summary"], {"pose": "inspect_a"})
            self.command("assistant.proposal.decide",
                         {"proposal_id": proposal["id"], "decision": "approve"}, expected=422)
            skill.assert_not_called()
            decided = self.command(
                "assistant.proposal.decide",
                {"proposal_id": proposal["id"], "decision": "approve", "operator_confirmation": CONFIRMED},
            )
            self.assertEqual(decided["proposal"]["status"], "approved")
            self.assertEqual(skill.call_args.args[0]["skill"], "inspect_a")
            self.assertEqual(skill.call_args.args[1], "technician")
            self.command(
                "assistant.proposal.decide",
                {"proposal_id": proposal["id"], "decision": "approve", "operator_confirmation": CONFIRMED},
                expected=409,
            )
            self.assertEqual(skill.call_count, 1)
        error, waited = self.tool("wait_for_decision", {"proposal_id": proposal["id"], "timeout_s": 1})
        self.assertEqual(waited["proposal"]["status"], "approved")
        created = self.events("AssistantProposalCreated")
        self.assertEqual(created[0][0], "technician [Codex laptop]")
        decided = [payload["status"] for _, payload in self.events("AssistantProposalDecided")]
        self.assertEqual(decided, ["approved"])

    def test_rejection_and_cancellation(self):
        with patch("robot_planner.core.Planner._commissioning_skill_authorized", return_value=True):
            first = self.propose_inspect()
            self.command("assistant.proposal.decide", {"proposal_id": first["id"], "decision": "reject"})
            error, waited = self.tool("wait_for_decision", {"proposal_id": first["id"], "timeout_s": 1})
            self.assertEqual(waited["proposal"]["status"], "rejected")
            error, second = self.tool("request_motion", {"kind": "move_to_pose", "pose": "safe_home"})
            error, cancelled = self.tool("cancel_proposal", {"proposal_id": second["proposal"]["id"]})
            self.assertEqual(cancelled["proposal"]["status"], "cancelled")

    def test_disabling_the_assistant_cancels_its_proposals_and_blocks_approval(self):
        with patch("robot_planner.core.Planner._commissioning_skill_authorized", return_value=True):
            proposal = self.propose_inspect()
            self.command("assistant.disable")
        state = self.client.get("/api/v1/state").json()["assistant"]
        self.assertIsNone(state["binding"])
        self.assertEqual(state["proposals"][0]["status"], "cancelled")
        self.command(
            "assistant.proposal.decide",
            {"proposal_id": proposal["id"], "decision": "approve", "operator_confirmation": CONFIRMED},
            expected=409,
        )

    def test_proposals_are_withdrawn_when_control_ends(self):
        with patch("robot_planner.core.Planner._commissioning_skill_authorized", return_value=True):
            proposal = self.propose_inspect()
        self.command("control.release")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and self.planner.proposals.get(proposal["id"])["status"] == "pending":
            time.sleep(0.05)
        self.assertEqual(self.planner.proposals.get(proposal["id"])["status"], "cancelled")
        self.assertEqual(self.events("AssistantProposalCancelled")[-1][1]["reason"], "BINDING_ENDED")

    def test_a_changed_world_makes_the_proposal_stale(self):
        with patch("robot_planner.core.Planner._commissioning_skill_authorized", return_value=True):
            proposal = self.propose_inspect()
        with self.planner.lock, self.planner.db:
            station = self.planner.workstation()
            self.planner.database.save_profile("workstations", dict(station, revision=station["revision"] + 1))
        with patch("robot_planner.core.Planner._commissioning_skill_authorized", return_value=True), \
                patch("robot_planner.core.Planner._test_commissioning_skill") as skill:
            response = self.command(
                "assistant.proposal.decide",
                {"proposal_id": proposal["id"], "decision": "approve", "operator_confirmation": CONFIRMED},
                expected=409,
            )
            skill.assert_not_called()
        self.assertEqual(response["detail"], "PROPOSAL_STALE")
        self.assertEqual(self.planner.proposals.get(proposal["id"])["status"], "stale")

    def test_a_pose_no_longer_available_refuses_approval_and_is_recorded(self):
        with patch("robot_planner.core.Planner._commissioning_skill_authorized", return_value=True):
            proposal = self.propose_inspect()
        response = self.command(
            "assistant.proposal.decide",
            {"proposal_id": proposal["id"], "decision": "approve", "operator_confirmation": CONFIRMED},
            expected=409,
        )
        self.assertEqual(response["detail"], "ESTUN_TAUGHT_POSE_UNAVAILABLE")
        self.assertEqual(self.planner.proposals.get(proposal["id"])["status"], "stale")
        self.assertEqual(self.events("AssistantProposalDecided")[-1][1]["status"], "stale")

    def test_a_failed_motion_marks_the_proposal_failed(self):
        from robot_planner.core import Rejected

        with patch("robot_planner.core.Planner._commissioning_skill_authorized", return_value=True), \
                patch("robot_planner.core.Planner._test_commissioning_skill",
                      side_effect=Rejected("ESTUN_SKILL_FAILED", 409)):
            proposal = self.propose_inspect()
            self.command(
                "assistant.proposal.decide",
                {"proposal_id": proposal["id"], "decision": "approve", "operator_confirmation": CONFIRMED},
                expected=409,
            )
        stored = self.planner.proposals.get(proposal["id"])
        self.assertEqual(stored["status"], "failed")
        self.assertEqual(stored["result"], {"error": "ESTUN_SKILL_FAILED"})
        self.assertEqual(self.events("AssistantProposalDecided")[-1][1]["error"], "ESTUN_SKILL_FAILED")

    def test_pending_proposals_expire(self):
        clock = FakeClock()
        self.planner.proposals = ProposalStore(monotonic=clock)
        with patch("robot_planner.core.Planner._commissioning_skill_authorized", return_value=True):
            proposal = self.propose_inspect()
        clock.now += 121
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not self.events("AssistantProposalExpired"):
            time.sleep(0.05)
        self.assertEqual(self.events("AssistantProposalExpired")[0][1]["proposal_id"], proposal["id"])
        self.command(
            "assistant.proposal.decide",
            {"proposal_id": proposal["id"], "decision": "approve", "operator_confirmation": CONFIRMED},
            expected=409,
        )

    def test_revoking_the_bound_token_ends_the_binding(self):
        self.enable()
        self.client.post(f"/api/v1/tokens/{self.token['id']}/revoke")
        self.assertIsNone(self.client.get("/api/v1/state").json()["assistant"]["binding"])
        self.assertEqual(self.events("AssistantDisabled")[-1][1]["reason"], "TOKEN_REVOKED")

    def test_capture_needs_the_physical_workstation(self):
        self.enable()
        error, result = self.tool("capture_scene")
        self.assertTrue(error)
        self.assertIn(result["error"], ("ESTUN_WORKSTATION_REQUIRED", "ASSISTANT_CELL_AMBIGUOUS"))


if __name__ == "__main__":
    unittest.main()
