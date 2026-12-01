"""MCP HTTP and tool dispatch tests without planner or controller access."""

import base64
import json
import unittest
from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from robot_planner import __version__
from robot_planner.assistant import ProposalError
from robot_planner.mcp_server import PROTOCOL_VERSIONS, SERVER_INSTRUCTIONS, mount_mcp


METHODS = ("status", "list_parts", "get_run", "get_events", "capture_scene",
           "identify_parts", "preview_pick", "create_part_draft", "add_part_sample",
           "measure_part_limits", "request_motion", "request_part_verification",
           "wait_for_decision", "cancel_proposal", "stop_run", "pause_run")


class FakeService:
    def __init__(self):
        for method in METHODS:
            setattr(self, method, Mock(return_value={"method": method, "value": "súčiastka"}))


class McpServerTests(unittest.TestCase):
    def setUp(self):
        self.principal = dict(user_id=1, username="user", role="operator", token_id="token",
                              token_name="client", via_assistant=True)
        self.service = FakeService()
        self.authenticate = Mock(side_effect=lambda token: self.principal if token == "valid" else None)
        self.get_service = Mock(return_value=self.service)
        app = FastAPI()
        mount_mcp(app, authenticate=self.authenticate, get_service=self.get_service)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.client.headers["Authorization"] = "Bearer valid"

    def rpc(self, method, params=None, **kwargs):
        message = dict(jsonrpc="2.0", id=7, method=method)
        if params is not None:
            message["params"] = params
        return self.client.post("/mcp", json=message, **kwargs)

    def call(self, name, arguments=None):
        return self.rpc("tools/call", dict(name=name, arguments=arguments or {})).json()

    def tool_text(self, reply):
        return json.loads(reply["result"]["content"][0]["text"])

    def test_authentication_and_order(self):
        for auth in ("", "Bearer refused", "Basic valid", "Bearer"):
            response = self.rpc("ping", headers={"Authorization": auth})
            self.assertEqual(response.status_code, 401)
            self.assertEqual(response.headers["www-authenticate"], 'Bearer realm="robot-planner"')
            self.assertEqual(response.json(), {"error": "ASSISTANT_TOKEN_REQUIRED"})
        self.authenticate.reset_mock()
        response = self.rpc("ping", headers={"Origin": "https://foreign.example", "Authorization": ""})
        self.assertEqual(response.status_code, 403)
        self.authenticate.assert_not_called()
        response = self.rpc("ping", headers={"Authorization": "", "MCP-Protocol-Version": "bad"})
        self.assertEqual(response.status_code, 401)

    def test_origin_protocol_and_methods(self):
        for origin in ("https://testserver:8443", "http://localhost:3000", "http://127.0.0.1", "http://[::1]:3000"):
            self.assertEqual(self.rpc("ping", headers={"Origin": origin}).status_code, 200)
        for origin in ("https://evil.example", "null", "http://[", ""):
            self.assertEqual(self.rpc("ping", headers={"Origin": origin}).status_code, 403)
        response = self.client.post("/mcp", content="not json", headers={"MCP-Protocol-Version": "bad"})
        self.assertEqual(response.status_code, 400)
        for method in ("get", "delete"):
            response = getattr(self.client, method)("/mcp")
            self.assertEqual(response.status_code, 405)
            self.assertEqual(response.headers["allow"], "POST")

    def test_initialize_ping_notifications_and_responses(self):
        for version in (*PROTOCOL_VERSIONS, "unknown"):
            response = self.rpc("initialize", {"protocolVersion": version})
            result = response.json()["result"]
            self.assertEqual(result["protocolVersion"], version if version in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0])
            self.assertEqual(result["instructions"], SERVER_INSTRUCTIONS)
            self.assertEqual(result["serverInfo"], dict(name="robot-planner", title="Robot Planner", version=__version__))
            self.assertEqual(result["capabilities"], {"tools": {"listChanged": False}})
            self.assertNotIn("mcp-session-id", response.headers)
        self.assertEqual(self.rpc("ping").json(), {"jsonrpc": "2.0", "id": 7, "result": {}})
        for message in (dict(jsonrpc="2.0", method="notifications/initialized"),
                        dict(jsonrpc="2.0", method="other"),
                        dict(jsonrpc="2.0", id=3, result={}),
                        dict(jsonrpc="2.0", id=3, error={"code": -1, "message": "error"}),
                        dict(jsonrpc="2.0", method="tools/call", params={"name": "stop_run"})):
            response = self.client.post("/mcp", json=message)
            self.assertEqual(response.status_code, 202)
            self.assertEqual(response.content, b"")
        self.get_service.assert_not_called()

    def test_tools_list_and_named_dispatch(self):
        result = self.rpc("tools/list").json()["result"]
        self.assertEqual(len(result["tools"]), 16)
        for tool in result["tools"]:
            self.assertFalse(tool["inputSchema"]["additionalProperties"])
            self.assertFalse(tool["annotations"]["openWorldHint"])
            self.assertNotIn("method", tool)
            self.assertTrue(tool["title"])
            self.assertTrue(tool["description"])
        reply = self.call("get_status")
        self.assertFalse(reply["result"]["isError"])
        self.assertEqual(self.tool_text(reply), {"method": "status", "value": "súčiastka"})
        self.service.status.assert_called_once_with(self.principal)
        self.call("get_events", {"types": ["run"], "limit": 10})
        self.service.get_events.assert_called_once_with(self.principal, types=["run"], limit=10)
        self.assertEqual(self.get_service.call_count, 2)
        for name in ("__getattribute__", "move_joints", "status"):
            self.assertEqual(self.call(name)["error"]["code"], -32602)

    def test_image_result_does_not_mutate_service_data(self):
        data = {"asset_id": "a" * 32, "image_png": b"png bytes"}
        self.service.capture_scene.return_value = data
        reply = self.call("capture_scene")["result"]
        self.assertEqual(json.loads(reply["content"][0]["text"]), {"asset_id": "a" * 32})
        self.assertEqual(reply["content"][1], dict(type="image", data=base64.b64encode(b"png bytes").decode(), mimeType="image/png"))
        self.assertNotIn("structuredContent", reply)
        self.assertIn("image_png", data)

    def test_argument_validation(self):
        sample = dict(asset_id="a" * 32, candidate_id="candidate-3")
        cases = [
            ("get_status", {"extra": 1}), ("get_events", {"limit": True}),
            ("get_events", {"limit": 1.5}), ("get_events", {"limit": 0}),
            ("get_events", {"limit": 101}), ("get_events", {"types": ["a"] * 21}),
            ("get_events", {"types": [1]}), ("list_parts", {"include_drafts": 1}),
            ("identify_parts", {"asset_id": "bad"}), ("preview_pick", {}),
            ("request_motion", {"kind": "arbitrary"}),
            ("create_part_draft", {"name": "", "samples": [sample]}),
            ("create_part_draft", {"name": "a" * 121, "samples": [sample]}),
            ("create_part_draft", {"name": "part", "samples": []}),
            ("create_part_draft", {"name": "part", "samples": [dict(sample, extra=1)]}),
            ("create_part_draft", {"name": "part", "samples": [sample], "dimensions_mm": [1, 2]}),
            ("create_part_draft", {"name": "part", "samples": [sample], "dimensions_mm": [True, 2, 3]}),
            ("add_part_sample", dict(sample, candidate_id="wrong", object_id="part")),
            ("measure_part_limits", dict(object_id="part", labels=[dict(sample, label="wrong")])),
        ]
        for name, arguments in cases:
            with self.subTest(name=name, arguments=arguments):
                reply = self.call(name, arguments)
                self.assertTrue(reply["result"]["isError"])
                self.assertEqual(self.tool_text(reply)["error"], "INVALID_ARGUMENTS")
        self.get_service.assert_not_called()
        self.assertFalse(self.call("create_part_draft", dict(name="part", samples=[sample], dimensions_mm=[0.1, 20, 2000], tolerances_mm=[0, 1, 100]))["result"]["isError"])
        for arguments in (None, [], "bad", False):
            reply = self.rpc("tools/call", {"name": "get_status", "arguments": arguments}).json()
            self.assertEqual(self.tool_text(reply)["error"], "INVALID_ARGUMENTS")

    def test_service_errors_are_tool_errors(self):
        self.service.status.side_effect = ProposalError("REFUSED", 403)
        reply = self.call("get_status")
        self.assertTrue(reply["result"]["isError"])
        self.assertEqual(self.tool_text(reply), dict(error="REFUSED", status=403))
        error = Exception("hidden")
        error.code = "NO_STATUS"
        self.service.status.side_effect = error
        self.assertEqual(self.tool_text(self.call("get_status")), dict(error="NO_STATUS", status=None))
        self.service.status.side_effect = RuntimeError("private traceback")
        with self.assertLogs("robot_planner.mcp_server", level="ERROR"):
            reply = self.call("get_status")
        self.assertEqual(self.tool_text(reply), {"error": "INTERNAL_ERROR"})
        self.assertNotIn("private", json.dumps(reply))

    def test_protocol_errors_and_batch(self):
        self.assertEqual(self.rpc("unknown").json()["error"]["code"], -32601)
        for body in ("{", "NaN", b"\xff"):
            reply = self.client.post("/mcp", content=body).json()
            self.assertEqual(reply["error"]["code"], -32700)
            self.assertIsNone(reply["id"])
        for message in (None, [], 1, {}, {"jsonrpc": "2.0", "method": 1},
                        {"jsonrpc": "2.0", "id": True, "method": "ping"},
                        {"jsonrpc": "2.0", "id": 1, "method": "ping", "params": 2}):
            reply = self.client.post("/mcp", content=json.dumps(message)).json()
            self.assertEqual(reply["error"]["code"], -32600)
        batch = [dict(jsonrpc="2.0", id="request", method="ping"),
                 dict(jsonrpc="2.0", method="notifications/initialized")]
        response = self.client.post("/mcp", json=batch)
        self.assertEqual(response.json(), [dict(jsonrpc="2.0", id="request", result={})])
        self.assertEqual(response.headers["content-type"], "application/json")
        self.assertEqual(self.client.post("/mcp", json=batch[1:]).status_code, 202)


if __name__ == "__main__":
    unittest.main()
