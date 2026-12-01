"""Compatibility checks for the application robot link seam."""

import inspect
import subprocess
import sys
import unittest

from robot_planner import estun_socket, robot_link


class RobotLinkTests(unittest.TestCase):
    def test_registry_has_only_estun_socket(self):
        registry = robot_link.get_robot_link_registry()
        self.assertEqual(registry, {"estun_socket": estun_socket.EstunSocketServer})
        self.assertIs(registry, robot_link.get_robot_link_registry())

    def test_exception_preserves_code_and_message(self):
        error = estun_socket.EstunProtocolError("ESTUN_SKILL_PARAMS_INVALID")
        self.assertIsInstance(error, robot_link.RobotLinkError)
        self.assertEqual(error.code, "ESTUN_SKILL_PARAMS_INVALID")
        self.assertEqual(str(error), error.code)

    def test_server_offers_protocol_members_with_matching_signatures(self):
        members = {
            name for name, value in vars(robot_link.RobotLink).items()
            if not name.startswith("_") and (callable(value) or isinstance(value, staticmethod))
        }
        self.assertEqual(members, {
            "configure", "restart", "close", "status", "dispatch",
            "validate_controller_config",
        })
        for name in members:
            with self.subTest(member=name):
                self.assertEqual(
                    inspect.signature(getattr(robot_link.RobotLink, name)),
                    inspect.signature(getattr(estun_socket.EstunSocketServer, name)),
                )

    def test_controller_config_defaults(self):
        self.assertEqual(estun_socket.EstunSocketServer.validate_controller_config({}), {
            "host": "192.168.6.63", "socket_peer_ip": "192.168.6.63",
            "bind_host": "0.0.0.0", "command_port": 9100, "telemetry_port": 9101,
            "protocol": "RobotPlanner.ESTUN.v1", "robot_id": "ESTUN-ER7",
            "listen_enabled": False, "access_mode": "commissioned_skills_only",
        })

    def test_controller_config_normalization_and_legacy_port(self):
        config = estun_socket.EstunSocketServer.validate_controller_config({
            "host": " 127.0.0.1 ", "socket_peer_ip": " 127.0.0.2 ",
            "port": 12345, "telemetry_port": 12346, "protocol": " custom ",
            "robot_id": "robot", "listen_enabled": 1, "bind_host": "127.0.0.1",
        })
        self.assertEqual(config, {
            "host": "127.0.0.1", "socket_peer_ip": "127.0.0.2",
            "bind_host": "127.0.0.1", "command_port": 12345, "telemetry_port": 12346,
            "protocol": "custom", "robot_id": "robot", "listen_enabled": True,
            "access_mode": "commissioned_skills_only",
        })

    def test_controller_config_invalid_ports(self):
        for key in ("command_port", "telemetry_port"):
            for value in (-1, 65536, True, 1.5, "9100"):
                with self.subTest(key=key, value=value):
                    with self.assertRaises(estun_socket.EstunProtocolError) as caught:
                        estun_socket.EstunSocketServer.validate_controller_config({key: value})
                    self.assertEqual(caught.exception.code, "INVALID_CONTROLLER_PORT")

    def test_controller_config_ports_must_differ(self):
        with self.assertRaises(estun_socket.EstunProtocolError) as caught:
            estun_socket.EstunSocketServer.validate_controller_config({"telemetry_port": 9100})
        self.assertEqual(caught.exception.code, "ESTUN_PORTS_MUST_DIFFER")

    def test_skill_exports_preserve_results_and_exception_identity(self):
        self.assertIs(estun_socket.SKILLS, robot_link.SKILLS)
        self.assertIsNot(estun_socket.validate_skill_parameters, robot_link.validate_skill_parameters)
        valid_pick = {
            "position_base_m": [0, 0, 0], "orientation_xyzw": [0, 0, 0, 1],
            "approach_m": 0.1, "grasp_offset_m": [0, 0, 0], "candidate_id": "part",
        }
        for module in (robot_link, estun_socket):
            error_class = robot_link.RobotLinkError if module is robot_link else estun_socket.EstunProtocolError
            self.assertIsNone(module.validate_skill_parameters("hold", {}))
            self.assertIsNone(module.validate_skill_parameters("approach_pick", valid_pick))
            for skill, params in (("hold", {"free": 1}), ("approach_pick", {}), ("pick", [])):
                with self.subTest(module=module.__name__, skill=skill):
                    with self.assertRaises(error_class) as caught:
                        module.validate_skill_parameters(skill, params)
                    self.assertEqual(caught.exception.code, "ESTUN_SKILL_PARAMS_INVALID")
        server = estun_socket.EstunSocketServer(lambda _value: None)
        with self.assertRaises(estun_socket.EstunProtocolError) as caught:
            server.dispatch("approach_pick", {})
        self.assertEqual(caught.exception.code, "ESTUN_SKILL_PARAMS_INVALID")

    def test_both_import_orders_in_fresh_interpreters(self):
        for first, second in (("robot_link", "estun_socket"), ("estun_socket", "robot_link")):
            with self.subTest(first=first):
                result = subprocess.run([
                    sys.executable, "-c",
                    f"from robot_planner import {first}; from robot_planner import {second}; "
                    "assert robot_link.get_robot_link_registry()['estun_socket'] is estun_socket.EstunSocketServer; "
                    "assert robot_link.validate_skill_parameters is not estun_socket.validate_skill_parameters",
                ], capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
