"""The live camera frame for positioning: a JPEG, saved nowhere (2026-10-27)."""

import unittest
from unittest import mock

from PIL import Image

from tests import test_operator_run as base


class LiveFrameTests(unittest.TestCase):
    setUp = base.OperatorStartTests.setUp
    command = base.OperatorStartTests.command

    def test_a_frame_is_returned_and_nothing_is_kept(self):
        core = self.app.state.planner

        def capture(root, asset_id, settings=None):
            root.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (1280, 720), (10, 200, 30)).save(root / f"{asset_id}.png")
            (root / f"{asset_id}.rgbd").mkdir()
            return {}

        with mock.patch.object(core.camera, "capture", capture):
            response = self.client.post("/api/v1/camera/live-frame")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["content-type"], "image/jpeg")
        self.assertEqual(response.content[:2], b"\xff\xd8")
        self.assertEqual(list((core.data / "live").iterdir()), [])

    def test_control_is_required(self):
        self.command("control.release")
        response = self.client.post("/api/v1/camera/live-frame")
        self.assertEqual(response.status_code, 403)


if __name__ == "__main__":
    unittest.main()
