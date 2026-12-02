"""Folders the server creates under its data directory inherit its permissions.

Since Python 3.13, ``tempfile.mkdtemp`` gives a folder a private ACL on Windows
(SYSTEM, Administrators, owner only). A capture bundle or an imported robot
model moved out of such a folder kept it, so the service account could not read
what a server run from source had written (cell, 2026-11-26).
"""

import os
from pathlib import Path
import shutil
import subprocess
import unittest
from unittest import mock
from uuid import uuid4

from robot_planner.camera import Camera


def explicit_entries(path: Path) -> list[str]:
    """ACL lines of ``path`` that are not inherited from its parent."""

    output = subprocess.run(
        ["icacls", str(path)], capture_output=True, text=True, check=True
    ).stdout
    lines = [line.strip() for line in output.splitlines() if ":" in line]
    # The first line starts with the path itself; drop it from that line.
    if lines:
        lines[0] = lines[0][len(str(path)):].strip()
    return [line for line in lines if line and "(I)" not in line and "Successfully" not in line]


@unittest.skipUnless(os.name == "nt", "Windows ACLs only")
class CaptureBundlePermissionTests(unittest.TestCase):
    def test_capture_bundle_inherits_the_assets_folder_acl(self):
        # Not under a TemporaryDirectory: that folder is itself private, and
        # its children show the same entries without the inherited flag.
        top = Path(__file__).resolve().parent.parent / "tmp" / f"acl-test-{uuid4().hex}"
        top.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, top, True)
        root = top / "data" / "assets"
        root.mkdir(parents=True)
        # The folder that stands for the data directory must inherit its ACL.
        # Some machines (the GitHub runner) add an explicit entry to every new
        # folder; the check below means nothing there.
        if explicit_entries(root):
            self.skipTest("new folders here get explicit ACL entries")
        camera = Camera(host=mock.Mock())

        def capture_once(driver_id, output, settings):
            output.mkdir()
            (output / "color.png").write_bytes(b"png")
            return {"passed": True}

        with mock.patch.object(camera, "_choose_driver", return_value="fake"), mock.patch.object(
            camera, "_capture_once", side_effect=capture_once
        ):
            camera.capture(root, "asset")
        bundle = root / "asset.rgbd"
        self.assertTrue(bundle.is_dir())
        self.assertEqual(explicit_entries(bundle), [])
        self.assertEqual([p.name for p in root.iterdir() if p.name.startswith(".capture-")], [])


if __name__ == "__main__":
    unittest.main()
