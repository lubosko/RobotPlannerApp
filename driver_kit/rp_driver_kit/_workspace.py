# SPDX-License-Identifier: Apache-2.0
"""Temporary workspaces that retain their parent directory's Windows ACL."""

import os
from pathlib import Path
import shutil
import tempfile
import uuid


class TemporaryWorkspace:
    """Create an exclusive random directory and remove only that directory.

    On Windows inherit the user's temp folder ACL. Python 3.14's special
    mkdir(0o700) ACL can exclude a restricted process token that created it.
    On POSIX explicitly retain owner-only access.
    """

    def __init__(self, prefix="rp-driver-", parent=None):
        root = Path(parent) if parent is not None else Path(tempfile.gettempdir())
        self.path = root.resolve() / (prefix + uuid.uuid4().hex)
        self.path.mkdir(mode=0o777 if os.name == "nt" else 0o700)
        self.name = str(self.path)

    def cleanup(self):
        if self.path.exists():
            shutil.rmtree(self.path)

    def __enter__(self):
        return self.name

    def __exit__(self, *exc):
        self.cleanup()
