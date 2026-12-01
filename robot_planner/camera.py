"""Driver-host based, bounded RGB-D acquisition with no synthetic fallback."""

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from uuid import uuid4

from .core import Rejected
from .drivers import DriverHost


class Camera:
    """One capture at a time through one process-isolated camera driver.

    The driver host owns the process, its request timeouts and its idle close.
    This class chooses the driver, gives every capture a temporary output
    folder and commits a successful bundle to ``<root>/<asset_id>.rgbd`` with
    the colour image copied to ``<root>/<asset_id>.png``.
    """

    # The old serving worker retried a capture once when it crashed, broke the
    # protocol or timed out; the host has already ended that process, so the
    # retry reaches a fresh one.  Licence, settings, device and bundle errors
    # are never retried.
    RETRY_CODES = frozenset(
        {"CAMERA_DRIVER_EXITED", "CAMERA_DRIVER_PROTOCOL_ERROR", "CAMERA_TIMEOUT"}
    )
    REPLAY_DRIVER = "file-replay"

    def __init__(self, data_root=None, host=None):
        self.lock = threading.Lock()
        self.host = host if host is not None else DriverHost(data_root=data_root)
        self._driver_id = None

    def close(self):
        """Stop every driver process after any active capture finishes.

        The next capture selects a driver again, so a driver installed,
        removed or replaced in the meantime is taken into account.
        """
        with self.lock:
            self._driver_id = None
            self.host.shutdown()

    @staticmethod
    def _summary(record):
        """One discovery record reduced to the fields of the Settings page."""

        manifest = record.get("manifest") or {}
        return {
            "id": manifest.get("id"),
            "name": manifest.get("name"),
            "vendor": manifest.get("vendor"),
            "version": manifest.get("version"),
            "licence": manifest.get("licence"),
            "state": record.get("state"),
            "reason": record.get("reason"),
        }

    def _choose_driver(self):
        """The selected driver id, cached until ``close`` selects again.

        ``ROBOT_PLANNER_CAMERA_DRIVER`` wins when set.  Otherwise the only
        camera driver that is not the file replay one is used, then the file
        replay driver when it is the only one.
        """

        if self._driver_id is not None:
            return self._driver_id
        records = [record for record in self.host.scan() if record["state"] == "active"]
        configured = os.environ.get("ROBOT_PLANNER_CAMERA_DRIVER")
        if configured:
            self._driver_id = configured
            return configured
        real = [record for record in records if record["manifest"]["id"] != self.REPLAY_DRIVER]
        if len(real) == 1:
            chosen = real[0]["manifest"]["id"]
        elif len(real) > 1:
            raise Rejected("CAMERA_DRIVER_AMBIGUOUS", 503)
        elif records:
            chosen = self.REPLAY_DRIVER
        else:
            raise Rejected("CAMERA_DRIVER_NOT_FOUND", 503)
        self._driver_id = chosen
        return chosen

    def _capture_once(self, driver_id, output, settings):
        session = self.host.session(driver_id)
        session.capture(output, settings, None)
        return json.loads((output / "report.json").read_text(encoding="utf-8"))

    def capture(self, root: Path, asset_id: str, settings: dict | None = None):
        if not self.lock.acquire(blocking=False):
            raise Rejected("CAMERA_BUSY", 409)
        temporary = None
        try:
            root = Path(root)
            driver_id = self._choose_driver()
            root.mkdir(parents=True, exist_ok=True)
            # A plain folder, not tempfile.mkdtemp: since Python 3.13 mkdtemp
            # gives a private ACL (SYSTEM, Administrators, owner) on Windows, the
            # bundle moved out of it keeps it, and the service account or another
            # user could not read pictures taken by a server run from source
            # (cell, 2026-11-26).
            temporary = root / f".capture-{uuid4().hex}"
            temporary.mkdir()
            output = temporary / "frames"
            try:
                report = self._capture_once(driver_id, output, settings)
            except Rejected as error:
                if error.code not in self.RETRY_CODES:
                    raise
                # The host ended the failed process.  Clear whatever it left
                # behind before the fresh process is asked for this output.
                if output.exists():
                    shutil.rmtree(output)
                report = self._capture_once(driver_id, output, settings)
            if report.get("passed") is not True:
                raise Rejected("CAMERA_CAPTURE_FAILED", 503)
            shutil.copyfile(output / "color.png", root / (asset_id + ".png"))
            output.rename(root / (asset_id + ".rgbd"))
            return report
        except Rejected:
            raise
        except (OSError, ValueError) as error:
            raise Rejected("CAMERA_CAPTURE_FAILED", 503) from error
        finally:
            if temporary is not None:
                shutil.rmtree(temporary, ignore_errors=True)
            self.lock.release()

    def status(self):
        """Describe the selected camera driver for the Settings page.

        The result carries ``drivers`` (the discovery list), ``driver`` (the
        selected id) or ``error`` (its rejection code), ``describe`` or
        ``describe_error``, and ``devices`` or ``devices_error``.  Failures
        become fields, so this method raises no ``Rejected``.  It may start the
        driver process and ask ``describe`` and ``list_devices``; it never
        opens the device.
        """

        result = {
            "drivers": [],
            "driver": None,
            "error": None,
            "describe": None,
            "describe_error": None,
            "devices": None,
            "devices_error": None,
        }
        try:
            records = self.host.scan()
        except (OSError, Rejected) as error:
            result["error"] = getattr(error, "code", "CAMERA_DRIVER_NOT_FOUND")
            return result
        result["drivers"] = [self._summary(record) for record in records]
        try:
            driver_id = self._choose_driver()
        except Rejected as error:
            result["error"] = error.code
            return result
        result["driver"] = driver_id
        try:
            session = self.host.session(driver_id)
        except Rejected as error:
            # The id was selected but no usable manifest or process backs it.
            result["driver"] = None
            result["error"] = error.code
            return result
        try:
            # A started session caches the describe result; asking again would
            # repeat a request status does not need.
            description = session.description
            if description is None:
                description = session.describe()
            result["describe"] = deepcopy(description)
        except Rejected as error:
            result["describe_error"] = error.code
            return result
        try:
            devices = session.list_devices().get("devices")
            if not isinstance(devices, list):
                result["devices_error"] = "CAMERA_DRIVER_PROTOCOL_ERROR"
            else:
                result["devices"] = devices
        except Rejected as error:
            result["devices_error"] = error.code
        return result

    def run_ai_model(self, model: Path, image: Path, region, imgsz: int, classes: int, score_min: float, margin_mm: float = 0.0):
        """Run an exported AI vision model on one colour image (ai_vision_worker.py)."""

        config_path = Path(__file__).parent.parent / "camera-runtime.json"
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        python = os.environ.get("ROBOT_PLANNER_CAMERA_PYTHON") or config.get("python")
        if python and not Path(python).is_absolute():
            python = config_path.parent / python
        if not python or not Path(python).is_file():
            raise Rejected("CAMERA_RUNTIME_NOT_CONFIGURED", 503)
        with tempfile.TemporaryDirectory(prefix="ai-vision-") as temporary:
            output = Path(temporary) / "result.json"
            try:
                result = subprocess.run(
                    [
                        str(python),
                        str(Path(__file__).with_name("ai_vision_worker.py")),
                        "--model", str(model),
                        "--image", str(image),
                        "--region", ",".join(f"{float(value):.6f}" for value in region),
                        "--imgsz", str(int(imgsz)),
                        "--classes", str(int(classes)),
                        "--score-min", f"{float(score_min):.4f}",
                        # The model sees the crop it was trained on: the
                        # datasets so far are cropped to the plain region.
                        "--margin-mm", f"{float(margin_mm):.1f}",
                        "--output", str(output),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=60,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
            except subprocess.TimeoutExpired as error:
                raise Rejected("AI_VISION_TIMEOUT", 504) from error
            if result.returncode or not output.is_file():
                raise Rejected("AI_VISION_FAILED", 503)
            value = json.loads(output.read_text(encoding="utf-8"))
        if not value.get("passed"):
            raise Rejected(value.get("error") or "AI_VISION_FAILED", 422)
        return value

    def detect_charuco(self, bundle: Path, board: dict):
        """Estimate the ChArUco target pose in the aligned color camera frame."""

        if not self.lock.acquire(blocking=False):
            raise Rejected("CAMERA_BUSY", 409)
        try:
            config_path = Path(__file__).parent.parent / "camera-runtime.json"
            config = json.loads(config_path.read_text()) if config_path.exists() else {}
            python = os.environ.get("ROBOT_PLANNER_CAMERA_PYTHON") or config.get("python")
            if python and not Path(python).is_absolute():
                python = config_path.parent / python
            if not python or not Path(python).is_file():
                raise Rejected("CAMERA_RUNTIME_NOT_CONFIGURED", 503)
            with tempfile.TemporaryDirectory(prefix="charuco-") as temporary:
                output = Path(temporary) / "result.json"
                result = subprocess.run(
                    [
                        str(python),
                        str(Path(__file__).with_name("charuco_worker.py")),
                        "--bundle",
                        str(bundle),
                        "--board",
                        json.dumps(board, separators=(",", ":")),
                        "--output",
                        str(output),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=30,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                if result.returncode or not output.is_file():
                    raise Rejected("CHARUCO_DETECTION_FAILED", 422)
                value = json.loads(output.read_text(encoding="utf-8"))
                if not value.get("passed"):
                    # The worker still reports what it saw; the caller shows it.
                    error = Rejected(value.get("error") or "CHARUCO_DETECTION_FAILED", 422)
                    error.detail = value
                    raise error
                return value
        except Rejected:
            raise
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            raise Rejected("CHARUCO_DETECTION_FAILED", 422) from error
        finally:
            self.lock.release()

    def detect_dot_grid(self, bundle: Path, grid: dict):
        """Estimate the FANUC dot grid pose in the aligned color camera frame."""

        if not self.lock.acquire(blocking=False):
            raise Rejected("CAMERA_BUSY", 409)
        try:
            config_path = Path(__file__).parent.parent / "camera-runtime.json"
            config = json.loads(config_path.read_text()) if config_path.exists() else {}
            python = os.environ.get("ROBOT_PLANNER_CAMERA_PYTHON") or config.get("python")
            if python and not Path(python).is_absolute():
                python = config_path.parent / python
            if not python or not Path(python).is_file():
                raise Rejected("CAMERA_RUNTIME_NOT_CONFIGURED", 503)
            with tempfile.TemporaryDirectory(prefix="dot-grid-") as temporary:
                output = Path(temporary) / "result.json"
                result = subprocess.run(
                    [
                        str(python),
                        str(Path(__file__).with_name("charuco_worker.py")),
                        "--bundle",
                        str(bundle),
                        "--dot-grid",
                        json.dumps(grid, separators=(",", ":")),
                        "--output",
                        str(output),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=30,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                if result.returncode or not output.is_file():
                    raise Rejected("DOT_GRID_DETECTION_FAILED", 422)
                value = json.loads(output.read_text(encoding="utf-8"))
                if not value.get("passed"):
                    # The worker still reports what it saw; the caller shows it.
                    error = Rejected(value.get("error") or "DOT_GRID_DETECTION_FAILED", 422)
                    error.detail = value
                    raise error
                return value
        except Rejected:
            raise
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            raise Rejected("DOT_GRID_DETECTION_FAILED", 422) from error
        finally:
            self.lock.release()

    def detect_markers(self, bundle: Path, spec: dict) -> dict:
        """Detect the requested ArUco reference markers in a stored bundle."""

        if not self.lock.acquire(blocking=False):
            raise Rejected("CAMERA_BUSY", 409)
        try:
            config_path = Path(__file__).parent.parent / "camera-runtime.json"
            config = json.loads(config_path.read_text()) if config_path.exists() else {}
            python = os.environ.get("ROBOT_PLANNER_CAMERA_PYTHON") or config.get("python")
            if python and not Path(python).is_absolute():
                python = config_path.parent / python
            if not python or not Path(python).is_file():
                raise Rejected("CAMERA_RUNTIME_NOT_CONFIGURED", 503)
            with tempfile.TemporaryDirectory(prefix="markers-") as temporary:
                output = Path(temporary) / "result.json"
                result = subprocess.run(
                    [
                        str(python),
                        str(Path(__file__).with_name("charuco_worker.py")),
                        "--bundle",
                        str(bundle),
                        "--markers",
                        json.dumps(spec, separators=(",", ":")),
                        "--output",
                        str(output),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=30,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                if result.returncode or not output.is_file():
                    raise Rejected("MARKER_DETECTION_FAILED", 422)
                value = json.loads(output.read_text(encoding="utf-8"))
                if not value.get("passed"):
                    error = Rejected("MARKER_DETECTION_FAILED", 422)
                    error.detail = value
                    raise error
                return value
        except Rejected:
            raise
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            raise Rejected("MARKER_DETECTION_FAILED", 422) from error
        finally:
            self.lock.release()
