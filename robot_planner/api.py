"""Authenticated same-origin HTTP API and resumable status stream."""

import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
import mimetypes
import os
import re
from pathlib import Path
import secrets
import shutil
import tempfile
import time
from urllib.parse import urlsplit
from uuid import uuid4, UUID

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict

from .core import Planner, Rejected, camera_settings
from . import lighting
from .camera import Camera
from .robot_models import RobotModelError
from .runtime_urdf import build_runtime_urdf, rewrite_mesh_urls
from .storage import password_hash, password_matches, token_hash
from .vision import normalize_image, synthetic_image
from .rgbd import RgbdError, detect_parts
from .ai_vision import AiVisionError
from .assistant_service import AssistantService
from .mcp_server import mount_mcp
from . import __version__


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=40)
    password: str = Field(min_length=10, max_length=256)


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID
    expected_revision: int = Field(ge=0)
    action: str = Field(max_length=64)
    params: dict = Field(default_factory=dict)


class JointConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid")
    positions: list[float] = Field(min_length=1, max_length=16)


class JointPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: list[float] = Field(min_length=1, max_length=16)
    goal: list[float] = Field(min_length=1, max_length=16)


def default_data():
    return Path(
        os.environ.get(
            "ROBOT_PLANNER_DATA",
            str(Path(os.environ.get("PROGRAMDATA", str(Path.home()))) / "RobotPlanner"),
        )
    )


def create_app(data_dir=None, frontend=None, interval=0.35, dora=False, telemetry=None):
    directory = Path(data_dir) if data_dir else default_data()
    if telemetry is None:
        telemetry = data_dir is None and os.environ.get(
            "ROBOT_PLANNER_DISABLE_TELEMETRY", "0"
        ) != "1"

    @asynccontextmanager
    async def lifespan(app):
        app.state.planner = Planner(
            directory, interval=interval, dora=dora, telemetry=telemetry
        )
        app.state.assistant_service = AssistantService(app.state.planner)
        app.state.login_attempts = {}
        try:
            yield
        finally:
            # The serving camera worker keeps the camera open (T-054).
            app.state.planner.camera.close()
            app.state.planner.close()

    app = FastAPI(title="Robot Planner", version=__version__, lifespan=lifespan)

    def planner():
        return app.state.planner

    def check_origin(origin, host):
        if origin and urlsplit(origin).netloc != host:
            raise Rejected("ORIGIN_REJECTED", 403)

    def authenticate(connection, csrf=False):
        core = planner()
        token = connection.cookies.get("rp_session", "")
        with core.lock:
            row = core.db.execute(
                """SELECT u.id,u.username,u.role,s.token,s.csrf,s.expires
                FROM sessions s JOIN users u ON u.id=s.user_id
                WHERE s.token=? AND u.enabled=1""",
                (token_hash(token),),
            ).fetchone()
            if not row or row["expires"] < time.time():
                raise Rejected("LOGIN_REQUIRED", 401)
            if csrf and not secrets.compare_digest(
                connection.headers.get("x-csrf-token", ""), row["csrf"]
            ):
                raise Rejected("CSRF_REJECTED", 403)
            return dict(
                id=row["id"],
                username=row["username"],
                role=row["role"],
                session=row["token"],
                csrf=row["csrf"],
            )

    def client_id(request):
        value = request.headers.get("x-client-id", "")
        try:
            UUID(value)
        except ValueError:
            raise Rejected("CLIENT_ID_REQUIRED", 422)
        return value

    @app.exception_handler(Rejected)
    async def rejected_handler(request, error):
        return JSONResponse(status_code=error.status, content={"detail": error.code})

    @app.middleware("http")
    async def boundary(request, call_next):
        try:
            if request.method not in ("GET", "HEAD", "OPTIONS"):
                check_origin(request.headers.get("origin"), request.headers.get("host"))
            content_length = request.headers.get("content-length")
            maximum = (
                260 * 1024 * 1024
                if request.url.path == "/api/v1/robot-models/import"
                else 9 * 1024 * 1024
            )
            if content_length and int(content_length) > maximum:
                return JSONResponse(
                    status_code=413, content={"detail": "PAYLOAD_TOO_LARGE"}
                )
            response = await call_next(request)
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["Referrer-Policy"] = "same-origin"
            if request.url.path.startswith("/api"):
                response.headers["Cache-Control"] = "no-store"
            return response
        except Rejected as error:
            return JSONResponse(
                status_code=error.status, content={"detail": error.code}
            )

    @app.get("/api/v1/setup")
    def setup_status(request: Request):
        core = planner()
        with core.lock:
            needed = core.db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
        return {
            "required": needed,
            "local": request.client.host in ("127.0.0.1", "::1"),
        }

    @app.post("/api/v1/setup")
    def setup(credentials: Credentials, request: Request):
        if request.client.host not in ("127.0.0.1", "::1"):
            raise Rejected("LOCAL_SETUP_ONLY", 403)
        core = planner()
        with core.lock, core.db:
            if core.db.execute("SELECT COUNT(*) FROM users").fetchone()[0]:
                raise Rejected("SETUP_COMPLETE")
            core.db.execute(
                "INSERT INTO users VALUES(?,?,?,?,1)",
                (
                    str(uuid4()),
                    credentials.username.strip(),
                    password_hash(credentials.password),
                    "technician",
                ),
            )
            core.database.event("InitialAccountCreated", {}, credentials.username)
        return {"created": True}

    @app.post("/api/v1/login")
    def login(credentials: Credentials, request: Request, response: Response):
        core = planner()
        key = request.client.host
        with core.lock:
            attempts = [
                t for t in app.state.login_attempts.get(key, []) if time.time() - t < 60
            ]
            if len(attempts) >= 5:
                raise Rejected("LOGIN_RATE_LIMIT", 429)
            row = core.db.execute(
                "SELECT * FROM users WHERE username=? AND enabled=1",
                (credentials.username.strip(),),
            ).fetchone()
            if not row or not password_matches(credentials.password, row["password"]):
                app.state.login_attempts[key] = attempts + [time.time()]
                raise Rejected("INVALID_CREDENTIALS", 401)
            app.state.login_attempts[key] = []
            token = secrets.token_urlsafe(32)
            csrf = secrets.token_urlsafe(24)
            with core.db:
                core.db.execute(
                    "INSERT INTO sessions VALUES(?,?,?,?)",
                    (token_hash(token), row["id"], csrf, time.time() + 12 * 3600),
                )
            response.set_cookie(
                "rp_session", token, httponly=True, samesite="strict", max_age=12 * 3600
            )
            return dict(
                username=row["username"], role=row["role"], id=row["id"], csrf=csrf
            )

    @app.get("/api/v1/session")
    def session(request: Request):
        user = authenticate(request)
        return {k: user[k] for k in ("id", "username", "role", "csrf")}

    @app.post("/api/v1/logout")
    def logout(request: Request, response: Response):
        user = authenticate(request, True)
        core = planner()
        with core.lock, core.db:
            core.db.execute("DELETE FROM sessions WHERE token=?", (user["session"],))
            if core.lease and core.lease["session"] == user["session"]:
                core.lease = core.jog = None
                core._bump("ControlReleased", {})
        response.delete_cookie("rp_session")
        return {"ok": True}

    @app.get("/api/v1/state")
    def state(request: Request):
        return planner().state(authenticate(request), client_id(request))

    @app.post("/api/v1/commands")
    def command(value: Command, request: Request):
        return planner().command(
            authenticate(request, True),
            client_id(request),
            str(value.request_id),
            value.expected_revision,
            value.action,
            value.params,
        )

    @app.post("/api/v1/control/heartbeat")
    async def heartbeat(request: Request):
        user = authenticate(request, True)
        payload = await request.json()
        planner().heartbeat(user, client_id(request), payload.get("jog_id"))
        return {"ok": True}

    @app.post("/api/v1/jog/release")
    async def release(request: Request):
        user = authenticate(request, True)
        core = planner()
        with core.lock:
            if core.owns(user, client_id(request)):
                core.jog = None
        return {"ok": True}

    @app.get("/api/v1/profiles/{kind}")
    def profiles(kind: str, request: Request, include_archived: bool = False):
        authenticate(request)
        if kind not in (
            "objects",
            "manipulations",
            "workstations",
            "tools",
            "calibrations",
            "cells",
            "cameras",
            "commissionings",
            "paths",
            "vision_processes",
        ):
            raise Rejected("INVALID_PROFILE_KIND", 404)
        with planner().lock:
            return planner().database.profiles(kind, include_archived=include_archived)

    def robot_model_access(request, require_control=False):
        user = authenticate(request, require_control)
        if user["role"] != "technician":
            raise Rejected("TECHNICIAN_REQUIRED", 403)
        if require_control and not planner().owns(user, client_id(request)):
            raise Rejected("TECHNICIAN_CONTROL_REQUIRED", 403)
        return user

    @app.get("/api/v1/robot-models")
    def robot_models(request: Request):
        authenticate(request)
        with planner().lock:
            return planner().robot_models.list()

    @app.get("/api/v1/robot-models/{model_id}/{version}")
    def robot_model(model_id: str, version: str, request: Request):
        authenticate(request)
        try:
            with planner().lock:
                return planner().robot_models.get(model_id, version)
        except RobotModelError as error:
            raise Rejected(error.code, 404) from error

    @app.post("/api/v1/robot-models/import")
    async def import_robot_model(request: Request, file: UploadFile):
        user = robot_model_access(request, True)
        core = planner()
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=core.data,
                prefix="robot-model-",
                suffix=".rpprobot",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                total = 0
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > 256 * 1024 * 1024:
                        raise Rejected("PAYLOAD_TOO_LARGE", 413)
                    temporary.write(chunk)
            with core.lock:
                core._idle()
                record = core.robot_models.import_package(temporary_path)
                with core.db:
                    core._bump(
                        "RobotModelImported",
                        {
                            "model_id": record["model_id"],
                            "version": record["version"],
                            "package_hash": record["package_hash"],
                        },
                        user["username"],
                    )
                return record
        except RobotModelError as error:
            raise Rejected(error.code, 422) from error
        finally:
            if temporary_path:
                temporary_path.unlink(missing_ok=True)

    @app.post("/api/v1/robot-models/{model_id}/{version}/validate")
    def validate_robot_model(model_id: str, version: str, request: Request):
        user = robot_model_access(request, True)
        core = planner()
        try:
            with core.lock:
                core._idle()
                record = core.robot_models.validate(model_id, version)
                with core.db:
                    core._bump(
                        "RobotModelValidated",
                        {
                            "model_id": model_id,
                            "version": version,
                            "status": record["status"],
                        },
                        user["username"],
                    )
                return record
        except RobotModelError as error:
            status = 404 if error.code == "ROBOT_MODEL_NOT_FOUND" else 422
            raise Rejected(error.code, status) from error

    def simulation_engine(model_id, version):
        from .mujoco_engine import MuJoCoRobot, SimulationError

        core = planner()
        try:
            record = core.robot_models.get(model_id, version)
            engine = MuJoCoRobot(
                core.robot_models.root / model_id / version, record["manifest"]
            )
            return record, engine
        except RobotModelError as error:
            raise Rejected(error.code, 404) from error
        except SimulationError as error:
            raise Rejected(error.code, 422) from error

    @app.post("/api/v1/robot-models/{model_id}/{version}/kinematics")
    def robot_model_kinematics(
        model_id: str,
        version: str,
        configuration: JointConfiguration,
        request: Request,
    ):
        authenticate(request, True)
        from .mujoco_engine import SimulationError

        _, engine = simulation_engine(model_id, version)
        try:
            engine.set_positions(configuration.positions)
        except SimulationError as error:
            raise Rejected(error.code, 422) from error
        pose = engine.pose()
        return {
            "source": "simulation",
            "model_id": model_id,
            "model_version": version,
            "joint_names": engine.names,
            "positions": configuration.positions,
            "flange_pose": {
                "position_m": pose.position_m,
                "orientation_xyzw": pose.orientation_xyzw,
            },
            "collisions": engine.collisions(),
            "safety_authority": False,
        }

    @app.post("/api/v1/robot-models/{model_id}/{version}/plan")
    def robot_model_plan(
        model_id: str,
        version: str,
        request_value: JointPlan,
        request: Request,
    ):
        authenticate(request, True)
        from .mujoco_engine import rrt_connect, SimulationError

        _, engine = simulation_engine(model_id, version)
        try:
            trajectory = rrt_connect(
                request_value.start,
                request_value.goal,
                engine.limits,
                engine.collision_free,
            )
        except SimulationError as error:
            raise Rejected(error.code, 422) from error
        return {
            "source": "planned",
            "model_id": model_id,
            "model_version": version,
            "joint_names": engine.names,
            "trajectory": trajectory,
            "controller_interpolation": False,
            "safety_authority": False,
        }

    @app.get("/api/v1/robot-models/{model_id}/{version}/export")
    def export_robot_model(model_id: str, version: str, request: Request):
        authenticate(request)
        try:
            path = planner().robot_models.package(model_id, version)
        except RobotModelError as error:
            raise Rejected(error.code, 404) from error
        return FileResponse(
            path,
            filename=f"{model_id}-{version}.rpprobot",
            media_type="application/vnd.robotplanner.robot+zip",
        )

    @app.get("/api/v1/robot-models/{model_id}/{version}/files/{relative:path}")
    def robot_model_file(
        model_id: str, version: str, relative: str, request: Request
    ):
        authenticate(request)
        try:
            path = planner().robot_models.file(model_id, version, relative)
        except RobotModelError as error:
            raise Rejected(error.code, 404) from error
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix.lower() == ".urdf":
            media_type = "application/xml"
        return FileResponse(path, media_type=media_type)

    @app.get("/api/v1/runtime/robot.urdf")
    def runtime_robot_description(request: Request):
        authenticate(request)
        core = planner()
        with core.lock:
            station = core.workstation()
            model_id = station.get("robot_model_id")
            version = station.get("robot_model_version")
            if not model_id or not version:
                raise Rejected("ROBOT_MODEL_REVISION_REQUIRED", 404)
            try:
                record = core.robot_models.get(model_id, version)
            except RobotModelError as error:
                raise Rejected(error.code, 404) from error
            directory = core.robot_models.root / model_id / version
            urdf = build_runtime_urdf(
                directory,
                record["manifest"]["flange_link"],
                core._active_tool_profile(station),
            )
            try:
                urdf = rewrite_mesh_urls(urdf)
            except ValueError as error:
                raise Rejected(str(error), 422) from error
        return Response(content=urdf, media_type="application/xml")

    @app.get("/api/v1/users")
    def users(request: Request):
        if authenticate(request)["role"] != "technician":
            raise Rejected("TECHNICIAN_REQUIRED", 403)
        with planner().lock:
            return [
                dict(r)
                for r in planner().db.execute(
                    "SELECT id,username,role,enabled FROM users"
                )
            ]

    # Licence files for drivers (docs/CAMERA_CONTRACT.md, section 6). The
    # server only stores them where drivers look; it never decides whether a
    # licence is valid, the driver does.
    def licence_folder():
        return planner().data / "licences"

    def licence_summary(document):
        payload = document.get("payload") or {}
        return {
            key: payload.get(key)
            for key in ("product", "serial", "customer", "issued", "expires")
        } | {"key_id": document.get("key_id")}

    @app.get("/api/v1/licences")
    def licences(request: Request):
        if authenticate(request)["role"] != "technician":
            raise Rejected("TECHNICIAN_REQUIRED", 403)
        result = []
        folder = licence_folder()
        for path in sorted(folder.glob("*.rpplicense")) if folder.is_dir() else []:
            try:
                document = json.loads(path.read_text(encoding="utf-8"))
                summary = licence_summary(document)
            except (OSError, ValueError, AttributeError):
                summary = {"error": "LICENCE_UNREADABLE"}
            result.append({"file": path.name, **summary})
        return result

    @app.post("/api/v1/licences")
    async def import_licence(request: Request):
        user = authenticate(request, True)
        if user["role"] != "technician":
            raise Rejected("TECHNICIAN_REQUIRED", 403)
        body = await request.body()
        if len(body) > 65536:
            raise Rejected("LICENCE_FILE_INVALID", 422)
        try:
            document = json.loads(body.decode("utf-8"))
            payload = document["payload"]
            valid = (
                type(document.get("licence")) is int and document["licence"] == 1
                and all(isinstance(document.get(key), str) and document[key]
                        for key in ("key_id", "signature"))
                and all(isinstance(payload.get(key), str) and payload[key]
                        for key in ("product", "serial"))
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            valid = False
        if not valid:
            raise Rejected("LICENCE_FILE_INVALID", 422)
        digest = hashlib.sha256(body).hexdigest()[:12]
        safe = re.sub(r"[^A-Za-z0-9._-]", "-", f"{payload['product']}-{payload['serial']}")
        folder = licence_folder()
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{safe}-{digest}.rpplicense"
        (folder / name).write_bytes(body)
        core = planner()
        with core.lock, core.db:
            core.database.event(
                "LicenceImported",
                {"file": name, "actor": user["username"], **licence_summary(document)},
            )
        return {"file": name, **licence_summary(document)}

    def store_asset(data, source):
        core = planner()
        root = core.data / "assets"
        root.mkdir(exist_ok=True)
        id = uuid4().hex
        (root / (id + ".png")).write_bytes(data)
        captured_time_ns = time.time_ns()
        with core.lock, core.db:
            core.database.event(
                "TeachingImageAdded",
                dict(
                    asset_id=id,
                    source=source,
                    depth_available=False,
                    captured_time_ns=captured_time_ns,
                ),
            )
        return dict(
            asset_id=id,
            url=f"/api/v1/assets/{id}",
            source=source,
            depth_available=False,
            captured_time_ns=captured_time_ns,
        )

    def capture_camera(report):
        """Vendor, model and serial of the camera that took a capture.

        Bundle v2 carries them in ``camera`` (docs/CAMERA_CONTRACT.md 2.3);
        today's worker reports only the model, as ``device``.
        """
        camera = (report or {}).get("camera")
        if not isinstance(camera, dict):
            camera = {"model": (report or {}).get("device")}
        return {key: camera.get(key) for key in ("vendor", "model", "serial")}

    def teaching_access(request):
        user = authenticate(request, True)
        if user["role"] != "technician" or not planner().owns(user, client_id(request)):
            raise Rejected("TECHNICIAN_CONTROL_REQUIRED", 403)
        return user

    @app.post("/api/v1/teaching/capture")
    def capture(request: Request, source: str = "synthetic"):
        teaching_access(request)
        if source == "synthetic":
            return store_asset(synthetic_image(), "synthetic")
        # "camera" since phase A6 (docs/CAMERA_DRIVERS_PLAN_A_B.md); "orbbec"
        # stays accepted for clients built before it.
        if source not in ("camera", "orbbec"):
            raise Rejected("INVALID_CAMERA_SOURCE", 422)
        core = planner()
        id = uuid4().hex
        with core.lock:
            profile = core.camera_profile()
        # One camera for the whole server: since T-054 each Camera keeps its
        # own serving worker with the device open, and a second one could not
        # open it (2026-10-24).
        report = core.camera.capture(
            core.data / "assets", id, (profile or {}).get("settings") or None
        )
        captured_time_ns = time.time_ns()
        camera = capture_camera(report)
        with core.lock, core.db:
            core.database.event(
                "TeachingImageAdded",
                dict(
                    asset_id=id,
                    source="camera",
                    camera=camera,
                    depth_available=True,
                    capture=report,
                    captured_time_ns=captured_time_ns,
                ),
            )
        return dict(
            asset_id=id,
            url=f"/api/v1/assets/{id}",
            source="camera",
            camera=camera,
            depth_available=True,
            captured_time_ns=captured_time_ns,
            depth_preview_url=f"/api/v1/assets/{id}/depth-preview",
            capture=report,
        )

    @app.get("/api/v1/camera/driver")
    def camera_driver(request: Request):
        """Installed camera drivers, the chosen one and its devices (phase B3).

        Never opens a device; errors come back as fields, not as a status.
        """
        if authenticate(request)["role"] != "technician":
            raise Rejected("TECHNICIAN_REQUIRED", 403)
        return planner().camera.status()

    @app.post("/api/v1/camera/live-frame")
    def camera_live_frame(request: Request):
        """The current colour image as JPEG, saved nowhere (2026-10-27).

        For positioning the robot while it is jogged: the calibration tab
        polls it about once a second. A capture already running answers
        CAMERA_BUSY and the tab simply asks again.
        """
        teaching_access(request)
        core = planner()
        with core.lock:
            profile = core.camera_profile()
        root = core.data / "live"
        id = uuid4().hex
        try:
            core.camera.capture(root, id, (profile or {}).get("settings") or None)
            from io import BytesIO
            from PIL import Image

            with Image.open(root / f"{id}.png") as image:
                image = image.convert("RGB")
                image.thumbnail((960, 960))
                buffer = BytesIO()
                image.save(buffer, format="JPEG", quality=80)
        finally:
            (root / f"{id}.png").unlink(missing_ok=True)
            shutil.rmtree(root / f"{id}.rgbd", ignore_errors=True)
        return Response(content=buffer.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/v1/laser/live-check")
    def laser_live_check(request: Request):
        teaching_access(request)
        return planner().laser_live_check()

    @app.post("/api/v1/camera/test-capture")
    async def camera_test_capture(request: Request):
        """One capture with the given settings, scored for light.

        Nothing is saved to a profile; the form uses the answer to show what
        the camera really applied and how the scene is lit.
        """
        teaching_access(request)
        payload = await request.json()
        core = planner()
        with core.lock:
            profile = core.camera_profile()
        settings = (
            camera_settings(payload["settings"])
            if "settings" in payload
            else (profile or {}).get("settings")
        )
        region = payload.get("region")
        if region is None:
            with core.lock:
                region = core.default_light_region()
        id = uuid4().hex
        report = core.camera.capture(core.data / "assets", id, settings or None)
        bundle = core.data / "assets" / f"{id}.rgbd"
        try:
            assessment = lighting.assess(bundle, region)
        except lighting.LightingError as error:
            raise Rejected(error.code, 422) from error
        with core.lock, core.db:
            check = core.light_check(bundle, profile)
            core.database.event(
                "CameraTestCaptured",
                dict(
                    asset_id=id,
                    camera_settings=report.get("camera_settings"),
                    lighting=assessment,
                    light_check=check,
                    captured_time_ns=time.time_ns(),
                ),
            )
        return dict(
            asset_id=id,
            url=f"/api/v1/assets/{id}",
            depth_preview_url=f"/api/v1/assets/{id}/depth-preview",
            camera_settings=report.get("camera_settings"),
            lighting=assessment,
            light_check=check,
        )

    @app.get("/api/v1/assets/{id}/depth-preview")
    def depth_preview(id: str, request: Request):
        authenticate(request)
        path = planner().asset_path(id).with_suffix(".rgbd") / "depth_preview.png"
        if not path.is_file():
            raise Rejected("DEPTH_NOT_AVAILABLE", 404)
        return FileResponse(path, media_type="image/png")

    @app.post("/api/v1/teaching/detect/{id}")
    async def detect(id: str, request: Request):
        teaching_access(request)
        payload = await request.json()
        core = planner()
        try:
            cell = core.database.profile(
                "cells", payload["cell_profile_id"], payload.get("cell_profile_revision")
            )
            location = payload.get("location", "inspect_a")
            if location not in ("inspect_a", "inspect_b"):
                raise Rejected("INVALID_INSPECTION_LOCATION", 422)
            bundle = core.asset_path(id).with_suffix(".rgbd")
            if not bundle.is_dir():
                raise Rejected("DEPTH_NOT_AVAILABLE", 404)
            # A region drawn in the cell poses tab is tried before it is saved,
            # so the payload may carry its own; otherwise the profile's is used.
            region = payload.get("region", cell[location].get("detection_region"))
            result = detect_parts(
                bundle,
                {"camera_to_base": cell[location]["camera_to_base"]},
                region,
            )
        except RgbdError as error:
            raise Rejected(error.code, 422) from error
        with core.lock, core.db:
            core.database.event(
                "RgbdDetectionCompleted",
                {
                    "asset_id": id,
                    "cell_profile_id": cell["id"],
                    "cell_profile_revision": cell["revision"],
                    "location": location,
                    "region": result["region"],
                    "region_from_payload": "region" in payload,
                    "candidate_count": len(result["candidates"]),
                },
            )
        return result

    @app.post("/api/v1/calibration/charuco/{id}")
    async def capture_charuco_observation(id: str, request: Request):
        user = teaching_access(request)
        core = planner()
        payload = await request.json()
        bundle = core.asset_path(id).with_suffix(".rgbd")
        if not bundle.is_dir():
            raise Rejected("DEPTH_NOT_AVAILABLE", 404)
        with core.lock:
            if not core._controller_status().get("telemetry_available"):
                raise Rejected("CONTROLLER_TELEMETRY_REQUIRED", 409)
            # The flange pose belongs to the moment of the capture, so it is
            # read before the detector runs, and under the database lock.
            base_to_flange = core.base_to_flange()
        preview_keys = ("corners_px", "marker_corners_px", "marker_count", "image_size")
        try:
            result = core.camera.detect_charuco(bundle, payload.get("board") or {})
        except Rejected as error:
            seen = getattr(error, "detail", None)
            if not isinstance(seen, dict):
                raise
            # The board was not found: answer with what the detector saw, so
            # the calibration tab can draw it. This is not an observation.
            return {
                "passed": False,
                "error": error.code,
                "asset_id": id,
                "corner_count": seen.get("corner_count"),
                "preview": {key: seen.get(key) for key in preview_keys},
            }
        observation = {
            "base_to_flange": base_to_flange,
            "camera_to_target": result["camera_to_target"],
            "asset_id": id,
            "corner_count": result["corner_count"],
            "reprojection_rms_px": result["reprojection_rms_px"],
            # What the detector saw, for the picture in the calibration tab.
            # It is not part of the observation the solver reads.
            "preview": {key: result.get(key) for key in preview_keys},
        }
        with core.lock, core.db:
            core.database.event(
                "CharucoObservationCaptured",
                {
                    "asset_id": id,
                    "corner_count": result["corner_count"],
                    "reprojection_rms_px": result["reprojection_rms_px"],
                },
                user["username"],
            )
        return observation

    @app.post("/api/v1/teaching/upload")
    async def upload(request: Request, file: UploadFile):
        teaching_access(request)
        data = await file.read(8 * 1024 * 1024 + 1)
        try:
            data = normalize_image(data)
        except Exception as error:
            raise Rejected("INVALID_IMAGE", 422) from error
        return store_asset(data, "imported_test_image")

    @app.get("/api/v1/assets/{id}")
    def asset(id: str, request: Request):
        authenticate(request)
        return FileResponse(planner().asset_path(id), media_type="image/png")

    @app.get("/api/v1/jobs")
    def jobs(request: Request):
        authenticate(request)
        with planner().lock:
            return [
                dict(r, snapshot=json.loads(r["snapshot"]))
                for r in planner().db.execute(
                    "SELECT * FROM jobs ORDER BY created DESC LIMIT 100"
                )
            ]

    @app.get("/api/v1/jobs/{id}/export/{format}")
    def export(id: UUID, format: str, request: Request):
        authenticate(request)
        if format not in ("json", "mcap"):
            raise Rejected("INVALID_FORMAT", 422)
        path = planner().data / "runs" / str(id) / ("moveall." + format)
        if not path.is_file():
            raise Rejected("EXPORT_NOT_READY", 404)
        return FileResponse(path, filename=f"robot-planner-{id}.{format}")

    @app.get("/api/v1/events")
    def events(request: Request, after: int = 0):
        authenticate(request)
        with planner().lock:
            return planner().database.events(max(0, after))

    @app.websocket("/api/v1/events/ws")
    async def stream(ws: WebSocket):
        user = None
        client = ws.query_params.get("client_id", "")
        try:
            UUID(client)
            check_origin(ws.headers.get("origin"), ws.headers.get("host"))
            user = authenticate(ws)
            cursor = max(0, int(ws.query_params.get("after", "0")))
            await ws.accept()
            while True:
                authenticate(ws)
                with planner().lock:
                    events = planner().database.events(cursor)
                    if events:
                        cursor = events[-1]["sequence"]
                    state = planner().state(user, client)
                await ws.send_json(dict(state=state, events=events, cursor=cursor))
                await asyncio.sleep(0.25)
        except (WebSocketDisconnect, RuntimeError, Rejected, ValueError):
            try:
                await ws.close(code=1008)
            except RuntimeError:
                pass
        finally:
            if user:
                planner().disconnect(user, client)

    # AI vision (2026-10-15): datasets, training state and models.

    @app.get("/api/v1/ai/datasets/{object_id}")
    def ai_dataset(object_id: str, request: Request):
        authenticate(request)
        core = planner()
        with core.lock:
            try:
                obj = core.database.profile("objects", object_id)
            except ValueError as error:
                raise Rejected("PROFILE_NOT_FOUND", 404) from error
            mount = core._camera_mount()
        try:
            return core.ai_store.load(obj["id"], obj["name"], mount)
        except AiVisionError as error:
            raise Rejected(error.code, 422) from error

    @app.get("/api/v1/ai/datasets/{object_id}/images/{item_id}")
    def ai_dataset_image(object_id: str, item_id: str, request: Request):
        authenticate(request)
        core = planner()
        if len(item_id) != 32 or any(char not in "0123456789abcdef" for char in item_id):
            raise Rejected("AI_DATASET_ITEM_NOT_FOUND", 404)
        with core.lock:
            mount = core._camera_mount()
        try:
            path = core.ai_store.folder(object_id, mount) / "images" / f"{item_id}.png"
        except AiVisionError as error:
            raise Rejected(error.code, 422) from error
        if not path.is_file():
            raise Rejected("AI_DATASET_ITEM_NOT_FOUND", 404)
        return FileResponse(path, media_type="image/png")

    @app.get("/api/v1/ai/training")
    def ai_training(request: Request):
        authenticate(request)
        core = planner()
        with core.lock, core.db:
            return core.ai_training_status()

    @app.get("/api/v1/calibration/reference")
    def reference_measurements(request: Request):
        authenticate(request)
        core = planner()
        with core.lock:
            return {
                "measurements": core.database.setting("reference_measurements", []) or [],
                "pending": getattr(core, "reference_pending", None),
            }

    @app.get("/api/v1/ai/models")
    def ai_models(request: Request):
        authenticate(request)
        core = planner()
        with core.lock:
            return {
                "models": core.database.profiles("ai_models"),
                "active": core.database.setting("ai_part_models", {}) or {},
                "mount": core._camera_mount(),
            }

    @app.get("/health")
    def health():
        core = planner()
        foxglove = core.telemetry.status() if core.telemetry else {
            "state": "stopped",
            "port": 8765,
            "error_code": "TELEMETRY_DISABLED",
        }
        # The planner's database connection is shared by every thread; reading
        # it here without the lock broke a command running at the same moment
        # (PROFILE_NOT_FOUND and a 500, seen on the cell on 2026-10-14).
        with core.lock:
            physical_motion_enabled = core.physical_ready()
            controller = core._controller_status()
        return {
            "application": "Robot Planner",
            "version": __version__,
            "physical_motion_enabled": physical_motion_enabled,
            "hardware_connected": controller.get("connected", False),
            "controller": controller,
            "foxglove": foxglove,
        }

    # Language-model clients (MCP assistant, plan of 2026-10-30) -------------

    def authenticate_token(secret):
        core = planner()
        with core.lock:
            return core.database.token_principal(secret)

    mount_mcp(
        app,
        authenticate=authenticate_token,
        get_service=lambda: app.state.assistant_service,
    )

    @app.get("/api/v1/tokens")
    def list_tokens(request: Request):
        user = authenticate(request)
        core = planner()
        with core.lock:
            return {"tokens": core.database.tokens(user["id"])}

    @app.post("/api/v1/tokens")
    async def create_token(request: Request):
        # Not a command: a command's result is kept in its receipt, and the
        # secret must exist only in this one answer.
        user = authenticate(request, True)
        try:
            payload = await request.json()
        except ValueError as error:
            raise Rejected("INVALID_REQUEST", 422) from error
        if not isinstance(payload, dict):
            raise Rejected("INVALID_REQUEST", 422)
        core = planner()
        with core.lock, core.db:
            try:
                token = core.database.create_token(user["id"], payload.get("name"))
            except ValueError as error:
                raise Rejected(str(error), 422) from error
            core.database.event(
                "AssistantTokenCreated",
                {"token_id": token["id"], "name": token["name"]},
                user["username"],
            )
        return token

    @app.post("/api/v1/tokens/{token_id}/revoke")
    def revoke_token(token_id: str, request: Request):
        user = authenticate(request, True)
        core = planner()
        with core.lock, core.db:
            try:
                core.database.revoke_token(user["id"], token_id)
            except ValueError as error:
                raise Rejected("TOKEN_NOT_FOUND", 404) from error
            core.database.event("AssistantTokenRevoked", {"token_id": token_id}, user["username"])
            binding = core._assistant_binding()
            if binding and binding["token_id"] == token_id:
                # A revoked token stops acting at once, not when control ends.
                core.lease.pop("assistant", None)
                core._assistant_cancel_pending(token_id)
                core._bump(
                    "AssistantDisabled",
                    {"token_id": token_id, "token_name": binding["token_name"], "reason": "TOKEN_REVOKED"},
                    user["username"],
                )
        return {"ok": True}

    @app.get("/robot-planner-ca.crt")
    def local_ca():
        path = directory / "tls" / "robot-planner-ca.crt"
        if not path.is_file():
            raise Rejected("TLS_CA_NOT_AVAILABLE", 404)
        return FileResponse(path, media_type="application/x-x509-ca-cert", filename=path.name)

    static = (
        Path(frontend)
        if frontend
        else Path(__file__).resolve().parent.parent / "frontend" / "dist"
    )
    if static.is_dir():
        app.mount("/", StaticFiles(directory=static, html=True), name="ui")
    return app
