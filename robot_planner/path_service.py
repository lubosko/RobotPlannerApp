"""Path v1: teach a robot path on an inspect_a capture, preview, save and run it.

Specification: ``docs/PATH_V1.md`` (approved by the user on 2026-11-17; dry
path, no output is switched).  The class is a mixin of ``core.Planner``; it
uses the planner's lock, database, camera, robot link and the helpers of the
physical runs.  The path calculations live in ``path_plan``.
"""

from __future__ import annotations

import json
import threading
import time
from uuid import uuid4

from .rgbd import RgbdError, point_from_pixel
from .robot_link import RobotLinkError


def _rejected(code, status=409):
    from .core import Rejected

    return Rejected(code, status)


class PathStopped(Exception):
    """Stop was requested between two chunks of a path run."""


class PathCommandsMixin:
    PATH_BODY_FIELDS = (
        "asset_id",
        "z_mode",
        "height_above_surface_m",
        "approach_m",
        "speed_mm_s",
        "points",
    )
    PATH_POINT_TIMEOUT_S = 10
    path_capture = None

    def _path_command(self, action, p, actor):
        if action == "paths.capture":
            return self._path_capture(p, actor)
        if action == "paths.point_from_pixel":
            return self._path_point_from_pixel(p)
        if action == "paths.preview":
            # Always through the capture context: the client never chooses the
            # cell revision or the plate correction of a path.
            return self._path_preview(self._path_body(p.get("path")))
        if action == "paths.save":
            return self._path_save(p, actor)
        if action == "paths.run":
            return self._path_run_start(p, actor)
        raise _rejected("UNKNOWN_ACTION", 422)

    # Teaching ------------------------------------------------------------

    def _path_capture(self, p, actor):
        """A capture at inspect_a; its plate correction is kept for the clicks."""
        self._idle()
        cell = self._ai_at_inspect_a(p)
        asset = self._capture_physical("path_inspect_a")
        corrected = self._apply_plate_correction(
            asset, cell["inspect_a"], {"candidates": []}, keep_fit=True
        )
        self.path_capture = {
            "asset_id": asset["asset_id"],
            "cell_profile_id": cell["id"],
            "cell_profile_revision": cell["revision"],
            "plate_fit": corrected.get("plate_fit"),
            "plate_correction": corrected.get("plate_correction"),
        }
        self.database.event(
            "PathCaptured",
            {
                "asset_id": asset["asset_id"],
                "cell_profile_id": cell["id"],
                "cell_profile_revision": cell["revision"],
                "plate_correction": corrected.get("plate_correction"),
            },
            actor,
        )
        return {
            "asset_id": asset["asset_id"],
            "url": f"/api/v1/assets/{asset['asset_id']}",
            "cell_profile_id": cell["id"],
            "cell_profile_revision": cell["revision"],
            "plate_correction": corrected.get("plate_correction"),
        }

    def _path_context(self, asset_id):
        """Cell and plate correction of a capture: the pending one or a saved path's."""
        pending = self.path_capture
        if pending and pending["asset_id"] == asset_id:
            return pending
        for path in reversed(self.database.profiles("paths")):
            if path.get("asset_id") == asset_id:
                return {
                    "asset_id": asset_id,
                    "cell_profile_id": path["cell_profile_id"],
                    "cell_profile_revision": path["cell_profile_revision"],
                    "plate_fit": path.get("plate_fit"),
                    "plate_correction": path.get("plate_correction"),
                }
        raise _rejected("PATH_CAPTURE_REQUIRED", 409)

    def _path_point_from_pixel(self, p):
        context = self._path_context(p.get("asset_id"))
        cell = self.database.profile(
            "cells", context["cell_profile_id"], context["cell_profile_revision"]
        )
        bundle = self.asset_path(p["asset_id"]).with_suffix(".rgbd")
        if not bundle.is_dir():
            raise _rejected("DEPTH_NOT_AVAILABLE", 404)
        try:
            point = point_from_pixel(
                bundle, {"camera_to_base": cell["inspect_a"]["camera_to_base"]}, p.get("pixel")
            )
        except RgbdError as error:
            raise _rejected(error.code, 422) from error
        measured = list(point["position_base_m"])
        surface = measured
        if context.get("plate_fit"):
            from .fiducials import apply_plate_correction

            surface = [round(float(value), 6) for value in apply_plate_correction(measured, context["plate_fit"])]
        return {
            "pixel_px": point["pixel_px"],
            "surface_base_m": surface,
            "measured_base_m": measured,
            "depth_spread_m": point["depth_spread_m"],
        }

    def _path_body(self, raw):
        """The fields of a path the client sets, plus the server's capture context."""
        if not isinstance(raw, dict) or any(key not in raw for key in self.PATH_BODY_FIELDS):
            raise _rejected("PATH_POINT_INVALID", 422)
        context = self._path_context(raw["asset_id"])
        body = {key: raw[key] for key in self.PATH_BODY_FIELDS}
        body.update(
            cell_profile_id=context["cell_profile_id"],
            cell_profile_revision=context["cell_profile_revision"],
            plate_fit=context.get("plate_fit"),
            plate_correction=context.get("plate_correction"),
        )
        return body

    # Preview -------------------------------------------------------------

    def _path_robot(self):
        """The active validated robot model, as ``base_to_flange`` loads it."""
        from .mujoco_engine import MuJoCoRobot

        station = self.workstation()
        if not station.get("robot_model_id") or not station.get("robot_model_version"):
            raise _rejected("ROBOT_MODEL_REVISION_REQUIRED", 422)
        record = self.robot_models.get(station["robot_model_id"], station["robot_model_version"])
        if record.get("status") != "validated":
            raise _rejected("ROBOT_MODEL_NOT_VALIDATED", 422)
        return MuJoCoRobot(
            self.robot_models.root / station["robot_model_id"] / station["robot_model_version"],
            record["manifest"],
        )

    def _path_tool(self):
        station = self.workstation()
        try:
            return self.database.profile("tools", station.get("tool_profile_id") or "")
        except ValueError as error:
            raise _rejected("TOOL_PROFILE_REQUIRED", 409) from error

    def _path_override_percent(self):
        speeds = self.database.setting("motion_speeds") or {}
        value = speeds.get("override_percent")
        return value if type(value) is int and 5 <= value <= 100 else 10

    def _path_preview(self, body):
        """Run points, reachability and timing of a path; problems as codes.

        ``body`` is a path with its server context: from ``_path_body`` or a
        saved path profile.
        """
        from .mujoco_engine import SimulationError
        from .path_plan import PathPlanError, estimate_seconds, length_m, reachability, run_points

        override = self._path_override_percent()
        try:
            points = run_points(body)
        except PathPlanError as error:
            return {"points": [], "problems": [error.code], "length_m": None,
                    "estimated_s": None, "override_percent": override}
        problems = []
        try:
            cell = self.database.profile("cells", body["cell_profile_id"], body["cell_profile_revision"])
        except ValueError as error:
            raise _rejected("PROFILE_NOT_FOUND", 404) from error
        tool = self._path_tool()
        tcp = tool.get("tcp_mm_deg")
        if not isinstance(tcp, list) or len(tcp) < 3:
            raise _rejected("TOOL_TCP_REQUIRED", 409)
        robot = self._path_robot()
        try:
            robot.set_positions(cell["inspect_a"]["joint_positions"])
        except SimulationError as error:
            raise _rejected(error.code, 422) from error
        orientation = robot.pose().orientation_xyzw
        checks = reachability(
            robot,
            points,
            float(body["approach_m"]),
            orientation,
            [float(value) / 1000.0 for value in tcp[:3]],
            initial_seed=cell["inspect_a"]["joint_positions"],
        )
        by_index = {}
        extra = []
        for check in checks:
            if check.get("code"):
                problems.append(check["code"])
            if check.get("index") in range(1, len(points) + 1) and check["index"] not in by_index:
                by_index[check["index"]] = check
            else:
                extra.append(check)
        result_points = []
        for point in points:
            check = by_index.get(point["index"], {})
            result_points.append({
                **point,
                "reachable": bool(check.get("reachable")),
                "joint_positions": check.get("joint_positions"),
                "code": check.get("code"),
            })
        return {
            "points": result_points,
            "approach_checks": extra,
            "problems": sorted(set(problems)),
            "joint_names": list(robot.names),
            "length_m": length_m(points),
            "estimated_s": estimate_seconds(points, float(body["approach_m"]), override),
            "override_percent": override,
        }

    # Saving --------------------------------------------------------------

    def _path_save(self, p, actor):
        from .path_plan import PathPlanError, run_points

        body = self._path_body(p)
        name = str(p.get("name", "")).strip()
        if not name or len(name) > 120:
            raise _rejected("INVALID_NAME", 422)
        try:
            run_points(body)
        except PathPlanError as error:
            raise _rejected(error.code, 422) from error
        previous = None
        if p.get("id"):
            try:
                previous = self.database.profile("paths", p["id"])
            except ValueError as error:
                raise _rejected("PROFILE_NOT_FOUND", 404) from error
            if p.get("base_revision") != previous["revision"]:
                raise _rejected("STALE_PROFILE")
        value = {
            "id": previous["id"] if previous else str(uuid4()),
            "name": name,
            "revision": previous["revision"] + 1 if previous else 1,
            "status": "draft",
            **body,
            "saved_ns": time.time_ns(),
        }
        self.database.save_profile("paths", value)
        self.database.event(
            "PathSaved",
            {"id": value["id"], "revision": value["revision"], "name": name,
             "points": len(body["points"]), "asset_id": body["asset_id"]},
            actor,
        )
        return value

    # Running -------------------------------------------------------------

    def _path_run_start(self, p, actor):
        from .path_plan import action_params, chunks, run_points

        dry_run = p.get("dry_run", False)
        if type(dry_run) is not bool:
            raise _rejected("PATH_DRY_RUN_INVALID", 422)
        if self.database.setting("maintenance", False):
            raise _rejected("MAINTENANCE_MODE")
        self._idle()
        confirmation = p.get("operator_confirmation")
        if not isinstance(confirmation, dict) or any(
            confirmation.get(key) is not True for key in self.OPERATOR_CONFIRMATIONS
        ):
            raise _rejected("OPERATOR_CONFIRMATION_REQUIRED", 422)
        if not self._link_ready_for_operator_run():
            raise _rejected("ESTUN_COMMAND_CHANNEL_UNAVAILABLE", 409)
        if "path_v1" not in self._link_features():
            raise _rejected("ESTUN_PATH_UNSUPPORTED", 409)
        try:
            path = self.database.profile("paths", p.get("path_id"))
        except ValueError as error:
            raise _rejected("PROFILE_NOT_FOUND", 404) from error
        try:
            cell = self.database.profile("cells", path["cell_profile_id"])
        except ValueError as error:
            raise _rejected("PROFILE_NOT_FOUND", 404) from error
        if cell["revision"] != path["cell_profile_revision"]:
            # The camera pose of inspect_a may have changed; the points too.
            raise _rejected("PATH_CELL_CHANGED", 409)
        tool = self._path_tool()
        if cell.get("status") != "verified" or tool.get("status") != "verified":
            raise _rejected("PROFILE_NOT_VERIFIED", 409)
        preview = self._path_preview(path)
        if preview["problems"]:
            raise _rejected(preview["problems"][0], 409)
        points = run_points(path)
        # A dry run sends no actions: no output is switched and no wait is made.
        actions = [] if dry_run else action_params(points)
        if actions and "path_actions_v1" not in self._link_features():
            raise _rejected("ESTUN_PATH_ACTIONS_UNSUPPORTED", 409)
        speeds = self.database.setting("motion_speeds")
        authorization = {
            "operator_confirmation": {key: True for key in self.OPERATOR_CONFIRMATIONS},
            "confirmed_ns": time.time_ns(),
        }
        run_id = str(uuid4())
        snapshot = {
            "mode": "path",
            "path": path,
            "cell": cell,
            "tool": tool,
            "speeds": speeds,
            "send_speeds": bool(speeds) and "speeds_v1" in self._link_features(),
            "tool_number": self._tool_number(),
            "points": points,
            "dry_run": dry_run,
            "actions": actions,
            "chunks": chunks(len(points)),
            "approach_m": float(path["approach_m"]),
            "override_percent": self._path_override_percent(),
            "authorization": authorization,
        }
        self.db.execute(
            "INSERT INTO jobs VALUES(?, 'running',?,?,NULL)",
            (run_id, json.dumps(snapshot), time.time()),
        )
        self.database.event(
            "PathRunStarted",
            {"job_id": run_id, "path_id": path["id"], "path_revision": path["revision"],
             "points": len(points), "chunks": len(snapshot["chunks"]), "dry_run": dry_run,
             "actions": len(actions), **authorization},
            actor,
        )
        self.active = {
            "id": run_id,
            "phase": "path_starting",
            "pause": False,
            "stop": False,
            "shutdown": False,
            "verified": 0,
            "scene": None,
            "mode": "path",
            "authorization": "operator_confirmed",
            "method": None,
            "production": None,
            "path": {"id": path["id"], "name": path["name"], "points": len(points),
                     "chunks_done": 0, "chunks": len(snapshot["chunks"]), "at": 0},
        }
        self.job_thread = threading.Thread(
            target=self._run_path_job, args=(run_id, snapshot), daemon=True
        )
        self.job_thread.start()
        return {"job_id": run_id, "mode": "path", "authorization": "operator_confirmed"}

    def _path_skill(self, run_id, skill, params=None, timeout=120, stoppable=True):
        if stoppable and (self.active or {}).get("stop"):
            raise PathStopped()
        command_id = str(uuid4())
        self._physical_event(
            "PhysicalSkillRequested", {"run_id": run_id, "command_id": command_id, "skill": skill}
        )
        result = self.robot_link.dispatch(
            skill, params or {}, timeout=timeout, command_id=command_id
        )
        self._physical_event(
            "PhysicalSkillCompleted", {"run_id": run_id, "command_id": command_id, "skill": skill}
        )
        return result

    def _run_path_job(self, run_id, snapshot):
        from .path_plan import chunk_timeout_s

        state, reason, at, current_chunk = "completed", None, 0, None
        points, approach_m = snapshot["points"], snapshot["approach_m"]
        try:
            if snapshot.get("send_speeds"):
                self.robot_link.dispatch("set_speeds", dict(snapshot["speeds"]), timeout=10)
            self._send_limits()
            number = snapshot.get("tool_number")
            if number is not None:
                self.robot_link.dispatch("set_tool", {"number": number}, timeout=10)
                confirmed = self._confirm_tool(number)
                self._physical_event(
                    "ControllerToolSelected",
                    {"run_id": run_id, "tool_number": number, "confirmed": confirmed},
                )
                if not confirmed:
                    raise _rejected("CONTROLLER_TOOL_MISMATCH")
            self._path_skill(run_id, "inspect_a")
            for point in points:
                self._path_skill(
                    run_id,
                    "path_point",
                    {
                        "index": point["index"],
                        "position_base_m": point["position_base_m"],
                        "speed_mm_s": point["speed_mm_s"],
                        "process": point["process"],
                    },
                    timeout=self.PATH_POINT_TIMEOUT_S,
                )
            # The controller clears a point's actions when the point is stored,
            # so actions always follow every point.
            for action in snapshot.get("actions") or []:
                self._path_skill(run_id, "path_action", dict(action), timeout=self.PATH_POINT_TIMEOUT_S)
            for number_done, chunk in enumerate(snapshot["chunks"], start=1):
                current_chunk = chunk
                self._path_skill(
                    run_id,
                    "path_run",
                    {**chunk, "approach_m": approach_m},
                    timeout=chunk_timeout_s(points, chunk, approach_m, snapshot["override_percent"]),
                )
                at = 0 if chunk["retreat"] else chunk["last"]
                with self.lock:
                    if self.active and self.active.get("path"):
                        self.active["path"].update(chunks_done=number_done, at=at)
                self._physical_event(
                    "PathChunkCompleted",
                    {"run_id": run_id, "first": chunk["first"], "last": chunk["last"],
                     "chunk": number_done, "chunks": len(snapshot["chunks"])},
                )
            self._path_skill(run_id, "inspect_a")
        except PathStopped:
            state, reason = "stopped", "STOP_REQUESTED"
            try:
                if at:
                    # Off the path first, straight up, then back to the taught pose.
                    self._path_skill(
                        run_id,
                        "path_run",
                        {"first": at, "last": at, "approach": False, "retreat": True,
                         "approach_m": approach_m},
                        stoppable=False,
                    )
                self._path_skill(run_id, "inspect_a", stoppable=False)
            except (RobotLinkError, Exception) as error:  # noqa: BLE001 - reported below
                state, reason = "failed", getattr(error, "code", type(error).__name__)
        except RobotLinkError as error:
            state, reason = "failed", error.code
            self._path_recover(run_id, error.code, at, approach_m, current_chunk)
        except Exception as error:  # noqa: BLE001 - every end is recorded
            state, reason = "failed", getattr(error, "code", None) or type(error).__name__
            self._path_recover(run_id, reason, at, approach_m, current_chunk)
        finally:
            with self.lock, self.db:
                self.db.execute(
                    "UPDATE jobs SET state=?,reason=? WHERE id=?", (state, reason, run_id)
                )
                self.active = None
                kind = {"completed": "PathRunFinished", "stopped": "PathRunStopped"}.get(
                    state, "PathRunFailed"
                )
                payload = {"job_id": run_id, "path_id": snapshot["path"]["id"], "state": state,
                           "reason": reason, "at": at}
                if state == "failed" and current_chunk is not None:
                    payload["chunk"] = {"first": current_chunk["first"], "last": current_chunk["last"]}
                self._bump(kind, payload)

    def _path_recover(self, run_id, code, at, approach_m, chunk):
        """Best effort after a failed path run; errors here are not reported.

        After an input timeout the controller has already switched the path
        outputs off and lifted the tool. Otherwise, once a chunk was sent and
        the tool is known to stand on point ``at``, a retreat-only path_run
        switches the outputs off and lifts it. The robot goes back to
        ``inspect_a`` only from a lifted tool; an unknown position is left to
        the operator.
        """
        try:
            if code == "ESTUN_PATH_INPUT_TIMEOUT":
                self._path_skill(run_id, "inspect_a", stoppable=False)
            elif chunk is not None and at:
                self._path_skill(
                    run_id,
                    "path_run",
                    {"first": at, "last": at, "approach": False, "retreat": True,
                     "approach_m": approach_m},
                    stoppable=False,
                )
                self._path_skill(run_id, "inspect_a", stoppable=False)
        except Exception:  # noqa: BLE001 - the original failure is the one reported
            pass
