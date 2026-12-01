"""The service behind the MCP tools (plan approved 2026-10-30).

Every tool of ``mcp_server`` calls one method here with the principal of the
token.  Anything that changes state goes through ``Planner.command`` under the
token's identity, so roles, control, the assistant guard, receipts and the
audit apply exactly as for a person; reading uses the planner's lock.  The
methods return plain JSON values; ``image_png`` (bytes) becomes the picture the
model sees, and the same picture is stored as an asset for the approval
dialog.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import math
import time
from uuid import uuid4

from .core import Rejected
from .planner_assistant import plain
from .scene_overlay import render_scene

LOGGER = logging.getLogger(__name__)
# A picture for the model costs tokens; the approval dialog shows the same one.
OVERLAY_MAX_WIDTH = 1024
NOISY_EVENTS = ("PhysicalJointState", "EstunLinkFrameSample", "CommandAccepted")
EVENT_PAYLOAD_LIMIT = 2000
POSE_TOLERANCE_RAD = math.radians(1)
PREVIEW_MAX_AGE_S = 300


class AssistantService:
    def __init__(self, planner):
        self.planner = planner
        # The picture made for a preview, reused by the pick proposal.
        self._preview_images = {}

    # Helpers ---------------------------------------------------------------

    @staticmethod
    def _client(principal):
        return f"assistant:{principal['token_id']}"

    def _command(self, principal, action, params=None):
        """Run one command as the token; a state that moved on is retried."""

        for attempt in range(3):
            try:
                return self.planner.command(
                    principal,
                    self._client(principal),
                    str(uuid4()),
                    self.planner.revision,
                    action,
                    params or {},
                )
            except Rejected as error:
                if error.code != "STALE_STATE" or attempt == 2:
                    raise
        raise Rejected("STALE_STATE")

    def _overlay(self, asset_id, candidates, *, region=None, labels=None, pick_px=None):
        """Draw the scene and store it as an asset; None when it cannot be drawn."""

        planner = self.planner
        try:
            with planner.lock:
                source = planner.asset_path(asset_id)
            image = render_scene(
                source,
                [
                    {
                        "candidate_id": candidate["candidate_id"],
                        "bbox_px": [int(value) for value in candidate["bbox_px"]],
                        "clipped": bool(candidate.get("clipped")),
                    }
                    for candidate in candidates
                    if candidate.get("bbox_px")
                ],
                region=region,
                labels=labels,
                pick_px=pick_px,
                max_width=OVERLAY_MAX_WIDTH,
            )
        except (Rejected, ValueError, OSError, KeyError, TypeError):
            LOGGER.exception("Assistant overlay for %s could not be drawn", asset_id)
            return None, None
        image_id = uuid4().hex
        (planner.data / "assets" / f"{image_id}.png").write_bytes(image)
        return image_id, image

    @staticmethod
    def _with_image(result, image_id, image):
        result = dict(result)
        result["image_asset_id"] = image_id
        if image is not None:
            result["image_png"] = image
        return result

    # Reading ---------------------------------------------------------------

    def status(self, principal):
        planner = self.planner
        with planner.lock:
            station = planner.workstation()
            binding = planner._assistant_binding()
            lease = planner.lease if planner.lease and planner.lease["expires"] > time.monotonic() else None
            telemetry = planner.controller_joint_state or {}
            received_ns = telemetry.get("received_time_ns")
            fresh = type(received_ns) is int and time.time_ns() - received_ns <= 3_000_000_000
            positions = telemetry.get("positions") or []
            try:
                cell = planner._assistant_cell()
            except Rejected:
                cell = None
            at_pose = None
            if cell and fresh:
                taught = {
                    "inspect_a": (cell.get("inspect_a") or {}).get("joint_positions"),
                    "inspect_b": (cell.get("inspect_b") or {}).get("joint_positions"),
                    "safe_home": cell.get("safe_home"),
                    "move_above_b": cell.get("above_b"),
                }
                for name, target in taught.items():
                    if (
                        isinstance(target, list)
                        and len(target) == len(positions)
                        and all(abs(a - b) <= POSE_TOLERANCE_RAD for a, b in zip(positions, target))
                    ):
                        at_pose = name
                        break
            link_ready = planner._link_ready_for_operator_run()
            busy = planner.busy()
            active = (
                {key: planner.active.get(key) for key in ("id", "phase", "pause", "stop", "mode", "method")}
                if planner.active
                else None
            )
            enabled = bool(binding and binding["token_id"] == principal["token_id"])
            destination = planner.database.setting("destination_points") or {}
            result = {
                "workstation": {
                    "id": station.get("id"),
                    "name": station.get("name"),
                    "adapter": station.get("adapter"),
                },
                "camera_mount": planner._camera_mount(),
                "cell_profile": (
                    {"id": cell["id"], "name": cell.get("name"), "revision": cell["revision"]}
                    if cell
                    else None
                ),
                "assistant": {
                    "enabled_for_this_token": enabled,
                    "bound_token_name": binding["token_name"] if binding else None,
                    "control_held_by": lease["username"] if lease else None,
                    "your_role": principal.get("role"),
                },
                "robot": {
                    "telemetry_fresh": fresh,
                    "at_pose": at_pose,
                    "command_channel_ready": link_ready,
                },
                "busy": busy,
                "active_run": active,
                "last_result": planner.database.setting("last_physical_result"),
                "motion_speeds": planner.database.setting("motion_speeds"),
                "destination_mode": destination.get("mode"),
                "can_capture": bool(enabled and not busy and at_pose == "inspect_a"),
                "can_propose_motion": bool(enabled and link_ready and not busy),
            }
        if not enabled:
            result["hint"] = (
                "The assistant is not enabled for this token. Ask the user to switch it on "
                "in the Robot Planner window (assistant chip in the header) while holding control."
            )
        return plain(result)

    def list_parts(self, principal, include_drafts=True):
        planner = self.planner
        with planner.lock:
            objects = planner.database.profiles("objects")
            models = planner.database.setting("ai_part_models", {}) or {}
        return plain({
            "parts": [
                {
                    "object_id": obj["id"],
                    "name": obj["name"],
                    "status": obj.get("status"),
                    "revision": obj.get("revision"),
                    "dimensions_mm": obj.get("dimensions_mm"),
                    "tolerances_mm": obj.get("tolerances_mm"),
                    "confidence_min": obj.get("confidence_min"),
                    "sample_count": len(obj.get("samples") or []),
                    "method": "ai_vision" if models.get(obj["id"]) else "classic",
                }
                for obj in objects
                if include_drafts or obj.get("status") == "verified"
            ]
        })

    def get_run(self, principal, job_id=None):
        planner = self.planner
        with planner.lock:
            if job_id:
                row = planner.db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            else:
                row = planner.db.execute(
                    "SELECT * FROM jobs ORDER BY created DESC LIMIT 1"
                ).fetchone()
            if not row:
                raise Rejected("RUN_NOT_FOUND", 404)
            snapshot = json.loads(row["snapshot"])
            result = planner.database.setting("last_physical_result") or {}
            active = planner.active if planner.active and planner.active.get("id") == row["id"] else None
        authorization = snapshot.get("authorization") or {}
        return plain({
            "job_id": row["id"],
            "state": row["state"],
            "reason": row["reason"],
            "created": datetime.fromtimestamp(row["created"], timezone.utc).isoformat(),
            "mode": snapshot.get("mode"),
            "object_name": (snapshot.get("object") or {}).get("name"),
            "count": snapshot.get("count"),
            "authorization": {
                "kind": authorization.get("kind"),
                "actor": authorization.get("actor"),
                "proposal_id": authorization.get("proposal_id"),
            },
            "running": active is not None,
            "phase": active.get("phase") if active else None,
            "result": result if result.get("job_id") == row["id"] else None,
        })

    def get_events(self, principal, types=None, limit=30):
        planner = self.planner
        limit = max(1, min(100, int(limit)))
        with planner.lock:
            if types:
                marks = ",".join("?" for _ in types)
                rows = planner.db.execute(
                    f"SELECT * FROM events WHERE type IN ({marks}) ORDER BY sequence DESC LIMIT ?",
                    (*types, limit),
                ).fetchall()
            else:
                marks = ",".join("?" for _ in NOISY_EVENTS)
                rows = planner.db.execute(
                    f"SELECT * FROM events WHERE type NOT IN ({marks}) ORDER BY sequence DESC LIMIT ?",
                    (*NOISY_EVENTS, limit),
                ).fetchall()
        events = []
        for row in rows:
            payload = row["payload"]
            if len(payload) > EVENT_PAYLOAD_LIMIT:
                payload_value = {"truncated": payload[:EVENT_PAYLOAD_LIMIT]}
            else:
                try:
                    payload_value = json.loads(payload)
                except ValueError:
                    payload_value = {"text": payload}
            events.append({
                "sequence": row["sequence"],
                "time": datetime.fromtimestamp(row["timestamp_ns"] / 1e9, timezone.utc).isoformat(),
                "type": row["type"],
                "actor": row["actor"],
                "payload": payload_value,
            })
        return plain({"events": events})

    # Looking ---------------------------------------------------------------

    def capture_scene(self, principal):
        result = self._command(principal, "assistant.scene.capture")
        labels = {}
        for candidate in result["candidates"]:
            dims = candidate.get("dimensions_mm") or []
            if len(dims) == 3:
                labels[candidate["candidate_id"]] = (
                    f"{max(dims[:2]):.0f}x{min(dims[:2]):.0f} h{dims[2]:.0f}"
                )
        image_id, image = self._overlay(
            result["asset_id"],
            result["candidates"],
            region=result.get("detection_region"),
            labels=labels,
        )
        return self._with_image(result, image_id, image)

    def identify_parts(self, principal, asset_id, object_ids=None):
        params = {"asset_id": asset_id}
        if object_ids:
            params["object_ids"] = object_ids
        result = self._command(principal, "assistant.parts.identify", params)
        labels = {}
        for entry in result["candidates"]:
            best = entry.get("best")
            if best:
                score = best.get("score")
                labels[entry["candidate_id"]] = (
                    f"{best['object_name']} {score:.2f}" if isinstance(score, (int, float))
                    else best["object_name"]
                )
            elif entry.get("clipped"):
                labels[entry["candidate_id"]] = "clipped"
            else:
                labels[entry["candidate_id"]] = "?"
        image_id, image = self._overlay(asset_id, result["candidates"], labels=labels)
        return self._with_image(result, image_id, image)

    def preview_pick(self, principal, object_id):
        with self.planner.lock:
            cell = self.planner._assistant_cell()
        preview = self._command(
            principal,
            "tasks.physical.one.preview",
            {"object_id": object_id, "cell_profile_id": cell["id"]},
        )
        x, y, width, height = preview["bbox_px"]
        score = preview.get("match_score")
        image_id, image = self._overlay(
            preview["asset_id"],
            [{"candidate_id": preview["candidate_id"], "bbox_px": preview["bbox_px"]}],
            labels={
                preview["candidate_id"]: (
                    f"{preview['object_name']} {score:.2f}" if isinstance(score, (int, float))
                    else preview["object_name"]
                )
            },
            pick_px=(x + width / 2.0, y + height / 2.0),
        )
        if image_id:
            self._preview_images = {preview["id"]: image_id}
        result = {
            key: preview.get(key)
            for key in ("object_name", "object_id", "candidate_id", "position_base_m",
                        "match_score", "confidence", "method", "candidate_count", "light_check")
        }
        result.update(
            preview_id=preview["id"],
            asset_id=preview["asset_id"],
            valid_for_s=PREVIEW_MAX_AGE_S,
            next="Call request_motion with kind pick_one and this preview_id.",
        )
        return self._with_image(plain(result), image_id, image)

    # Teaching --------------------------------------------------------------

    def create_part_draft(self, principal, name, samples, dimensions_mm=None, tolerances_mm=None):
        params = {"name": name, "samples": samples}
        if dimensions_mm is not None:
            params["dimensions_mm"] = dimensions_mm
        if tolerances_mm is not None:
            params["tolerances_mm"] = tolerances_mm
        return self._command(principal, "assistant.part.draft", params)

    def add_part_sample(self, principal, object_id, asset_id, candidate_id):
        return self._command(
            principal,
            "assistant.part.draft",
            {"object_id": object_id, "samples": [{"asset_id": asset_id, "candidate_id": candidate_id}]},
        )

    def measure_part_limits(self, principal, object_id, labels):
        planner = self.planner
        with planner.lock:
            try:
                obj = planner.database.profile("objects", object_id)
            except ValueError as error:
                raise Rejected("PROFILE_NOT_FOUND", 404) from error
            cell = planner._assistant_cell()
        grouped = {}
        for item in labels:
            grouped.setdefault(item["asset_id"], {})[item["candidate_id"]] = item["label"]
        result = self._command(
            principal,
            "objects.measure_limits",
            {
                "object_id": obj["id"],
                "revision": obj["revision"],
                "cell_profile_id": cell["id"],
                "asset_ids": list(grouped),
                "labels": grouped,
            },
        )
        return plain(result)

    # Proposals -------------------------------------------------------------

    def request_motion(self, principal, kind, pose=None, preview_id=None, object_id=None, count=None):
        image_id = None
        if kind == "move_to_pose":
            if pose is None:
                raise Rejected("PROPOSAL_PARAMS_INVALID", 422)
            params = {"pose": pose}
        elif kind == "pick_one":
            if preview_id is None:
                raise Rejected("PHYSICAL_PREVIEW_REQUIRED", 409)
            params = {"preview_id": preview_id}
            image_id = self._preview_images.get(preview_id)
        elif kind == "move_all":
            if object_id is None:
                raise Rejected("PROPOSAL_PARAMS_INVALID", 422)
            params = {"object_id": object_id, "count": count if count is not None else "all"}
        else:
            raise Rejected("PROPOSAL_KIND_INVALID", 422)
        proposal = self._command(
            principal,
            "assistant.proposal.create",
            {"kind": kind, "params": params, "image_asset_id": image_id},
        )["proposal"]
        return plain({
            "proposal": proposal,
            "next": "Ask the user to approve this in the Robot Planner window, then call wait_for_decision.",
        })

    def request_part_verification(self, principal, object_id, asset_id, candidate_id):
        planner = self.planner
        with planner.lock:
            cell = planner._assistant_cell()
            candidate, _ = planner._assistant_candidate(asset_id, candidate_id, cell)
        image_id, _ = self._overlay(
            asset_id,
            [candidate],
            labels={candidate_id: "test"},
        )
        proposal = self._command(
            principal,
            "assistant.proposal.create",
            {
                "kind": "verify_part",
                "params": {"object_id": object_id, "asset_id": asset_id, "candidate_id": candidate_id},
                "image_asset_id": image_id,
            },
        )["proposal"]
        return plain({
            "proposal": proposal,
            "next": "Ask a technician to approve this in the Robot Planner window, then call wait_for_decision.",
        })

    def wait_for_decision(self, principal, proposal_id, timeout_s=30):
        proposal = self.planner.proposals.wait(proposal_id, timeout_s)
        result = {"proposal": proposal}
        if proposal["status"] in ("pending", "deciding"):
            result["next"] = "Still waiting for the person; call wait_for_decision again."
        elif proposal["status"] == "approved" and (proposal.get("result") or {}).get("job_id"):
            result["next"] = "The run has started; call get_run with the job_id until it has ended."
        return plain(result)

    def cancel_proposal(self, principal, proposal_id):
        return self._command(principal, "assistant.proposal.cancel", {"proposal_id": proposal_id})

    def stop_run(self, principal):
        return self._command(principal, "tasks.stop")

    def pause_run(self, principal):
        return self._command(principal, "tasks.pause")
