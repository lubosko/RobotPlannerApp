"""The planner's side of the MCP assistant (plan approved 2026-10-30).

A language-model client acts through a personal token of a user.  It may look
at the cell, recognise or teach a part and *propose*; a person approves every
motion and every newly taught part in the Robot Planner window.  The rules:

* The assistant acts only while the person who holds control has bound one of
  their own tokens to that control (``assistant.enable``).  When control ends,
  the binding ends with it.
* A token may use only the actions in ``ASSISTANT_ACTIONS`` and never sends the
  operator's confirmations itself.
* A proposal is approved only from a person's own session that holds control,
  with the four operator confirmations for a motion, and only while nothing it
  depends on has changed (its fingerprint is computed again at approval).

The class is a mixin of ``core.Planner``; it uses the planner's lock, database
and existing paths for motion, capture and recognition.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time

from .assistant import KINDS, MOTION_KINDS, ProposalError, ProposalStore
from .physical import PhysicalRunError

# What a token may do.  Everything else, including control, the approval of a
# proposal and every direct motion, is refused before it reaches the planner.
ASSISTANT_ACTIONS = frozenset({
    "assistant.scene.capture",
    "assistant.parts.identify",
    "assistant.part.draft",
    "assistant.proposal.create",
    "assistant.proposal.cancel",
    "tasks.physical.one.preview",
    "objects.measure_limits",
    "tasks.stop",
    "tasks.pause",
})
# Requests a token must never carry: they are the person's confirmations.
HUMAN_ONLY_KEYS = ("operator_confirmation", "confirmed")
ASSISTANT_POSES = ("inspect_a", "safe_home")
PREVIEW_MAX_AGE_NS = 300_000_000_000
# The crop a sample gets around a candidate box, as the live comparison crops
# a candidate (physical._classify_candidates: 10 % of the larger side).
SAMPLE_MARGIN = 0.1
SAMPLE_LIMIT = 12


def _rejected(code, status=409):
    from .core import Rejected

    return Rejected(code, status)


def plain(value):
    """A JSON-safe copy: numpy scalars unwrapped, no NaN or infinity."""

    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return plain(item())
        except (TypeError, ValueError):
            return None
    try:
        return plain(float(value))
    except (TypeError, ValueError):
        return str(value)


class PlannerAssistantMixin:
    def _init_assistant(self):
        self.proposals = ProposalStore()

    # Binding to the person who holds control ------------------------------

    def _assistant_binding(self):
        lease = self.lease
        if not lease or lease["expires"] <= time.monotonic():
            return None
        return lease.get("assistant")

    def _assistant_owns(self, user):
        binding = self._assistant_binding()
        return bool(binding and binding["token_id"] == user.get("token_id"))

    def _assistant_guard(self, user, action, params):
        """Refuse what a token may not do, with an audit record."""

        if not user.get("via_assistant"):
            return
        code = None
        if action not in ASSISTANT_ACTIONS:
            code = "ASSISTANT_ACTION_NOT_ALLOWED"
        elif isinstance(params, dict) and any(key in params for key in HUMAN_ONLY_KEYS):
            code = "HUMAN_APPROVAL_REQUIRED"
        if code is None:
            return
        with self.db:
            self.database.event(
                "AssistantActionRefused",
                {"action": action, "code": code, "token_id": user.get("token_id")},
                user.get("actor") or user["username"],
            )
        raise _rejected(code, 403)

    def _assistant_state(self, user=None, client=None):
        binding = self._assistant_binding()
        public = None
        if binding:
            public = {
                "token_id": binding["token_id"],
                "token_name": binding["token_name"],
                "username": binding["username"],
                "bound_by_me": bool(
                    user and not user.get("via_assistant") and self.owns(user, client)
                ),
            }
        return {"binding": public, "proposals": self.proposals.recent()}

    def _assistant_command(self, user, client, action, p):
        if action == "assistant.enable":
            return self._assistant_enable(user, p)
        if action == "assistant.disable":
            return self._assistant_disable(user)
        if action == "assistant.proposal.decide":
            return self._assistant_decide(user, p)
        if action == "assistant.proposal.create":
            return self._assistant_propose(user, p)
        if action == "assistant.proposal.cancel":
            proposal = self._proposal_call(
                self.proposals.cancel, p.get("proposal_id"), user.get("token_id")
            )
            self._bump(
                "AssistantProposalCancelled",
                {"proposal_id": proposal["id"], "kind": proposal["kind"]},
                user.get("actor") or user["username"],
            )
            return {"proposal": proposal}
        if action == "assistant.scene.capture":
            return self._assistant_capture(user)
        if action == "assistant.parts.identify":
            return self._assistant_identify(user, p)
        if action == "assistant.part.draft":
            return self._assistant_part_draft(user, p)
        raise _rejected("UNKNOWN_ACTION", 422)

    def _assistant_enable(self, user, p):
        if user.get("via_assistant"):
            raise _rejected("ASSISTANT_ACTION_NOT_ALLOWED", 403)
        try:
            token = self.database.token(user["id"], p.get("token_id"))
        except ValueError as error:
            raise _rejected("TOKEN_NOT_FOUND", 404) from error
        if token["revoked"]:
            raise _rejected("TOKEN_REVOKED", 409)
        previous = self.lease.get("assistant")
        if previous and previous["token_id"] != token["id"]:
            self._assistant_cancel_pending(previous["token_id"])
        self.lease["assistant"] = {
            "token_id": token["id"],
            "token_name": token["name"],
            "user_id": user["id"],
            "username": user["username"],
        }
        self._bump(
            "AssistantEnabled",
            {"token_id": token["id"], "token_name": token["name"]},
            user["username"],
        )
        return {"binding": self._assistant_state(user)["binding"]}

    def _assistant_disable(self, user):
        binding = self.lease.pop("assistant", None) if self.lease else None
        if binding:
            self._assistant_cancel_pending(binding["token_id"])
            self._bump(
                "AssistantDisabled",
                {"token_id": binding["token_id"], "token_name": binding["token_name"]},
                user["username"],
            )
        return {}

    def _assistant_cancel_pending(self, token_id):
        for proposal in self.proposals.pending():
            if proposal["proposed_by"].get("token_id") == token_id:
                try:
                    self.proposals.cancel(proposal["id"], token_id)
                except ProposalError:
                    pass

    @staticmethod
    def _proposal_call(method, *args):
        try:
            return method(*args)
        except ProposalError as error:
            raise _rejected(error.code, getattr(error, "status", 409)) from error

    def _assistant_expire(self):
        """Called by the watchdog with the lock held and a transaction open."""

        for proposal in self.proposals.expire_due():
            self._bump(
                "AssistantProposalExpired",
                {"proposal_id": proposal["id"], "kind": proposal["kind"]},
            )
        # A proposal belongs to the control session that allowed it.  When
        # that binding ends (control expired, taken over or released), its
        # proposals are withdrawn instead of waiting in front of the next
        # person, who could not approve them anyway (seen 2026-10-30).
        binding = self._assistant_binding()
        for proposal in self.proposals.pending():
            token_id = proposal["proposed_by"].get("token_id")
            if binding and binding["token_id"] == token_id:
                continue
            try:
                self.proposals.cancel(proposal["id"], token_id)
            except ProposalError:
                continue
            self._bump(
                "AssistantProposalCancelled",
                {"proposal_id": proposal["id"], "kind": proposal["kind"], "reason": "BINDING_ENDED"},
            )

    # The cell, the scene and its candidates --------------------------------

    def _assistant_cell(self):
        station = self.workstation()
        cell_id = station.get("cell_profile_id")
        if not cell_id:
            cells = [
                cell for cell in self.database.profiles("cells")
                if cell.get("status") == "verified"
            ]
            if len(cells) != 1:
                raise _rejected("ASSISTANT_CELL_AMBIGUOUS", 409)
            cell_id = cells[0]["id"]
        try:
            cell = self.database.profile("cells", cell_id)
        except ValueError as error:
            raise _rejected("PROFILE_NOT_FOUND", 404) from error
        if cell.get("status") != "verified":
            raise _rejected("PROFILE_NOT_VERIFIED", 409)
        return cell

    def _assistant_require_inspect_pose(self, cell):
        """The same conditions the part preview checks before it looks."""

        station = self.workstation()
        if station.get("adapter") != "estun_socket":
            raise _rejected("ESTUN_WORKSTATION_REQUIRED", 422)
        telemetry = self.controller_joint_state or {}
        received_ns = telemetry.get("received_time_ns")
        if type(received_ns) is not int or time.time_ns() - received_ns > 3_000_000_000:
            raise _rejected("CONTROLLER_TELEMETRY_REQUIRED", 409)
        actual = telemetry.get("positions") or []
        target = cell["inspect_a"]["joint_positions"]
        if len(actual) != len(target) or any(
            abs(a - b) > math.radians(1) for a, b in zip(actual, target)
        ):
            raise _rejected("INSPECT_A_POSE_REQUIRED", 409)

    def _assistant_asset(self, asset_id):
        bundle = self.asset_path(asset_id).with_suffix(".rgbd")
        report_path = bundle / "report.json"
        if not bundle.is_dir() or not report_path.is_file():
            raise _rejected("DEPTH_NOT_AVAILABLE", 404)
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise _rejected("DEPTH_NOT_AVAILABLE", 404) from error
        return {"asset_id": asset_id, "bundle": bundle, "capture": report}

    def _assistant_candidate(self, asset_id, candidate_id, cell):
        """Find one candidate again; detection of a stored capture is deterministic."""

        asset = self._assistant_asset(asset_id)
        detection = self._detect_physical(asset, cell["inspect_a"])
        for candidate in detection.get("candidates") or []:
            if candidate.get("candidate_id") == candidate_id:
                return candidate, asset
        raise _rejected("CANDIDATE_NOT_FOUND", 404)

    @staticmethod
    def _candidate_roi(candidate, asset):
        color = (asset.get("capture") or {}).get("color") or {}
        width, height = int(color.get("width") or 0), int(color.get("height") or 0)
        if width <= 0 or height <= 0:
            raise _rejected("DEPTH_NOT_AVAILABLE", 404)
        x, y, w, h = candidate["bbox_px"]
        margin = max(2, round(SAMPLE_MARGIN * max(w, h)))
        left, top = max(0, x - margin), max(0, y - margin)
        right, bottom = min(width, x + w + margin), min(height, y + h + margin)
        return [
            round(left / width, 6),
            round(top / height, 6),
            round((right - left) / width, 6),
            round((bottom - top) / height, 6),
        ]

    def _assistant_capture(self, user):
        self._idle()
        cell = self._assistant_cell()
        self._assistant_require_inspect_pose(cell)
        asset = self._capture_physical("assistant_inspect_a")
        try:
            detection = self._detect_physical(asset, cell["inspect_a"])
            error = None
        except Exception as failure:  # a refusal with a code; the model is told
            code = getattr(failure, "code", None)
            if code is None:
                raise
            detection, error = {"candidates": []}, code
        result = plain({
            "asset_id": asset["asset_id"],
            "cell_profile_id": cell["id"],
            "cell_profile_revision": cell["revision"],
            "detection_region": cell["inspect_a"].get("detection_region"),
            "light_check": asset.get("light_check"),
            "error": error,
            "uncertain": bool(detection.get("uncertain")),
            "empty_confirmed": bool(detection.get("empty_confirmed")),
            "candidates": [
                {
                    "candidate_id": candidate.get("candidate_id"),
                    "bbox_px": candidate.get("bbox_px"),
                    "clipped": bool(candidate.get("clipped")),
                    "dimensions_mm": [
                        round(1000.0 * float(value), 1)
                        for value in candidate.get("dimensions_m") or []
                    ],
                    "footprint_diameter_mm": round(
                        1000.0 * float(candidate.get("footprint_diameter_m") or 0.0), 1
                    ),
                    "position_base_m": candidate.get("position_base_m"),
                    "confidence": candidate.get("confidence"),
                }
                for candidate in detection.get("candidates") or []
            ],
        })
        self.database.event(
            "AssistantSceneCaptured",
            {
                "asset_id": result["asset_id"],
                "candidate_count": len(result["candidates"]),
                "error": error,
            },
            user.get("actor") or user["username"],
        )
        return result

    def _assistant_identify(self, user, p):
        cell = self._assistant_cell()
        asset = self._assistant_asset(p.get("asset_id"))
        detection = self._detect_physical(asset, cell["inspect_a"])
        candidates = detection.get("candidates") or []
        object_ids = p.get("object_ids")
        if object_ids:
            if not isinstance(object_ids, list) or len(object_ids) > 20:
                raise _rejected("INVALID_REQUEST", 422)
            objects = []
            for object_id in object_ids:
                try:
                    objects.append(self.database.profile("objects", object_id))
                except ValueError as error:
                    raise _rejected("PROFILE_NOT_FOUND", 404) from error
        else:
            objects = [
                obj for obj in self.database.profiles("objects")
                if obj.get("status") == "verified"
            ]
        per_candidate = {
            candidate["candidate_id"]: {
                "candidate_id": candidate["candidate_id"],
                "bbox_px": candidate.get("bbox_px"),
                "clipped": bool(candidate.get("clipped")),
                "best": None,
                "results": [],
            }
            for candidate in candidates
        }
        errors = []
        for obj in objects:
            try:
                classification = self._classify_for_part(cell, "part")(asset, candidates, obj)
            except (PhysicalRunError, ValueError, KeyError, TypeError) as error:
                errors.append({"object_id": obj["id"], "object_name": obj["name"],
                               "error": getattr(error, "code", "CLASSIFICATION_FAILED")})
                continue
            except Exception as error:
                code = getattr(error, "code", None)
                if code is None:
                    raise
                errors.append({"object_id": obj["id"], "object_name": obj["name"], "error": code})
                continue
            matched = {
                match["candidate_id"]: match.get("match_score")
                for match in classification.get("matches") or []
            }
            records = {
                record.get("candidate_id"): record
                for record in classification.get("candidates") or []
                if isinstance(record, dict)
            }
            for candidate_id, entry in per_candidate.items():
                record = records.get(candidate_id) or {}
                result = {
                    "object_id": obj["id"],
                    "object_name": obj["name"],
                    "status": obj.get("status"),
                    "method": classification.get("method", "classic"),
                    "match": candidate_id in matched,
                    "score": matched.get(candidate_id, record.get("score")),
                    "verdict": "match" if candidate_id in matched else record.get("verdict"),
                    "size_ok": record.get("size_ok"),
                    "height_ok": record.get("height_ok"),
                    "dimensions_mm": record.get("dimensions_mm"),
                }
                entry["results"].append(result)
                if result["match"] and (
                    entry["best"] is None or (result["score"] or 0) > (entry["best"]["score"] or 0)
                ):
                    entry["best"] = {
                        "object_id": obj["id"],
                        "object_name": obj["name"],
                        "score": result["score"],
                    }
        result = plain({
            "asset_id": asset["asset_id"],
            "parts_checked": [
                {"object_id": obj["id"], "object_name": obj["name"], "status": obj.get("status")}
                for obj in objects
            ],
            "candidates": list(per_candidate.values()),
            "errors": errors,
        })
        self.database.event(
            "AssistantPartsIdentified",
            {
                "asset_id": asset["asset_id"],
                "candidates": [
                    {"candidate_id": entry["candidate_id"], "best": entry["best"]}
                    for entry in result["candidates"]
                ],
                "errors": errors,
            },
            user.get("actor") or user["username"],
        )
        return result

    # Teaching a new part ---------------------------------------------------

    def _assistant_part_draft(self, user, p):
        """Create or extend a draft part profile from detected candidates.

        A token may never touch a verified profile: a new revision would make
        the part a draft again and stop every run that uses it.
        """

        if user.get("role") != "technician":
            raise _rejected("TECHNICIAN_REQUIRED", 403)
        cell = self._assistant_cell()
        existing = None
        if p.get("object_id"):
            try:
                existing = self.database.profile("objects", p["object_id"])
            except ValueError as error:
                raise _rejected("PROFILE_NOT_FOUND", 404) from error
            if existing.get("status") == "verified":
                raise _rejected("PART_ALREADY_VERIFIED", 409)
        requested = p.get("samples")
        if not isinstance(requested, list) or not 1 <= len(requested) <= SAMPLE_LIMIT:
            raise _rejected("SAMPLES_REQUIRED", 422)
        samples = list(existing["samples"]) if existing else []
        measured = []
        for item in requested:
            if not isinstance(item, dict):
                raise _rejected("SAMPLES_REQUIRED", 422)
            candidate, asset = self._assistant_candidate(
                item.get("asset_id"), item.get("candidate_id"), cell
            )
            if candidate.get("clipped"):
                raise _rejected("CANDIDATE_CLIPPED", 409)
            if any(sample["asset_id"] == asset["asset_id"] for sample in samples):
                raise _rejected("SAMPLE_ALREADY_USED", 409)
            samples.append({
                "asset_id": asset["asset_id"],
                "roi": self._candidate_roi(candidate, asset),
                "source": "camera",
                "captured_time_ns": time.time_ns(),
            })
            measured.append(candidate)
        if len(samples) > SAMPLE_LIMIT:
            raise _rejected("SAMPLES_LIMIT", 422)
        dimensions = p.get("dimensions_mm")
        if dimensions is None:
            if existing:
                dimensions = existing["dimensions_mm"]
            else:
                sides = [sorted(c["dimensions_m"][:2], reverse=True) for c in measured]
                dimensions = [
                    round(1000.0 * statistics.median(side[0] for side in sides), 1),
                    round(1000.0 * statistics.median(side[1] for side in sides), 1),
                    round(1000.0 * statistics.median(c["dimensions_m"][2] for c in measured), 1),
                ]
        tolerances = p.get("tolerances_mm") or (
            existing["tolerances_mm"] if existing else [3.0, 3.0, 3.0]
        )
        name = existing["name"] if existing else str(p.get("name") or "").strip()
        payload = {
            "kind": "objects",
            "name": name,
            "dimensions_mm": dimensions,
            "tolerances_mm": tolerances,
            "samples": samples,
            "orientations": (existing or {}).get("orientations", "flat"),
            "confidence_min": (existing or {}).get("confidence_min", 0.7),
        }
        if existing:
            payload.update(id=existing["id"], base_revision=existing["revision"])
        profile = self._save_profile(payload)
        self.database.event(
            "AssistantPartDraftSaved",
            {
                "object_id": profile["id"],
                "revision": profile["revision"],
                "sample_asset_ids": [sample["asset_id"] for sample in profile["samples"]],
            },
            user.get("actor") or user["username"],
        )
        return {
            "profile": {
                key: profile[key]
                for key in ("id", "name", "revision", "status", "dimensions_mm",
                            "tolerances_mm", "confidence_min")
            },
            "sample_asset_ids": [sample["asset_id"] for sample in profile["samples"]],
        }

    # Proposals -------------------------------------------------------------

    def _proposal_context(self, kind, params):
        """Validate a proposal now; return its normalized parameters, summary and fingerprint.

        It runs at creation and again at approval: anything the approval would
        rely on that has changed in between gives another fingerprint.
        """

        if not isinstance(params, dict):
            raise _rejected("PROPOSAL_PARAMS_INVALID", 422)
        station = self.workstation()
        state = {"workstation": [station["id"], station["revision"]]}
        speeds = self.database.setting("motion_speeds")
        if kind == "move_to_pose":
            pose = params.get("pose")
            if pose not in ASSISTANT_POSES:
                raise _rejected("PROPOSAL_PARAMS_INVALID", 422)
            if not self._commissioning_skill_authorized(pose, {}):
                raise _rejected("ESTUN_TAUGHT_POSE_UNAVAILABLE", 409)
            normalized = {"pose": pose}
            summary = {"pose": pose}
        elif kind == "pick_one":
            preview = self.database.setting("last_physical_preview") or {}
            if not params.get("preview_id") or preview.get("id") != params.get("preview_id"):
                raise _rejected("PHYSICAL_PREVIEW_STALE", 409)
            if time.time_ns() - preview.get("created_ns", 0) > PREVIEW_MAX_AGE_NS:
                raise _rejected("PHYSICAL_PREVIEW_STALE", 409)
            obj = self.database.profile("objects", preview["object_id"])
            if obj["revision"] != preview["object_revision"] or obj.get("status") != "verified":
                raise _rejected("OBJECT_PROFILE_CHANGED", 409)
            drop_points = self._drop_points_for_run() or []
            normalized = {
                "preview_id": preview["id"],
                "object_id": obj["id"],
                "cell_profile_id": preview["cell_profile_id"],
            }
            summary = {
                "object_name": obj["name"],
                "object_id": obj["id"],
                "candidate_id": preview.get("candidate_id"),
                "position_base_m": preview.get("position_base_m"),
                "match_score": preview.get("match_score"),
                "method": preview.get("method"),
                "speeds": speeds,
                "drop_point": drop_points[0] if drop_points else None,
            }
            state.update(
                preview=preview["id"],
                object=[obj["id"], obj["revision"]],
                cell=[preview["cell_profile_id"], preview["cell_profile_revision"]],
            )
        elif kind == "move_all":
            try:
                obj = self.database.profile("objects", params.get("object_id"))
            except ValueError as error:
                raise _rejected("PROFILE_NOT_FOUND", 404) from error
            if obj.get("status") != "verified":
                raise _rejected("PROFILE_NOT_VERIFIED", 409)
            count = params.get("count", "all")
            if count != "all" and (type(count) is not int or not 1 <= count <= 1000):
                raise _rejected("INVALID_COUNT", 422)
            cell = self._assistant_cell()
            normalized = {"object_id": obj["id"], "cell_profile_id": cell["id"], "count": count}
            summary = {
                "object_name": obj["name"],
                "object_id": obj["id"],
                "count": count,
                "speeds": speeds,
                "drop_mode": (self.database.setting("destination_points") or {}).get("mode"),
            }
            state.update(object=[obj["id"], obj["revision"]], cell=[cell["id"], cell["revision"]])
        elif kind == "verify_part":
            try:
                obj = self.database.profile("objects", params.get("object_id"))
            except ValueError as error:
                raise _rejected("PROFILE_NOT_FOUND", 404) from error
            if obj.get("status") == "verified":
                raise _rejected("PART_ALREADY_VERIFIED", 409)
            cell = self._assistant_cell()
            candidate, asset = self._assistant_candidate(
                params.get("asset_id"), params.get("candidate_id"), cell
            )
            if any(sample["asset_id"] == asset["asset_id"] for sample in obj["samples"]):
                raise _rejected("NEW_TEST_SAMPLE_REQUIRED", 422)
            roi = self._candidate_roi(candidate, asset)
            normalized = {
                "object_id": obj["id"],
                "revision": obj["revision"],
                "asset_id": asset["asset_id"],
                "candidate_id": candidate["candidate_id"],
                "roi": roi,
            }
            summary = {
                "object_name": obj["name"],
                "object_id": obj["id"],
                "revision": obj["revision"],
                "dimensions_mm": obj["dimensions_mm"],
                "tolerances_mm": obj["tolerances_mm"],
                "sample_asset_ids": [sample["asset_id"] for sample in obj["samples"]],
                "test_asset_id": asset["asset_id"],
            }
            state.update(object=[obj["id"], obj["revision"]], roi=roi)
        else:
            raise _rejected("PROPOSAL_KIND_INVALID", 422)
        fingerprint = hashlib.sha256(
            json.dumps([kind, normalized, state], sort_keys=True, default=str).encode()
        ).hexdigest()
        return normalized, plain(summary), fingerprint

    def _assistant_propose(self, user, p):
        kind = p.get("kind")
        if kind not in KINDS:
            raise _rejected("PROPOSAL_KIND_INVALID", 422)
        if kind == "verify_part" and user.get("role") != "technician":
            raise _rejected("TECHNICIAN_REQUIRED", 403)
        if kind in ("pick_one", "move_all") and not self._link_ready_for_operator_run():
            raise _rejected("ESTUN_COMMAND_CHANNEL_UNAVAILABLE", 409)
        params, summary, fingerprint = self._proposal_context(kind, p.get("params") or {})
        image = p.get("image_asset_id")
        if image is not None:
            self.asset_path(image)
        proposal = self._proposal_call(
            self.proposals.create,
            kind,
            params,
            fingerprint,
            {
                "user_id": user["id"],
                "username": user["username"],
                "token_id": user.get("token_id"),
                "token_name": user.get("token_name"),
            },
            summary,
            image,
        )
        self._bump(
            "AssistantProposalCreated",
            {
                "proposal_id": proposal["id"],
                "kind": kind,
                "params": params,
                "summary": summary,
                "token_id": user.get("token_id"),
            },
            user.get("actor") or user["username"],
        )
        return {"proposal": proposal}

    def _assistant_decide(self, user, p):
        if user.get("via_assistant"):
            raise _rejected("ASSISTANT_ACTION_NOT_ALLOWED", 403)
        decision = p.get("decision")
        if decision not in ("approve", "reject"):
            raise _rejected("PROPOSAL_DECISION_INVALID", 422)
        proposal = self._proposal_call(self.proposals.get, p.get("proposal_id"))
        proposal_id, kind = proposal["id"], proposal["kind"]
        decided_by = {"user_id": user["id"], "username": user["username"]}
        record = {
            "proposal_id": proposal_id,
            "kind": kind,
            "params": proposal["params"],
            "proposed_by": proposal["proposed_by"],
        }
        if decision == "reject":
            proposal = self._proposal_call(self.proposals.reject, proposal_id, decided_by)
            self._bump("AssistantProposalDecided", {**record, "status": "rejected"}, user["username"])
            return {"proposal": proposal}
        binding = self._assistant_binding()
        if not binding or binding["token_id"] != proposal["proposed_by"].get("token_id"):
            raise _rejected("ASSISTANT_NOT_ENABLED", 409)
        confirmation = p.get("operator_confirmation")
        if kind in MOTION_KINDS and (
            not isinstance(confirmation, dict)
            or any(confirmation.get(key) is not True for key in self.OPERATOR_CONFIRMATIONS)
        ):
            raise _rejected("OPERATOR_CONFIRMATION_REQUIRED", 422)
        if kind == "verify_part" and user.get("role") != "technician":
            raise _rejected("TECHNICIAN_REQUIRED", 403)
        try:
            params, _, fingerprint = self._proposal_context(kind, proposal["params"])
        except Exception as error:
            # What the proposal relied on is gone (an older preview, a changed
            # profile): it can no longer be approved as it was asked.
            if getattr(error, "code", None) is None:
                raise
            try:
                self.proposals.claim(proposal_id, None)
            except ProposalError:
                pass
            self.database.event(
                "AssistantProposalDecided",
                {**record, "status": "stale", "error": error.code},
                user["username"],
            )
            self.db.commit()
            raise
        self._proposal_call(self.proposals.claim, proposal_id, fingerprint)
        actor = user["username"]
        status, result = "approved", None
        try:
            if kind == "move_to_pose":
                self._idle()
                outcome = self._test_commissioning_skill(
                    {"skill": params["pose"], "params": {}, "confirmed": True, "timeout_s": 120},
                    actor,
                )
                result = {"skill": params["pose"], "state": outcome.get("state")}
            elif kind in ("pick_one", "move_all"):
                self._idle()
                run = {
                    "object_id": params["object_id"],
                    "cell_profile_id": params["cell_profile_id"],
                    "count": 1 if kind == "pick_one" else params["count"],
                    "operator_confirmation": {key: True for key in self.OPERATOR_CONFIRMATIONS},
                    "approved_proposal_id": proposal_id,
                }
                if kind == "pick_one":
                    run["preview_id"] = params["preview_id"]
                outcome = self._start_physical_job(run, actor)
                result = {"job_id": outcome["job_id"]}
            else:
                outcome = self._test_profile({
                    "kind": "objects",
                    "id": params["object_id"],
                    "revision": params["revision"],
                    "asset_id": params["asset_id"],
                    "roi": params["roi"],
                })
                if outcome.get("passed"):
                    result = {
                        "revision": outcome["profile"]["revision"],
                        "score": outcome.get("score"),
                    }
                else:
                    status = "failed"
                    result = {"error": "PART_VERIFICATION_SCORE_LOW", "score": outcome.get("score")}
        except Exception as error:
            code = getattr(error, "code", None)
            if code is None:
                code = "INVALID_REQUEST" if isinstance(error, (ValueError, KeyError, TypeError)) else None
            if code is None:
                raise
            self.proposals.finish(proposal_id, "failed", decided_by, {"error": code})
            # The command's transaction is rolled back by the refusal; the
            # decision must stay in the audit, so it is committed first.
            self.database.event(
                "AssistantProposalDecided",
                {**record, "status": "failed", "error": code},
                actor,
            )
            self.db.commit()
            raise
        proposal = self.proposals.finish(proposal_id, status, decided_by, plain(result))
        self._bump("AssistantProposalDecided", {**record, "status": status, "result": plain(result)}, actor)
        return {"proposal": proposal}
