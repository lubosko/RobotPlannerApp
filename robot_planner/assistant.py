"""Thread-safe, in-memory proposals awaiting human decisions."""

from copy import deepcopy
import threading
import time
from uuid import uuid4


KINDS = ("move_to_pose", "pick_one", "move_all", "verify_part")
MOTION_KINDS = ("move_to_pose", "pick_one", "move_all")
TTL_S = {"move_to_pose": 120, "pick_one": 120, "move_all": 120, "verify_part": 900}
WAIT_LIMIT_S = 50
_ACTIVE = ("pending", "deciding")


class ProposalError(Exception):
    def __init__(self, code, status=409):
        super().__init__(code)
        self.code = code
        self.status = status


class ProposalStore:
    def __init__(self, *, monotonic=time.monotonic, wall_ns=time.time_ns, keep_decided=20):
        self._monotonic = monotonic
        self._wall_ns = wall_ns
        self._keep_decided = max(0, keep_decided)
        self._condition = threading.Condition()
        self._entries = {}

    def _lookup(self, proposal_id):
        try:
            return self._entries[proposal_id]
        except KeyError:
            raise ProposalError("PROPOSAL_NOT_FOUND", 404) from None

    def _copy(self, entry):
        result = deepcopy(entry["public"])
        result["remaining_s"] = max(0, entry["deadline"] - self._monotonic())
        return result

    def _change(self, entry, status, decided_by=None, result=None):
        entry["public"].update(status=status)
        if status not in _ACTIVE:
            entry["public"].update(
                decided_by=deepcopy(decided_by), decided_ns=self._wall_ns(),
                result=deepcopy(result),
            )
        self._condition.notify_all()

    def _expire(self):
        now = self._monotonic()
        expired = []
        for entry in self._entries.values():
            if entry["public"]["status"] == "pending" and now >= entry["deadline"]:
                self._change(entry, "expired")
                expired.append(self._copy(entry))
        return expired

    @staticmethod
    def _require_pending(entry):
        if entry["public"]["status"] != "pending":
            raise ProposalError("PROPOSAL_NOT_PENDING")

    def create(self, kind, params, fingerprint, proposed_by, summary, image_asset_id=None):
        with self._condition:
            if kind not in KINDS:
                raise ProposalError("PROPOSAL_KIND_INVALID", 422)
            # Copy caller-owned data before changing any existing proposal.
            created = self._wall_ns()
            entry = {
                "deadline": self._monotonic() + TTL_S[kind],
                "fingerprint": deepcopy(fingerprint),
                "public": dict(
                    id=str(uuid4()), kind=kind, params=deepcopy(params), summary=summary,
                    image_asset_id=image_asset_id, status="pending", created_ns=created,
                    expires_ns=created + TTL_S[kind] * 1_000_000_000,
                    proposed_by=deepcopy(proposed_by), decided_by=None,
                    decided_ns=None, result=None,
                ),
            }
            self._expire()
            for older in self._entries.values():
                if (older["public"]["status"] == "pending"
                        and older["public"]["proposed_by"]["token_id"] == proposed_by["token_id"]):
                    self._change(older, "superseded")
            while len(self._entries) >= 200:
                oldest = next((key for key, value in self._entries.items()
                               if value["public"]["status"] not in _ACTIVE), None)
                if oldest is None:
                    raise ProposalError("PROPOSAL_STORE_FULL")
                del self._entries[oldest]
            self._entries[entry["public"]["id"]] = entry
            self._condition.notify_all()
            return self._copy(entry)

    def get(self, proposal_id):
        with self._condition:
            self._expire()
            return self._copy(self._lookup(proposal_id))

    def pending(self):
        with self._condition:
            self._expire()
            return [self._copy(e) for e in self._entries.values()
                    if e["public"]["status"] == "pending"]

    def recent(self):
        with self._condition:
            self._expire()
            entries = list(reversed(self._entries.values()))
            pending = [e for e in entries if e["public"]["status"] == "pending"]
            others = [e for e in entries if e["public"]["status"] != "pending"]
            return [self._copy(e) for e in pending + others[:self._keep_decided]]

    def cancel(self, proposal_id, token_id):
        with self._condition:
            self._expire()
            entry = self._lookup(proposal_id)
            if entry["public"]["proposed_by"]["token_id"] != token_id:
                raise ProposalError("PROPOSAL_NOT_OWNED", 403)
            self._require_pending(entry)
            self._change(entry, "cancelled")
            return self._copy(entry)

    def reject(self, proposal_id, decided_by):
        with self._condition:
            self._expire()
            entry = self._lookup(proposal_id)
            self._require_pending(entry)
            self._change(entry, "rejected", decided_by)
            return self._copy(entry)

    def claim(self, proposal_id, fingerprint):
        with self._condition:
            entry = self._lookup(proposal_id)
            self._require_pending(entry)
            if self._monotonic() >= entry["deadline"]:
                self._change(entry, "expired")
                raise ProposalError("PROPOSAL_EXPIRED")
            if fingerprint != entry["fingerprint"]:
                self._change(entry, "stale")
                raise ProposalError("PROPOSAL_STALE")
            self._change(entry, "deciding")
            return self._copy(entry)

    def finish(self, proposal_id, status, decided_by, result=None):
        with self._condition:
            entry = self._lookup(proposal_id)
            if entry["public"]["status"] != "deciding":
                raise ProposalError("PROPOSAL_NOT_DECIDING")
            if status not in ("approved", "failed"):
                raise ProposalError("PROPOSAL_STATUS_INVALID", 422)
            self._change(entry, status, decided_by, result)
            return self._copy(entry)

    def expire_due(self):
        with self._condition:
            return self._expire()

    def wait(self, proposal_id, timeout_s):
        # A real timeout still elapses when tests inject a stationary expiry clock.
        end = time.monotonic() + max(0, min(WAIT_LIMIT_S, timeout_s))
        with self._condition:
            entry = self._lookup(proposal_id)
            while True:
                self._expire()
                remaining = end - time.monotonic()
                if entry["public"]["status"] not in _ACTIVE or remaining <= 0:
                    return self._copy(entry)
                if entry["public"]["status"] == "pending":
                    remaining = min(remaining, max(0, entry["deadline"] - self._monotonic()))
                self._condition.wait(remaining)
