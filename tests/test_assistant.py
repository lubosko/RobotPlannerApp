"""Proposal lifecycle, isolation, expiry and concurrency tests."""

import threading
import time
import unittest
from unittest.mock import patch
from uuid import UUID

from robot_planner.assistant import ProposalError, ProposalStore, TTL_S


class ProposalStoreTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.wall = 1_000_000_000
        self.store = ProposalStore(monotonic=lambda: self.now, wall_ns=lambda: self.wall)
        self.author = dict(user_id=1, username="user", token_id="token", token_name="client")
        self.decider = dict(user_id=2, username="operator")

    def create(self, token="token", kind="pick_one"):
        return self.store.create(kind, {"nested": [1]}, {"revision": [1]},
                                 dict(self.author, token_id=token), "Review this proposal")

    def assert_error(self, code, function, *args, status=409):
        with self.assertRaises(ProposalError) as caught:
            function(*args)
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(caught.exception.status, status)

    def test_create_copies_and_supersedes_only_same_pending_token(self):
        first = self.create()
        self.assertEqual(UUID(first["id"]).version, 4)
        self.assertEqual(first["expires_ns"], self.wall + 120_000_000_000)
        self.assertEqual(first["remaining_s"], 120)
        first["params"]["nested"].append(2)
        first["proposed_by"]["username"] = "changed"
        self.assertEqual(self.store.get(first["id"])["params"], {"nested": [1]})
        other = self.create("other")
        latest = self.create()
        self.assertEqual(self.store.get(first["id"])["status"], "superseded")
        self.assertEqual([p["id"] for p in self.store.pending()], [other["id"], latest["id"]])
        self.assertEqual([p["id"] for p in self.store.recent()], [latest["id"], other["id"], first["id"]])
        self.assert_error("PROPOSAL_KIND_INVALID", self.create, "token", "unknown", status=422)
        self.assert_error("PROPOSAL_NOT_FOUND", self.store.get, "missing", status=404)

    def test_cancel_ownership_and_reject(self):
        item = self.create()
        self.assert_error("PROPOSAL_NOT_OWNED", self.store.cancel, item["id"], "other", status=403)
        self.assertEqual(self.store.cancel(item["id"], "token")["status"], "cancelled")
        self.assert_error("PROPOSAL_NOT_PENDING", self.store.cancel, item["id"], "token")
        item = self.create()
        rejected = self.store.reject(item["id"], self.decider)
        self.assertEqual(rejected["status"], "rejected")
        self.assertEqual(rejected["decided_by"], self.decider)
        self.assertEqual(rejected["decided_ns"], self.wall)
        self.assert_error("PROPOSAL_NOT_PENDING", self.store.reject, item["id"], self.decider)

    def test_claim_finish_and_second_approval(self):
        item = self.create()
        self.assert_error("PROPOSAL_NOT_DECIDING", self.store.finish, item["id"], "approved", self.decider)
        self.assertEqual(self.store.claim(item["id"], {"revision": [1]})["status"], "deciding")
        self.assert_error("PROPOSAL_NOT_PENDING", self.store.claim, item["id"], {"revision": [1]})
        self.assert_error("PROPOSAL_STATUS_INVALID", self.store.finish, item["id"], "pending", self.decider, status=422)
        self.now += 1000
        self.assertEqual(self.store.get(item["id"])["status"], "deciding")
        result = {"job": ["job-1"]}
        done = self.store.finish(item["id"], "approved", self.decider, result)
        result["job"].append("changed")
        self.assertEqual(done["status"], "approved")
        self.assertEqual(self.store.get(item["id"])["result"], {"job": ["job-1"]})
        self.assert_error("PROPOSAL_NOT_DECIDING", self.store.finish, item["id"], "failed", self.decider)
        item = self.create()
        self.store.claim(item["id"], {"revision": [1]})
        self.assertEqual(self.store.finish(item["id"], "failed", self.decider)["status"], "failed")

    def test_stale_and_expired_claim(self):
        item = self.create()
        self.assert_error("PROPOSAL_STALE", self.store.claim, item["id"], {"revision": [2]})
        self.assertEqual(self.store.get(item["id"])["status"], "stale")
        item = self.create()
        self.now += 120
        self.assert_error("PROPOSAL_EXPIRED", self.store.claim, item["id"], {"revision": [1]})
        self.assertEqual(self.store.get(item["id"])["status"], "expired")

    def test_expiration_reads_and_audit_list(self):
        for reader in (self.store.get, lambda _: self.store.pending(),
                       lambda _: self.store.recent(), lambda key: self.store.wait(key, 0)):
            item = self.create()
            self.now += 121
            reader(item["id"])
            self.assertEqual(self.store.get(item["id"])["status"], "expired")
            self.assertEqual(self.store.get(item["id"])["remaining_s"], 0)
        item = self.create(kind="verify_part")
        self.wall -= 1_000_000_000
        self.now += TTL_S["verify_part"]
        self.assertEqual([p["id"] for p in self.store.expire_due()], [item["id"]])
        self.assertEqual(self.store.expire_due(), [])

    def test_wait_wakes_on_finish_and_times_out(self):
        item = self.create()
        waiting = threading.Event()
        results = []
        original_wait = self.store._condition.wait

        def wait_started(timeout):
            waiting.set()
            return original_wait(timeout)

        with patch.object(self.store._condition, "wait", side_effect=wait_started):
            thread = threading.Thread(target=lambda: results.append(self.store.wait(item["id"], 2)))
            thread.start()
            self.assertTrue(waiting.wait(1))
            self.store.claim(item["id"], {"revision": [1]})
            self.store.finish(item["id"], "approved", self.decider)
            thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(results[0]["status"], "approved")
        item = self.create()
        start = time.monotonic()
        self.assertEqual(self.store.wait(item["id"], 0.03)["status"], "pending")
        self.assertGreaterEqual(time.monotonic() - start, 0.02)
        self.assertEqual(self.store.wait(item["id"], -1)["status"], "pending")

    def test_wait_clamps_upper_timeout_and_wakes_at_expiry(self):
        item = self.create()
        durations = []

        def expire(timeout):
            durations.append(timeout)
            self.now += 121

        with patch.object(self.store._condition, "wait", side_effect=expire):
            self.assertEqual(self.store.wait(item["id"], 1000)["status"], "expired")
        self.assertLessEqual(durations[0], 50)
        self.assertGreater(durations[0], 49)

    def test_simultaneous_claim_has_one_winner(self):
        item = self.create()
        barrier = threading.Barrier(3)
        outcomes = []

        def claim():
            barrier.wait()
            try:
                outcomes.append(self.store.claim(item["id"], {"revision": [1]})["status"])
            except ProposalError as exc:
                outcomes.append(exc.code)

        threads = [threading.Thread(target=claim) for _ in range(2)]
        for thread in threads:
            thread.start()
        barrier.wait()
        for thread in threads:
            thread.join(1)
        self.assertCountEqual(outcomes, ["deciding", "PROPOSAL_NOT_PENDING"])

    def test_size_bound_and_active_entries_are_preserved(self):
        first = self.create()
        for _ in range(220):
            self.create()
        self.assertEqual(len(self.store._entries), 200)
        self.assert_error("PROPOSAL_NOT_FOUND", self.store.get, first["id"], status=404)
        self.assertEqual(len(self.store.recent()), 21)
        store = ProposalStore()
        for index in range(200):
            store.create("pick_one", {}, {}, dict(self.author, token_id=str(index)), "Pending")
        self.assert_error("PROPOSAL_STORE_FULL", store.create, "pick_one", {}, {},
                          dict(self.author, token_id="extra"), "Pending")
        self.assertEqual(len(store.pending()), 200)


if __name__ == "__main__":
    unittest.main()
