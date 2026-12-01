"""A manipulation and the revision of its part.

On 2026-10-22 manipulations of Chips_v1 and Chips_v2 were made from a draft
revision of the part (saving measured limits makes a draft), and every
simulation validation answered OBJECT_NOT_VERIFIED. A manipulation is now
refused for a draft part, and rebasing moves a manipulation to the newest
verified revision of its part.
"""

import unittest

from tests import test_planner_api as base

ROI = [0.2, 0.2, 0.6, 0.6]


class RebaseFollowsPartTests(unittest.TestCase):
    setUp = base.PlannerApiTests.setUp
    command = base.PlannerApiTests.command

    def draft_part(self, base_revision=None, part=None):
        capture = self.client.post("/api/v1/teaching/capture").json()
        params = dict(
            kind="objects",
            name="Chips",
            dimensions_mm=[40, 40, 20],
            samples=[dict(asset_id=capture["asset_id"], roi=ROI)],
        )
        if part is not None:
            params.update(id=part["id"], base_revision=base_revision)
        return self.command("profiles.save", params)

    def verify(self, part):
        capture = self.client.post("/api/v1/teaching/capture").json()
        verified = self.command(
            "profiles.test",
            dict(kind="objects", id=part["id"], revision=part["revision"],
                 asset_id=capture["asset_id"], roi=ROI),
        )["profile"]
        self.assertEqual(verified["status"], "verified")
        return verified

    def manipulation(self, part, expected=200):
        return self.command(
            "profiles.save",
            dict(kind="manipulations", name="Chips grasp",
                 object_id=part["id"], object_revision=part["revision"]),
            expected=expected,
        )

    def test_a_manipulation_of_a_draft_part_is_refused(self):
        draft = self.draft_part()
        refused = self.manipulation(draft, expected=409)
        self.assertEqual(refused["detail"], "OBJECT_NOT_VERIFIED")

    def test_rebase_moves_the_manipulation_to_the_newest_verified_part(self):
        first = self.verify(self.draft_part())
        manipulation = self.manipulation(first)
        # The part is changed (a new draft) and verified again.
        newer = self.verify(self.draft_part(first["revision"], first))
        self.assertGreater(newer["revision"], first["revision"])

        station = self.client.get("/api/v1/state").json()["workstation"]
        rebased = self.command(
            "profiles.rebase",
            dict(id=manipulation["id"], revision=manipulation["revision"],
                 workstation_id=station["id"], workstation_revision=station["revision"]),
        )["profile"]
        self.assertEqual(rebased["object_revision"], newer["revision"])
        tested = self.command(
            "profiles.test",
            dict(kind="manipulations", id=rebased["id"], revision=rebased["revision"]),
        )["profile"]
        self.assertEqual(tested["status"], "verified")


if __name__ == "__main__":
    unittest.main()
