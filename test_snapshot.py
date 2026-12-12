import unittest

import numpy as np

from build_snapshot import period
from ranking import Snapshot, serving_folder


class RankingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Snapshot()

    def test_inclusive_cutoff(self):
        dates = ["2026-08-16", "2026-08-17", "2026-11-09T23:59:59", "2026-11-10"]
        rows = [{"event_datetime": d} for d in dates]
        self.assertEqual(period(rows), rows[1:3])

    def test_review(self):
        ids = (serving_folder().parent / "review_members.txt").read_text().splitlines()
        self.assertEqual(len(ids), 24)
        self.assertEqual(ids[4], ids[18])
        for m in ids:
            self.assertIn(m, self.s.users)

    def test_all_profiles(self):
        s = self.s
        matching = 0
        for i in s.users.values():
            picks = s.rank(i)
            ids = {r["title_id"] for r in picks}
            self.assertEqual(len(picks), 10)
            self.assertEqual(len(ids), 10)
            self.assertFalse(any(s.counts[i, int(t[3:]) - 1] for t in ids))
            scores = [r["score"] for r in picks]
            self.assertEqual(scores, sorted(scores, reverse=True))
            if s.matching_launch(i).any():
                matching += 1
                self.assertTrue(any(s.catalog[j]["title_id"] in ids
                                    for j in np.flatnonzero(s.matching_launch(i))))
        self.assertGreater(matching, 0)

    def test_order_with_learned_scorer(self):
        s = self.s
        for i in list(s.users.values())[::11]:
            q = s.query(i)
            scores = np.dot(s.titles[:, :-1], q[:-1]) + s.titles[:, -1]
            expected = [s.catalog[j]["title_id"] for j in np.argsort(-scores)
                        if not s.counts[i, j]][:10]
            self.assertEqual([r["title_id"] for r in s.rank(i, mode="learned")], expected)

    def test_launch_policy_is_general_and_requires_strict_majority(self):
        s = Snapshot()
        i = 0
        j = next(j for j in range(len(s.catalog)) if not s.counts[i, j] and not s.launch[j])
        s.launch[:] = False
        s.launch[j] = True
        s.support[j] = 0
        s.shares[i, j] = .5
        self.assertFalse(s.matching_launch(i).any())
        s.shares[i, j] = .51
        self.assertIn(s.catalog[j]["title_id"], [r["title_id"] for r in s.rank(i)])
        s.counts[i, j] = 1
        self.assertNotIn(s.catalog[j]["title_id"], [r["title_id"] for r in s.rank(i)])

    def test_no_launch_when_unavailable(self):
        s = self.s
        i = next(i for i in s.users.values() if s.matching_launch(i).any())
        released = ~s.launch
        ids = {p["title_id"] for p in s.rank(i, available=released)}
        self.assertTrue(ids.isdisjoint({s.catalog[j]["title_id"] for j in np.flatnonzero(s.launch)}))
