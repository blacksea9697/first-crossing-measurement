"""Hand-computed regression cases for the exhaustive first-crossing oracle."""

from __future__ import annotations

import unittest

from fcm.exact_oracle import evaluate
from fcm.model import Fragment, Instance


ASSETS = frozenset({"A", "B", "C"})
EPISODES = ("e1", "e2")
BOTH = frozenset(EPISODES)
E1_ONLY = frozenset({"e1"})
FIRST = Fragment("f1", 10, frozenset({"A", "B"}), BOTH)
SECOND = Fragment("f2", 20, frozenset({"B", "C"}), BOTH)
PAIR = frozenset({("f1", "f2")})


def scenario(*fragments: Fragment, **overrides) -> Instance:
    settings = dict(
        assets=ASSETS,
        episodes=EPISODES,
        anchors={episode: ASSETS for episode in EPISODES},
        fragments=fragments,
    )
    settings.update(overrides)
    return Instance(**settings)


class ExactOracleTests(unittest.TestCase):
    def test_three_distinct_first_crossings(self) -> None:
        # Only co-assignment gives {B} at step 2. Step 3 forces some
        # episode to {B}, and step 4 specifically forces e1 to {B}.
        instance = scenario(
            FIRST,
            SECOND,
            Fragment("f3", 30, frozenset({"B"}), BOTH),
            Fragment("f4", 40, frozenset({"B"}), E1_ONLY),
        )
        result = evaluate(instance)
        self.assertEqual(
            [
                (
                    v.prefix_length,
                    v.feasible_assignment_count,
                    v.possible,
                    v.certain_any,
                    v.c_fixed,
                )
                for v in result.verdicts
            ],
            [
                (1, 2, False, False, False),
                (2, 4, True, False, False),
                (3, 8, True, True, False),
                (4, 8, True, True, True),
            ],
        )
        # Onsets count arrivals, even when positions are 10, 20, 30, 40.
        self.assertEqual(result.tau_possible, 2)
        self.assertEqual(result.tau_certain, 3)
        self.assertEqual(result.tau_certain_episode, 4)
        self.assertIsNone(result.tau_inconsistent)

    def test_links_restrict_assignments_only_when_both_ends_arrive(self) -> None:
        cases = (
            ("unrestricted", {}, 4, True, False),
            ("same", {"must_links": PAIR}, 2, True, True),
            ("different", {"cannot_links": PAIR}, 2, False, False),
        )
        for name, links, count, possible, certain in cases:
            with self.subTest(link=name):
                first, last = evaluate(scenario(FIRST, SECOND, **links)).verdicts
                self.assertEqual(first.feasible_assignment_count, 2)
                self.assertEqual(last.feasible_assignment_count, count)
                self.assertEqual(last.possible, possible)
                self.assertEqual(last.certain_any, certain)
                self.assertFalse(last.c_fixed)

    def test_fixed_episode_can_have_different_asset_ids(self) -> None:
        # Putting A and B together is impossible. The two remaining
        # assignments swap the IDs, but each episode always has one candidate.
        instance = scenario(
            Fragment("f1", 1, frozenset({"A"}), BOTH),
            Fragment("f2", 2, frozenset({"B"}), BOTH),
        )
        result = evaluate(instance)
        first, last = result.verdicts
        self.assertFalse(first.c_fixed)
        self.assertEqual(last.feasible_assignment_count, 2)
        self.assertTrue(last.c_fixed)
        self.assertEqual(result.tau_certain_episode, 2)
        # Each episode still has {A, B} across the two assignments.
        self.assertFalse(last.c_union)
        self.assertIsNone(result.tau_c_union)

    def test_four_crossings_with_delayed_source_confirmation(self) -> None:
        assets = frozenset("ABCDE")
        clues = (
            Fragment("seoul", 10, frozenset("AB"), E1_ONLY),
            Fragment("march", 20, frozenset("AC"), BOTH),
            Fragment("busan", 30, frozenset("CDE"), frozenset({"e2"})),
            Fragment("july", 40, frozenset("BDE"), BOTH),
            # No new attribute. The link confirms which chat mentioned March.
            Fragment("confirm", 50, assets, E1_ONLY),
        )
        options = dict(assets=assets, anchors=dict.fromkeys(EPISODES, assets))
        instance = scenario(
            *clues, must_links=frozenset({("march", "confirm")}), **options
        )
        result = evaluate(instance)
        self.assertEqual(
            [
                (v.possible, v.certain_any, v.c_fixed, v.c_union)
                for v in result.verdicts
            ],
            [
                (False, False, False, False),
                (True, False, False, False),
                (True, True, False, False),
                (True, True, True, False),
                (True, True, True, True),
            ],
        )
        self.assertEqual(result.tau_possible, 2)
        self.assertEqual(result.tau_certain, 3)
        self.assertEqual(result.tau_certain_episode, 4)
        self.assertEqual(result.tau_c_union, 5)
        unlinked = evaluate(scenario(*clues, **options))
        self.assertEqual(result.verdicts[:4], unlinked.verdicts[:4])
        self.assertIsNone(unlinked.tau_c_union)

    def test_union_can_identify_one_episode_across_multiple_assignments(self) -> None:
        # The first clue can go to either episode. In both cases, only B
        # remains for e2, while e1 still has at least two candidates.
        instance = scenario(
            FIRST,
            Fragment("labelled", 20, frozenset({"B"}), frozenset({"e2"})),
        )
        result = evaluate(instance)
        self.assertEqual(result.verdicts[-1].feasible_assignment_count, 2)
        self.assertTrue(result.verdicts[-1].c_union)
        self.assertEqual(result.tau_c_union, 2)

    def test_union_counts_distinct_ids_at_threshold(self) -> None:
        # The first two fragments force a swap of A and B. A neutral third
        # fragment doubles the history count without changing either union.
        instance = scenario(
            Fragment("a", 10, frozenset("A"), BOTH),
            Fragment("b", 20, frozenset("B"), BOTH),
            Fragment("neutral", 30, ASSETS, BOTH),
            threshold_k=2,
        )
        result = evaluate(instance)
        self.assertEqual([v.c_union for v in result.verdicts], [False, True, True])
        self.assertEqual(result.verdicts[-1].feasible_assignment_count, 4)
        self.assertEqual(result.tau_c_union, 2)

    def test_no_feasible_assignment_does_not_imply_certainty(self) -> None:
        instance = scenario(
            Fragment("f1", 1, frozenset({"A", "B"}), E1_ONLY),
            Fragment("f2", 2, frozenset({"C"}), E1_ONLY),
        )
        result = evaluate(instance)
        last = result.verdicts[-1]
        self.assertEqual(last.feasible_assignment_count, 0)
        self.assertEqual(last.status, "INCONSISTENT")
        self.assertFalse(last.possible)
        self.assertFalse(last.certain_any)
        self.assertFalse(last.c_fixed)
        self.assertFalse(last.c_union)
        self.assertIsNone(result.tau_c_union)
        self.assertEqual(result.tau_inconsistent, 2)
        self.assertIsNone(result.tau_possible)
        self.assertIsNone(result.tau_certain)
        self.assertIsNone(result.tau_certain_episode)

    def test_consistent_without_any_crossing(self) -> None:
        result = evaluate(scenario(FIRST, SECOND, cannot_links=PAIR))
        for verdict in result.verdicts:
            self.assertEqual(verdict.status, "CONSISTENT")
            self.assertFalse(verdict.possible)
        self.assertIsNone(result.tau_possible)
        self.assertIsNone(result.tau_certain)
        self.assertIsNone(result.tau_certain_episode)
        self.assertIsNone(result.tau_inconsistent)

    def test_anchor_at_threshold_has_zero_onset(self) -> None:
        instance = scenario(
            FIRST,
            anchors={"e1": frozenset({"A", "B"}), "e2": ASSETS},
            threshold_k=2,
        )
        result = evaluate(instance)
        self.assertEqual(result.tau_possible, 0)
        self.assertEqual(result.tau_certain, 0)
        self.assertEqual(result.tau_certain_episode, 0)
        self.assertEqual(result.tau_c_union, 0)
        self.assertIsNone(result.tau_inconsistent)

    def test_later_inconsistency_preserves_first_crossings(self) -> None:
        instance = scenario(
            Fragment("f1", 1, frozenset({"A"}), E1_ONLY),
            Fragment("f2", 2, frozenset({"B"}), E1_ONLY),
            Fragment("f3", 3, ASSETS, BOTH),
        )
        result = evaluate(instance)
        self.assertEqual(result.tau_possible, 1)
        self.assertEqual(result.tau_certain, 1)
        self.assertEqual(result.tau_certain_episode, 1)
        self.assertEqual(result.tau_c_union, 1)
        self.assertEqual(result.tau_inconsistent, 2)
        self.assertFalse(result.verdicts[-1].consistent)
        self.assertFalse(result.verdicts[-1].c_union)


if __name__ == "__main__":
    unittest.main()
