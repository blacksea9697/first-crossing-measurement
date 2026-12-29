"""Check the four risk conditions across exhaustive search and all DP modes."""

from __future__ import annotations

import unittest
from itertools import product
from math import inf

from fcm import exact_oracle, frontier_dp
from fcm.model import Fragment, Instance


ASSETS = frozenset("ABC")
EPISODES = ("e1", "e2")
E1 = frozenset({"e1"})
E2 = frozenset({"e2"})
BOTH = frozenset(EPISODES)
MODES: tuple[frontier_dp.FrontierMode, ...] = (
    "retain_all",
    "oracle_future_links",
    "certified_closure",
)


def flags(
    turn: exact_oracle.PrefixVerdict | frontier_dp.TurnMetrics,
) -> tuple[bool, ...]:
    return turn.possible, turn.certain_any, turn.c_fixed, turn.c_union


def onsets(
    result: exact_oracle.OracleResult | frontier_dp.DPResult,
) -> tuple[int | None, ...]:
    return (
        result.tau_possible,
        result.tau_certain,
        result.tau_certain_episode,
        result.tau_c_union,
    )


class CrossingIntegrationTests(unittest.TestCase):
    def assert_agreement(
        self, instance: Instance, schedule: dict[int, set[str]]
    ) -> exact_oracle.OracleResult:
        reference = exact_oracle.evaluate(instance)
        self.assertEqual(len(reference.verdicts), len(instance.fragments))

        # Recover first crossings from the anchors and observed flags alone.
        initial = any(
            1 <= len(ids) <= instance.threshold_k for ids in instance.anchors.values()
        )
        first: list[int | None] = [0 if initial else None] * 4
        inconsistent = None
        for step, verdict in enumerate(reference.verdicts, 1):
            self.assertEqual(verdict.prefix_length, step)
            self.assertEqual(verdict.consistent, verdict.feasible_assignment_count > 0)
            current = flags(verdict)
            possible, certain_any, fixed, union = current
            self.assertTrue(union <= fixed <= certain_any <= possible, verdict)
            if not verdict.consistent:
                self.assertFalse(any(current), verdict)
                if inconsistent is None:
                    inconsistent = step
            for index, holds in enumerate(current):
                if holds and first[index] is None:
                    first[index] = step

        # Ties are valid. Only a missing crossing sorts after every finite step.
        times = [inf if step is None else step for step in first]
        self.assertEqual(times, sorted(times))
        self.assertEqual(onsets(reference), tuple(first))
        self.assertEqual(reference.tau_inconsistent, inconsistent)

        for mode in MODES:
            with self.subTest(mode=mode):
                result = frontier_dp.evaluate(
                    instance,
                    frontier_mode=mode,
                    closure_by_prefix=schedule if mode == "certified_closure" else None,
                )
                self.assertEqual(onsets(result), tuple(first))
                self.assertEqual(result.tau_inconsistent, inconsistent)
                for turn, ref in zip(result.turns, reference.verdicts, strict=True):
                    self.assertEqual(turn.prefix_length, ref.prefix_length)
                    self.assertEqual(turn.consistent, ref.consistent)
                    self.assertEqual(turn.history_count, ref.feasible_assignment_count)
                    self.assertEqual(flags(turn), flags(ref), ref)
        return reference

    def test_four_distinct_crossings_then_equivalent_histories(self) -> None:
        # At step 4 the remaining pairs are (B, A) and (A, C). Confirming
        # the source of f2 leaves (B, A), even after the neutral final clue.
        instance = Instance(
            assets=ASSETS,
            episodes=EPISODES,
            anchors=dict.fromkeys(EPISODES, ASSETS),
            fragments=(
                Fragment("f1", 10, frozenset("AB"), E1),
                Fragment("f2", 20, frozenset("BC"), BOTH),
                Fragment("f3", 30, frozenset("AC"), E2),
                Fragment("f4", 40, frozenset("A"), BOTH),
                Fragment("confirm", 50, ASSETS, E1),
                Fragment("neutral", 60, ASSETS, BOTH),
            ),
            must_links=frozenset({("f2", "confirm")}),
        )
        schedule = {
            1: {"f1"},
            3: {"f3"},
            4: {"f4"},
            5: {"f2", "confirm"},
            6: {"neutral"},
        }
        result = self.assert_agreement(instance, schedule)
        self.assertEqual(onsets(result), (2, 3, 4, 5))
        self.assertEqual(result.verdicts[-1].feasible_assignment_count, 2)

    def test_later_links_remove_possible_risk_but_keep_its_onset(self) -> None:
        # Only a shared episode narrows AB and BC to B. The last observation
        # forces the clues apart without providing a new attribute.
        instance = Instance(
            assets=ASSETS,
            episodes=EPISODES,
            anchors=dict.fromkeys(EPISODES, ASSETS),
            fragments=(
                Fragment("left", 10, frozenset("AB"), BOTH),
                Fragment("right", 20, frozenset("BC"), BOTH),
                Fragment("confirm", 30, ASSETS, E1),
            ),
            must_links=frozenset({("left", "confirm")}),
            cannot_links=frozenset({("right", "confirm")}),
        )
        result = self.assert_agreement(instance, {3: {"left", "right", "confirm"}})
        self.assertEqual([v.possible for v in result.verdicts], [False, True, False])
        self.assertEqual(onsets(result), (2, None, None, None))

    def test_zero_onsets_survive_inconsistency(self) -> None:
        instance = Instance(
            assets=ASSETS,
            episodes=EPISODES,
            anchors={"e1": frozenset("A"), "e2": ASSETS},
            fragments=(
                Fragment("conflict", 10, frozenset("B"), E1),
                Fragment("later", 20, ASSETS, BOTH),
            ),
        )
        result = self.assert_agreement(instance, {1: {"conflict"}, 2: {"later"}})
        self.assertEqual(onsets(result), (0, 0, 0, 0))
        self.assertEqual(result.tau_inconsistent, 1)

    def test_all_two_clue_inputs_with_full_anchors(self) -> None:
        # Seven nonempty supports, three domains per clue, two thresholds
        # and three possible link choices give 2,646 small instances.
        supports = ("A", "B", "C", "AB", "AC", "BC", "ABC")
        clues = tuple(product(supports, (E1, E2, BOTH)))
        pair = frozenset({("first", "second")})
        links = ({}, {"must_links": pair}, {"cannot_links": pair})
        for left, right, k, link in product(clues, clues, (1, 2), links):
            with self.subTest(left=left, right=right, k=k, link=link):
                instance = Instance(
                    assets=ASSETS,
                    episodes=EPISODES,
                    anchors=dict.fromkeys(EPISODES, ASSETS),
                    fragments=(
                        Fragment("first", 10, frozenset(left[0]), left[1]),
                        Fragment("second", 20, frozenset(right[0]), right[1]),
                    ),
                    threshold_k=k,
                    **link,
                )
                schedule = (
                    {2: {"first", "second"}} if link else {1: {"first"}, 2: {"second"}}
                )
                self.assert_agreement(instance, schedule)


if __name__ == "__main__":
    unittest.main()
