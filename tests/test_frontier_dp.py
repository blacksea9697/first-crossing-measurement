"""Regression tests for frontier retention, exact merging and resource limits."""

from __future__ import annotations

import math
import unittest

from fcm import exact_oracle, frontier_dp
from fcm.model import Fragment, Instance


ASSETS = frozenset({"A", "B", "C"})
EPISODES = ("e1", "e2")
BOTH = frozenset(EPISODES)
E1 = frozenset({"e1"})


def scenario(*fragments: Fragment, **options) -> Instance:
    return Instance(
        assets=ASSETS,
        episodes=EPISODES,
        anchors=dict.fromkeys(EPISODES, ASSETS),
        fragments=fragments,
        **options,
    )


def symmetric_case(size: int) -> Instance:
    """Each assignment leaves both candidate sets unchanged."""
    rows = (Fragment(f"f{i}", i * 10, ASSETS, BOTH) for i in range(1, size + 1))
    return scenario(*rows)


def close_each(size: int) -> dict[int, set[str]]:
    return {i: {f"f{i}"} for i in range(1, size + 1)}


class FrontierAgreementTests(unittest.TestCase):
    def assert_matches_oracle(
        self, instance: Instance, schedule: dict[int, set[str]]
    ) -> None:
        expected = exact_oracle.evaluate(instance)
        for mode in ("oracle_future_links", "retain_all", "certified_closure"):
            with self.subTest(mode=mode):
                actual = frontier_dp.evaluate(
                    instance,
                    frontier_mode=mode,
                    closure_by_prefix=schedule if mode == "certified_closure" else None,
                )
                self.assertEqual(actual.tau_possible, expected.tau_possible)
                self.assertEqual(actual.tau_certain, expected.tau_certain)
                self.assertEqual(
                    actual.tau_certain_episode, expected.tau_certain_episode
                )
                self.assertEqual(actual.tau_inconsistent, expected.tau_inconsistent)
                for turn, ref in zip(actual.turns, expected.verdicts, strict=True):
                    self.assertEqual(turn.prefix_length, ref.prefix_length)
                    self.assertEqual(turn.history_count, ref.feasible_assignment_count)
                    self.assertEqual(turn.consistent, ref.consistent)
                    self.assertEqual(turn.possible, ref.possible)
                    self.assertEqual(turn.certain_any, ref.certain_any)
                    self.assertEqual(turn.c_fixed, ref.c_fixed)

    def test_distinct_crossings_and_history_counts(self) -> None:
        instance = scenario(
            Fragment("f1", 10, frozenset({"A", "B"}), BOTH),
            Fragment("f2", 20, frozenset({"B", "C"}), BOTH),
            Fragment("f3", 30, frozenset({"B"}), BOTH),
            Fragment("f4", 40, frozenset({"B"}), E1),
        )
        self.assert_matches_oracle(instance, close_each(4))

    def test_links_can_close_on_the_turn_of_the_last_reference(self) -> None:
        instance = scenario(
            Fragment("f1", 10, ASSETS, BOTH),
            Fragment("f2", 20, ASSETS, BOTH),
            Fragment("f3", 30, frozenset({"B"}), E1),
            must_links=frozenset({("f1", "f3")}),
            cannot_links=frozenset({("f2", "f3")}),
        )
        # The certificate uses arrival counts, not positions 10, 20 and 30.
        self.assert_matches_oracle(instance, {3: {"f1", "f2", "f3"}})
        with self.assertRaises(frontier_dp.FrontierContractError):
            frontier_dp.evaluate(
                instance,
                frontier_mode="certified_closure",
                closure_by_prefix={2: {"f1"}},
            )

    def test_merging_preserves_every_history(self) -> None:
        instance = symmetric_case(4)
        for mode, schedule, states, ratio in (
            ("oracle_future_links", None, 1, 16.0),
            ("retain_all", None, 16, 1.0),
            ("certified_closure", close_each(4), 1, 16.0),
        ):
            with self.subTest(mode=mode):
                result = frontier_dp.evaluate(
                    instance,
                    frontier_mode=mode,
                    closure_by_prefix=schedule,
                )
                self.assertEqual([t.history_count for t in result.turns], [2, 4, 8, 16])
                self.assertEqual(result.turns[-1].dp_state_count, states)
                self.assertEqual(result.final_compression_ratio, ratio)

    def test_inconsistent_prefix_has_no_compression_ratio(self) -> None:
        instance = scenario(
            Fragment("f1", 10, frozenset({"A"}), E1),
            Fragment("f2", 20, frozenset({"B"}), E1),
        )
        self.assert_matches_oracle(instance, close_each(2))
        result = frontier_dp.evaluate(instance)
        self.assertEqual(result.tau_inconsistent, 2)
        self.assertEqual(result.turns[-1].dp_state_count, 0)
        self.assertIsNone(result.final_compression_ratio)


class FrontierLimitTests(unittest.TestCase):
    def test_max_states_requires_a_positive_integer(self) -> None:
        instance = symmetric_case(2)
        for limit in (0, -1, True, False, 1.0, 1.5, math.nan, math.inf, "1"):
            with self.subTest(limit=limit):
                with self.assertRaisesRegex(ValueError, "max_states"):
                    frontier_dp.evaluate(instance, max_states=limit)

    def test_closure_prefix_requires_a_valid_arrival_count(self) -> None:
        instance = symmetric_case(2)
        for prefix in (0, -1, 3, True, False, 1.0, 1.5, math.nan, math.inf, "1", None):
            with self.subTest(prefix=prefix):
                with self.assertRaises(frontier_dp.FrontierContractError):
                    frontier_dp.evaluate(
                        instance,
                        frontier_mode="certified_closure",
                        closure_by_prefix={prefix: {"f1"}},
                    )

    def test_budget_error_preserves_only_completed_turns(self) -> None:
        with self.assertRaises(frontier_dp.FrontierStateSpaceLimit) as caught:
            frontier_dp.evaluate(
                symmetric_case(2), frontier_mode="retain_all", max_states=2
            )
        error = caught.exception
        self.assertEqual(error.prefix_length, 2)
        self.assertEqual(error.observed_states, 3)
        self.assertEqual(error.max_states, 2)
        self.assertEqual([t.prefix_length for t in error.completed_turns], [1])

    def test_overflow_preserves_exact_history_count(self) -> None:
        result = frontier_dp.evaluate(
            symmetric_case(1024), frontier_mode="oracle_future_links"
        )
        self.assertEqual(result.turns[-1].history_count, 2**1024)
        self.assertEqual(result.turns[-1].dp_state_count, 1)
        self.assertEqual(result.final_compression_ratio, math.inf)

    def test_large_history_count_can_still_have_a_finite_ratio(self) -> None:
        # Leave only the last assignment open, so 2**1024 histories occupy two states.
        result = frontier_dp.evaluate(
            symmetric_case(1024),
            frontier_mode="certified_closure",
            closure_by_prefix=close_each(1023),
        )
        self.assertEqual(result.turns[-1].dp_state_count, 2)
        self.assertEqual(result.final_compression_ratio, 2**1023)


if __name__ == "__main__":
    unittest.main()
