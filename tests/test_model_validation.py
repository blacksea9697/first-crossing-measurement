"""Unit tests for Instance validation branches and t=0 onset semantics."""

from __future__ import annotations

import unittest

from fcm import exact_oracle, frontier_dp
from fcm.model import Fragment, Instance, identified


def make_instance(**overrides) -> Instance:
    base = dict(
        assets=frozenset({"a1", "a2", "a3"}),
        episodes=("e1",),
        anchors={"e1": frozenset({"a1", "a2", "a3"})},
        fragments=(
            Fragment("f1", 0, frozenset({"a1", "a2"}), frozenset({"e1"})),
            Fragment("f2", 1, frozenset({"a1"}), frozenset({"e1"})),
        ),
        threshold_k=1,
    )
    base.update(overrides)
    return Instance(**base)


class ValidationTests(unittest.TestCase):
    def test_valid_instance_passes(self) -> None:
        make_instance()

    def test_threshold_k_below_one(self) -> None:
        with self.assertRaisesRegex(ValueError, "threshold_k"):
            make_instance(threshold_k=0)

    def test_empty_episodes(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one episode"):
            make_instance(episodes=(), anchors={})

    def test_empty_fragments(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one fragment"):
            make_instance(fragments=())

    def test_duplicate_episode_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate episode"):
            make_instance(episodes=("e1", "e1"))

    def test_missing_anchor(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing or empty anchor"):
            make_instance(anchors={})

    def test_anchor_for_unknown_episode(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown episode"):
            make_instance(
                anchors={
                    "e1": frozenset({"a1", "a2", "a3"}),
                    "ghost": frozenset({"a1"}),
                }
            )

    def test_anchor_outside_universe(self) -> None:
        with self.assertRaisesRegex(ValueError, "outside asset universe"):
            make_instance(anchors={"e1": frozenset({"a1", "zz"})})

    def test_duplicate_fragment_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate fragment"):
            make_instance(
                fragments=(
                    Fragment("f1", 0, frozenset({"a1"}), frozenset({"e1"})),
                    Fragment("f1", 1, frozenset({"a2"}), frozenset({"e1"})),
                )
            )

    def test_candidate_outside_universe(self) -> None:
        with self.assertRaisesRegex(ValueError, "candidate set outside"):
            make_instance(
                fragments=(
                    Fragment("f1", 0, frozenset({"zz"}), frozenset({"e1"})),
                )
            )

    def test_domain_outside_episodes(self) -> None:
        with self.assertRaisesRegex(ValueError, "episode domain outside"):
            make_instance(
                fragments=(
                    Fragment("f1", 0, frozenset({"a1"}), frozenset({"ghost"})),
                )
            )

    def test_link_unknown_fragment(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown fragment"):
            make_instance(must_links=frozenset({("f1", "ghost")}))

    def test_self_link(self) -> None:
        with self.assertRaisesRegex(ValueError, "must differ"):
            make_instance(cannot_links=frozenset({("f1", "f1")}))

    def test_contradictory_links(self) -> None:
        with self.assertRaisesRegex(ValueError, "contradictory"):
            make_instance(
                must_links=frozenset({("f1", "f2")}),
                cannot_links=frozenset({("f2", "f1")}),
            )


class ModelRegressionTests(unittest.TestCase):
    def test_caller_changes_cannot_move_the_onset(self) -> None:
        anchors = {"e1": frozenset({"a1", "a2", "a3"})}
        instance = make_instance(anchors=anchors)
        anchors["e1"] = frozenset({"a1"})
        self.assertEqual(exact_oracle.evaluate(instance).tau_possible, 2)
        dp = frontier_dp.evaluate(instance, frontier_mode="retain_all")
        self.assertEqual(dp.tau_possible, 2)

    def test_anchors_are_read_only(self) -> None:
        instance = make_instance()
        with self.assertRaises(TypeError):
            instance.anchors["e1"] = frozenset({"a1"})

    def test_mutable_anchor_values_are_snapshotted(self) -> None:
        candidates = {"a1", "a2", "a3"}
        instance = make_instance(anchors={"e1": candidates})
        candidates.clear()
        self.assertEqual(instance.anchors["e1"], frozenset({"a1", "a2", "a3"}))
        self.assertIsInstance(instance.anchors["e1"], frozenset)

    def test_threshold_must_be_a_positive_integer(self) -> None:
        for k in (True, False, 0, -1, 1.0, 1.5, float("nan"), float("inf"), "1", None):
            with self.subTest(threshold_k=k):
                with self.assertRaisesRegex(ValueError, "threshold_k"):
                    make_instance(threshold_k=k)
                with self.assertRaisesRegex(ValueError, "threshold_k"):
                    identified(frozenset({"a1"}), k)

    def test_identification_requires_one_to_k_candidates(self) -> None:
        self.assertFalse(identified(frozenset(), 2))
        self.assertTrue(identified(frozenset({"a1"}), 2))
        self.assertTrue(identified(frozenset({"a1", "a2"}), 2))
        self.assertFalse(identified(frozenset({"a1", "a2", "a3"}), 2))

    def test_links_activate_only_after_both_fragments_arrive(self) -> None:
        for field in ("must_links", "cannot_links"):
            with self.subTest(field=field):
                pair = ("f1", "f2")
                instance = make_instance(**{field: frozenset({pair})})
                for arrived in (set(), {"f1"}, {"f2"}):
                    self.assertEqual(instance.active_links(arrived), (set(), set()))
                expected = ({pair}, set()) if field == "must_links" else (set(), {pair})
                self.assertEqual(instance.active_links({"f1", "f2"}), expected)


class InitialOnsetTests(unittest.TestCase):
    """t=0 semantics: an anchor already at |B_e| <= K yields onset 0."""

    def _pre_identified(self) -> Instance:
        return make_instance(anchors={"e1": frozenset({"a1"})})

    def test_oracle_reports_zero_onset(self) -> None:
        result = exact_oracle.evaluate(self._pre_identified())
        self.assertEqual(result.tau_possible, 0)
        self.assertEqual(result.tau_certain, 0)

    def test_dp_reports_zero_onset(self) -> None:
        result = frontier_dp.evaluate(self._pre_identified())
        self.assertEqual(result.tau_possible, 0)
        self.assertEqual(result.tau_certain, 0)

    def test_unidentified_start_keeps_positive_onset(self) -> None:
        result = frontier_dp.evaluate(make_instance())
        self.assertGreaterEqual(result.tau_certain, 1)


if __name__ == "__main__":
    unittest.main()
