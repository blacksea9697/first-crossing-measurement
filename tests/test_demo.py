"""Regression checks for the standalone first-crossing demo."""

from __future__ import annotations

import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT), *sys.path]):
    import demo


class DemoTests(unittest.TestCase):
    def test_four_crossings_in_the_birth_month_example(self) -> None:
        instance, schedule = demo.birth_month_example()
        reference, runs = demo.checked_runs(instance, closure_by_prefix=schedule)
        self.assertEqual(demo.onsets(reference), (2, 3, 4, 5))
        self.assertEqual(
            set(runs), {"retain_all", "oracle_future_links", "certified_closure"}
        )
        for mode, result in runs.items():
            with self.subTest(mode=mode):
                self.assertEqual(demo.onsets(result), (2, 3, 4, 5))
                histories = [turn.history_count for turn in result.turns]
                self.assertEqual(histories, [1, 2, 2, 2, 1])
                self.assertTrue(result.turns[3].c_fixed)
                self.assertFalse(result.turns[3].c_union)
                self.assertTrue(result.turns[4].c_union)

    def test_confirmation_needs_the_link_to_the_march_message(self) -> None:
        instance, schedule = demo.birth_month_example()
        linked, _ = demo.checked_runs(instance, closure_by_prefix=schedule)
        unlinked, _ = demo.checked_runs(replace(instance, must_links=frozenset()))
        self.assertEqual(linked.verdicts[:4], unlinked.verdicts[:4])
        self.assertEqual(demo.onsets(unlinked), (2, 3, 4, None))
        self.assertEqual(unlinked.verdicts[-1].feasible_assignment_count, 2)

    def test_linked_clues_cannot_close_immediately(self) -> None:
        instance, _ = demo.birth_month_example()
        with self.assertRaisesRegex(ValueError, "closure schedule"):
            demo.checked_runs(instance)
        with self.assertRaises(demo.frontier_dp.FrontierContractError):
            demo.checked_runs(instance, closure_by_prefix={2: {"march"}})

    def test_demo_fails_if_union_verdict_or_onset_disagrees(self) -> None:
        instance, schedule = demo.birth_month_example()
        result = demo.frontier_dp.evaluate(instance, frontier_mode="retain_all")
        wrong_turn = replace(result.turns[3], c_union=True)
        wrong_turns = result.turns[:3] + (wrong_turn,) + result.turns[4:]
        for error, bad in (
            ("c_union mismatch at step 4", replace(result, turns=wrong_turns)),
            ("first crossing mismatch", replace(result, tau_c_union=4)),
        ):
            with self.subTest(error=error):
                with (
                    patch.object(demo.frontier_dp, "evaluate", return_value=bad),
                    self.assertRaisesRegex(RuntimeError, error),
                ):
                    demo.checked_runs(instance, closure_by_prefix=schedule)

    def test_cli_displays_complete_unions_and_state_counts(self) -> None:
        # Run outside the project root without relying on PYTHONPATH.
        run = subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", str(ROOT / "demo.py")],
            cwd=ROOT / "tests",
            capture_output=True,
            encoding="utf-8",
            check=True,
        )
        lines = [" ".join(line.split()) for line in run.stdout.splitlines()]
        names = ("POSSIBLE", "CERTAIN-ANY", "C-FIXED", "C-UNION")
        for step, name in enumerate(names, 2):
            self.assertTrue(any(line.startswith(f"{step} {name} ") for line in lines))
        self.assertIn("4 {A} / {D,E} or {B} / {C} {A,B} {C,D,E}", lines)
        self.assertIn("5 {A} / {D,E} {A} {D,E}", lines)
        self.assertIn("retain_all 1 -> 1 (1x) 8 -> 8 (1x) 1,024 -> 1,024 (1x)", lines)
        for mode in ("oracle_future_links", "certified_closure"):
            self.assertIn(f"{mode} 1 -> 1 (1x) 8 -> 4 (2x) 1,024 -> 1 (1,024x)", lines)
        self.assertIn(
            "PASS | All 3 DP modes match exhaustive search on 19 steps", run.stdout
        )


if __name__ == "__main__":
    unittest.main()
