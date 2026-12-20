"""Run two synthetic first-crossing examples with `python demo.py` (Python 3.10+)."""

from __future__ import annotations

import sys
from pathlib import Path

# Resolve the local package even when the script is run from another directory.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from fcm import exact_oracle, frontier_dp
from fcm.model import Fragment, Instance


ASSETS = frozenset({"A", "B", "C"})
EPISODES = ("e1", "e2")
BOTH = frozenset(EPISODES)


def scenario(*fragments: Fragment) -> Instance:
    """Both episodes start with the same candidates and have no pairwise links."""
    return Instance(
        assets=ASSETS,
        episodes=EPISODES,
        anchors=dict.fromkeys(EPISODES, ASSETS),
        fragments=fragments,
        threshold_k=1,
    )


def onsets(result: exact_oracle.OracleResult | frontier_dp.DPResult) -> tuple:
    return (
        result.tau_possible,
        result.tau_certain,
        result.tau_certain_episode,
        result.tau_inconsistent,
    )


def checked_runs(
    instance: Instance,
) -> tuple[exact_oracle.OracleResult, dict[str, frontier_dp.DPResult]]:
    """Compare every DP prefix and first crossing with exhaustive enumeration."""
    # These synthetic examples guarantee no later links. Each fragment can
    # therefore close immediately after its own turn, counted from one.
    if instance.must_links or instance.cannot_links:
        raise ValueError("The immediate closure example requires a link-free input.")
    reference = exact_oracle.evaluate(instance)
    schedule = {i: {f.fragment_id} for i, f in enumerate(instance.fragments, 1)}
    fields = ("prefix_length", "consistent", "possible", "certain_any", "c_fixed")
    runs = {}
    for mode in ("retain_all", "oracle_future_links", "certified_closure"):
        result = frontier_dp.evaluate(
            instance,
            frontier_mode=mode,
            closure_by_prefix=schedule if mode == "certified_closure" else None,
        )
        for expected, actual in zip(reference.verdicts, result.turns, strict=True):
            step = expected.prefix_length
            if actual.history_count != expected.feasible_assignment_count:
                raise RuntimeError(f"{mode}: history mismatch at step {step}")
            for field in fields:
                if getattr(actual, field) != getattr(expected, field):
                    raise RuntimeError(f"{mode}: {field} mismatch at step {step}")
        if onsets(result) != onsets(reference):
            raise RuntimeError(f"{mode}: first crossing mismatch")
        runs[mode] = result
    return reference, runs


def show_crossings(
    instance: Instance, reference: exact_oracle.OracleResult, dp: frontier_dp.DPResult
) -> None:
    print("First-Crossing Measurement | Synthetic clues | K = 1")
    print("Both e1 and e2 start with {A,B,C}. One remaining candidate means risk.")
    print("Histories = feasible assignments. States = certified_closure DP states.\n")
    print(
        "Step  Candidates  Episode  POSSIBLE  CERTAIN-ANY  C-FIXED  Histories  States"
    )
    rows = zip(instance.fragments, reference.verdicts, dp.turns, strict=True)
    for clue, ref, turn in rows:
        candidates = "{" + ",".join(sorted(clue.candidate_assets)) + "}"
        domain = "/".join(sorted(clue.episode_domain))
        risks = (ref.possible, ref.certain_any, ref.c_fixed)
        flags = ["yes" if risk else "-" for risk in risks]
        print(
            f"{ref.prefix_length:>4}  {candidates:<10}  {domain:<7}  "
            f"{flags[0]:^8}  {flags[1]:^11}  {flags[2]:^7}  "
            f"{ref.feasible_assignment_count:>9,}  {turn.dp_state_count:>6,}"
        )
    print("\nFirst step at which each condition holds")
    possible, certain, fixed, _ = onsets(reference)
    print(f"  POSSIBLE     {possible}   Some assignment puts an episode at risk.")
    print(f"  CERTAIN-ANY  {certain}   Every assignment puts some episode at risk.")
    print(f"  C-FIXED      {fixed}   One fixed episode is at risk in every assignment.")


def compression(result: frontier_dp.DPResult) -> str:
    last = result.turns[-1]
    counts = f"{last.history_count:,} -> {last.dp_state_count:,}"
    return f"{counts} ({result.final_compression_ratio:,g}x)"


def main() -> None:
    # Assigning both initial clues to one episode narrows it to B.
    clues = scenario(
        Fragment("f1", 10, frozenset({"A", "B"}), BOTH),
        Fragment("f2", 20, frozenset({"B", "C"}), BOTH),
        Fragment("f3", 30, frozenset({"B"}), BOTH),
        Fragment("f4", 40, frozenset({"B"}), frozenset({"e1"})),
    )
    # A deliberately symmetric example isolates the effect of state merging.
    symmetric = scenario(
        *(Fragment(f"f{i}", i * 10, ASSETS, BOTH) for i in range(1, 11))
    )
    reference, runs = checked_runs(clues)
    other, repeated = checked_runs(symmetric)
    show_crossings(clues, reference, runs["certified_closure"])

    print("\nFinal histories -> DP states (count ratio)")
    print("The 10 symmetric clues allow both episodes and keep all candidates.")
    print(f"{'Mode':<23}{'4 clues':<22}10 symmetric clues")
    for mode, result in runs.items():
        print(f"{mode:<23}{compression(result):<22}{compression(repeated[mode])}")
    print("\nretain_all keeps every assignment. oracle_future_links looks ahead.")
    print("Both examples guarantee no later links, so each clue can close at once.")
    print("Ratios compare counts only. Runtime and memory use are unmeasured.")
    steps = len(reference.verdicts) + len(other.verdicts)
    print(f"\nPASS | {len(runs)} modes match enumeration for {steps} steps and onsets.")


if __name__ == "__main__":
    main()
