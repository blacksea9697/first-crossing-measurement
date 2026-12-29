"""Explore four first crossings and compare DP state counts with enumeration."""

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
E1 = frozenset({"e1"})
E2 = frozenset({"e2"})
ROSTER = {
    "A": ("Seoul", "March"),
    "B": ("Seoul", "July"),
    "C": ("Busan", "March"),
    "D": ("Busan", "July"),
    "E": ("Busan", "July"),
}


def birth_month_example() -> tuple[Instance, dict[int, set[str]]]:
    """The fifth observation reveals the source of the earlier March message."""

    def matches(value: str) -> frozenset[str]:
        return frozenset(person for person, facts in ROSTER.items() if value in facts)

    people = frozenset(ROSTER)
    instance = Instance(
        assets=people,
        episodes=EPISODES,
        anchors=dict.fromkeys(EPISODES, people),
        fragments=(
            Fragment("seoul", 10, matches("Seoul"), E1),
            Fragment("march", 20, matches("March"), BOTH),
            Fragment("busan", 30, matches("Busan"), E2),
            Fragment("july", 40, matches("July"), BOTH),
            # No new attribute. Only the link narrows the set of assignments.
            Fragment("confirm", 50, people, E1),
        ),
        must_links=frozenset({("march", "confirm")}),
    )
    # The example guarantees no further references after each listed step.
    schedule = {
        1: {"seoul"},
        3: {"busan"},
        4: {"july"},
        5: {"march", "confirm"},
    }
    return instance, schedule


def scenario(*fragments: Fragment) -> Instance:
    """Both episodes start with the same candidates and have no pairwise links."""
    return Instance(
        assets=ASSETS,
        episodes=EPISODES,
        anchors=dict.fromkeys(EPISODES, ASSETS),
        fragments=fragments,
        threshold_k=1,
    )


def onsets(
    result: exact_oracle.OracleResult | frontier_dp.DPResult,
) -> tuple[int | None, ...]:
    return (
        result.tau_possible,
        result.tau_certain,
        result.tau_certain_episode,
        result.tau_c_union,
    )


def checked_runs(
    instance: Instance,
    *,
    closure_by_prefix: dict[int, set[str]] | None = None,
) -> tuple[exact_oracle.OracleResult, dict[str, frontier_dp.DPResult]]:
    """Compare every DP prefix and first crossing with exhaustive enumeration."""
    if closure_by_prefix is None:
        if instance.must_links or instance.cannot_links:
            raise ValueError("Linked examples require an explicit closure schedule.")
        closure_by_prefix = {
            i: {fragment.fragment_id}
            for i, fragment in enumerate(instance.fragments, 1)
        }
    reference = exact_oracle.evaluate(instance)
    fields = (
        "prefix_length",
        "consistent",
        "possible",
        "certain_any",
        "c_fixed",
        "c_union",
    )
    runs = {}
    for mode in ("retain_all", "oracle_future_links", "certified_closure"):
        schedule = closure_by_prefix if mode == "certified_closure" else None
        result = frontier_dp.evaluate(
            instance, frontier_mode=mode, closure_by_prefix=schedule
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
        if result.tau_inconsistent != reference.tau_inconsistent:
            raise RuntimeError(f"{mode}: first inconsistency mismatch")
        runs[mode] = result
    return reference, runs


def format_ids(ids: frozenset[str]) -> str:
    return "{" + ",".join(sorted(ids)) + "}"


def show_crossings(instance: Instance, result: frontier_dp.DPResult) -> None:
    """Show the five observations in the two-chat example."""
    print(f"First-Crossing Measurement | Two chats | K = {instance.threshold_k}")
    print("Each fictional chat has one speaker. A single match signals risk.")
    for city in ("Seoul", "Busan"):
        people = [
            f"{person} ({month})"
            for person, (home, month) in ROSTER.items()
            if home == city
        ]
        print(f"  {city}   " + "   ".join(people))

    labels = {
        "seoul": "Lives in Seoul (Chat 1)",
        "march": "Born in March (chat unknown)",
        "busan": "Lives in Busan (Chat 2)",
        "july": "Born in July (chat unknown)",
        "confirm": "March message traced to Chat 1",
    }
    print(f"\nStep  {'Observation':<30}  POSSIBLE  CERTAIN-ANY  C-FIXED  C-UNION")
    for clue, turn in zip(instance.fragments, result.turns, strict=True):
        flags = (turn.possible, turn.certain_any, turn.c_fixed, turn.c_union)
        p, a, f, u = ("yes" if flag else "-" for flag in flags)
        print(
            f"{turn.prefix_length:>4}  {labels[clue.fragment_id]:<30}  "
            f"{p:^8}  {a:^11}  {f:^7}  {u:^7}".rstrip()
        )

    print("\nFirst crossings")
    possible, certain, fixed, union = onsets(result)
    print(f"  {possible}  POSSIBLE     If March belongs to Chat 1, only A fits.")
    print(f"  {certain}  CERTAIN-ANY  Either Chat 1 points to A or Chat 2 points to C.")
    print(f"  {fixed}  C-FIXED      Chat 1 has one match either way, A or B.")
    print(f"  {union}  C-UNION      Only A remains for Chat 1 across all assignments.")


def show_candidates(instance: Instance) -> None:
    """Show how confirming the source changes the two chats' candidate sets."""
    # The DP can stop pooling after K is exceeded. Enumerate the two small
    # prefixes separately to display every candidate, including those above K.
    print("\nStep  Candidate sets (Chat 1 / Chat 2)       Chat 1 union   Chat 2 union")
    for step in (4, 5):
        observed = instance.fragments[:step]
        vectors = list(exact_oracle._feasible_vectors(instance, observed))
        pairs = " or ".join(f"{format_ids(a)} / {format_ids(b)}" for a, b in vectors)
        left, right = (frozenset().union(*column) for column in zip(*vectors))
        print(f"{step:>4}  {pairs:<37}  {format_ids(left):<13}  {format_ids(right)}")
    print("Step 5 reveals the source of the March message. No new attribute is added.")


def compression(result: frontier_dp.DPResult) -> str:
    last = result.turns[-1]
    counts = f"{last.history_count:,} -> {last.dp_state_count:,}"
    return f"{counts} ({result.final_compression_ratio:,g}x)"


def main() -> None:
    birth, schedule = birth_month_example()
    reference, birth_runs = checked_runs(birth, closure_by_prefix=schedule)
    # Assigning both initial clues to one episode narrows it to B.
    clues = scenario(
        Fragment("f1", 10, frozenset({"A", "B"}), BOTH),
        Fragment("f2", 20, frozenset({"B", "C"}), BOTH),
        Fragment("f3", 30, frozenset({"B"}), BOTH),
        Fragment("f4", 40, frozenset({"B"}), E1),
    )
    # A deliberately symmetric example isolates the effect of state merging.
    symmetric = scenario(
        *(Fragment(f"f{i}", i * 10, ASSETS, BOTH) for i in range(1, 11))
    )
    four, four_runs = checked_runs(clues)
    ten, ten_runs = checked_runs(symmetric)
    show_crossings(birth, birth_runs["certified_closure"])
    show_candidates(birth)

    print("\nState compression | Final histories -> DP states (count ratio)")
    print("Histories merge when candidates and all still-relevant assignments agree.")
    print("In the 4-clue case, five histories leave only B in both chats.")
    print("Each of the 10 neutral clues fits either chat and leaves all candidates.")
    print(f"{'Mode':<23}{'Birth months':<16}{'4 clues':<16}10 neutral clues")
    for mode, result in birth_runs.items():
        print(
            f"{mode:<23}{compression(result):<16}{compression(four_runs[mode]):<16}"
            f"{compression(ten_runs[mode])}"
        )
    steps = sum(len(case.verdicts) for case in (reference, four, ten))
    print(
        f"\nPASS | All {len(birth_runs)} DP modes match exhaustive search "
        f"on {steps} steps and all onsets."
    )


if __name__ == "__main__":
    main()
