"""Bounded-frontier incremental exact DP.

A state consists of the retained assignments and the candidate sets for each
episode. Merging identical states preserves the number of feasible histories.
For C-UNION, at least one episode must have at most K distinct candidates
across all feasible states. Repeated histories contribute the same IDs.

The evaluator receives the full instance and indexes all links up front.
Only links with both endpoints present constrain the current verdict.
The three modes differ in when they may discard assignments:

- ``oracle_future_links`` (default) uses future links and arrival positions to
  retain only fragments with an unarrived partner. This is an offline baseline.
- ``retain_all`` keeps every assignment. Its decisions depend only on the
  observed prefix, and the state count may grow like the full history count.
- ``certified_closure`` drops assignments only with an explicit guarantee
  that no later link will refer to them. Exactness requires valid guarantees.
  A timeout or sliding window alone cannot provide that guarantee.

Notation: `global_candidate_vector_count` is N_t, the number of distinct full
candidate vectors (C_1,...,C_m) across live feasible states.
`reachable_episode_candidate_sets` is max_e of distinct C_e values projected
from those states. This count gives a lower bound on the number of candidate
sets needed to cover the stream. Full per-episode closures are computed by
`episode_closure_sizes` for a single (possibly sliced) instance. Its final
must-link components do not bound earlier prefixes. Use
`stream_episode_closure_sizes` for a conservative bound across every prefix.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from math import inf
from time import perf_counter_ns
from typing import Literal

from fcm.model import Instance, identified

StateKey = tuple[
    frozenset[tuple[str, str]],  # frontier assignment {(fragment_id, episode)}
    tuple[frozenset[str], ...],  # candidate vector per episode (instance order)
]

FrontierMode = Literal[
    "oracle_future_links",
    "retain_all",
    "certified_closure",
]


class FrontierContractError(ValueError):
    """A closure certificate violates the no-future-reference contract."""


class FrontierStateSpaceLimit(RuntimeError):
    """The next exact frontier exceeded an explicit experiment budget."""

    def __init__(
        self,
        *,
        prefix_length: int,
        observed_states: int,
        max_states: int,
        completed_turns: tuple[TurnMetrics, ...],
    ) -> None:
        self.prefix_length = prefix_length
        self.observed_states = observed_states
        self.max_states = max_states
        self.completed_turns = completed_turns
        super().__init__(
            f"frontier exceeded {max_states} states at prefix "
            f"{prefix_length} (observed at least {observed_states})"
        )


@dataclass(frozen=True, slots=True)
class TurnMetrics:
    prefix_length: int
    frontier_size: int  # Retained assignments per state in this mode, or 0 if infeasible.
    dp_state_count: int
    global_candidate_vector_count: int  # N_t: reachable full candidate vectors
    reachable_episode_candidate_sets: int  # max_e distinct C_e over reachable states (<= closure λ_e)
    history_count: int  # feasible assignment histories represented
    consistent: bool
    possible: bool
    certain: bool  # forall-world exists-episode (aggregate risk)
    # A fixed episode is identifying-size in every world; asset IDs may differ.
    certain_episode: bool  # exists-episode forall-world; implies certain
    transition_ns: int  # state expansion + merge
    verdict_ns: int  # evaluation of all four risk conditions
    telemetry_ns: int  # metric collection (not part of the algorithm)
    update_ns: int  # end-to-end decision latency = transition + verdict
    total_ns: int  # transition + verdict + telemetry
    c_union: bool = False

    @property
    def certain_any(self) -> bool:
        return self.certain

    @property
    def c_fixed(self) -> bool:
        return self.certain_episode

    @property
    def status(self) -> str:
        return "CONSISTENT" if self.consistent else "INCONSISTENT"


@dataclass(frozen=True, slots=True)
class DPResult:
    frontier_mode: FrontierMode
    turns: tuple[TurnMetrics, ...]
    tau_possible: int | None
    tau_certain: int | None
    tau_certain_episode: int | None
    tau_inconsistent: int | None
    tau_c_union: int | None = None

    @property
    def p_max(self) -> int:
        return max(turn.frontier_size for turn in self.turns)

    @property
    def max_dp_states(self) -> int:
        return max(turn.dp_state_count for turn in self.turns)

    @property
    def max_reachable_candidate_vectors(self) -> int:
        """Max over turns of N_t, the reachable full candidate-vector count."""
        return max(turn.global_candidate_vector_count for turn in self.turns)

    @property
    def max_reachable_episode_candidate_sets(self) -> int:
        """Max over turns of max_e distinct reachable C_e.

        Lower-bound proxy for a closure covering every prefix; use
        `stream_episode_closure_sizes`. Final component closures can be smaller.
        """
        return max(turn.reachable_episode_candidate_sets for turn in self.turns)

    @property
    def final_compression_ratio(self) -> float | None:
        """Return histories per final state, or None if no state is feasible.

        A ratio beyond the float range is reported as positive infinity.
        The integer history and state counts on the last turn remain exact.
        """
        last = self.turns[-1]
        if last.dp_state_count == 0:
            return None
        try:
            return last.history_count / last.dp_state_count
        except OverflowError:
            return inf


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _link_partners(instance: Instance) -> dict[str, set[str]]:
    partners: dict[str, set[str]] = {}
    for left, right in list(instance.must_links) + list(instance.cannot_links):
        partners.setdefault(left, set()).add(right)
        partners.setdefault(right, set()).add(left)
    return partners


def _risk(vector: tuple[frozenset[str], ...], threshold_k: int) -> bool:
    return any(identified(candidates, threshold_k) for candidates in vector)


def episode_closure_sizes(instance: Instance) -> dict[str, int]:
    """Return final-component λ_e = |L_e| for every episode.

    L_e is the full intersection closure: all non-empty sets
    B_e ∩ ∩_{v in Y} R_v over subsets Y of must-link components v with
    e in D_v, where R_v is the intersection of the component's supports.
    Cannot-links are ignored. This bounds sets at this instance's final prefix,
    not every earlier prefix before its must-link components have arrived.
    """
    # Must-link contraction (union-find over fragments).
    parent = {fragment.fragment_id: fragment.fragment_id for fragment in instance.fragments}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for left, right in instance.must_links:
        parent[find(left)] = find(right)

    components: dict[str, dict] = {}
    for fragment in instance.fragments:
        root = find(fragment.fragment_id)
        entry = components.setdefault(
            root, {"domain": set(instance.episodes), "support": set(instance.assets)}
        )
        entry["domain"] &= fragment.episode_domain
        entry["support"] &= fragment.candidate_assets

    sizes: dict[str, int] = {}
    for episode in instance.episodes:
        closure: set[frozenset[str]] = {frozenset(instance.anchors[episode])}
        for entry in components.values():
            if episode not in entry["domain"]:
                continue
            support = frozenset(entry["support"])
            additions = set()
            for existing in closure:
                merged = existing & support
                if merged:
                    additions.add(merged)
            closure |= additions
        sizes[episode] = len(closure)
    return sizes


def max_episode_closure_lambda(instance: Instance) -> int:
    """Return final-component λ = max_e λ_e; not an all-prefix bound."""
    return max(episode_closure_sizes(instance).values())


def stream_episode_closure_sizes(instance: Instance) -> dict[str, int]:
    """Conservative all-prefix closure, ignoring future component contraction.

    Every prefix candidate is an anchor intersected with a subset of eligible
    fragment supports. Enumerating their nonempty closure therefore bounds all
    prefix projections, regardless of when must/cannot links become active.
    This offline diagnostic may itself be exponential; it is not used to decide
    frontier membership or risk during online evaluation.
    """
    sizes = {}
    for episode in instance.episodes:
        closure = {frozenset(instance.anchors[episode])}
        for fragment in instance.fragments:
            if episode not in fragment.episode_domain:
                continue
            closure |= {merged for current in closure
                        if (merged := current & fragment.candidate_assets)}
        sizes[episode] = len(closure)
    return sizes


def evaluate(
    instance: Instance,
    *,
    frontier_mode: FrontierMode = "oracle_future_links",
    closure_by_prefix: Mapping[int, Collection[str]] | None = None,
    max_states: int | None = None,
    on_turn: Callable[[TurnMetrics], None] | None = None,
) -> DPResult:
    """Evaluate an ordered instance using the selected retention policy.

    The default uses future links for offline comparisons. In certified_closure,
    each key is a one-based arrival count. Its fragments close after that turn's
    links are applied. A later reference raises FrontierContractError.
    Set max_states to a positive integer to bound the states in each turn.
    """
    if frontier_mode not in (
        "oracle_future_links",
        "retain_all",
        "certified_closure",
    ):
        raise ValueError(f"unsupported frontier mode: {frontier_mode}")
    if frontier_mode != "certified_closure" and closure_by_prefix is not None:
        raise ValueError(
            "closure_by_prefix is only valid with certified_closure mode"
        )
    if frontier_mode == "certified_closure" and closure_by_prefix is None:
        raise ValueError("certified_closure mode requires closure_by_prefix")
    if max_states is not None and not _is_positive_int(max_states):
        raise ValueError("max_states must be a positive integer")

    episode_index = {episode: i for i, episode in enumerate(instance.episodes)}
    partners = _link_partners(instance)
    arrival_pos = {fragment.fragment_id: fragment.position for fragment in instance.fragments}
    arrival_prefix = {
        fragment.fragment_id: index
        for index, fragment in enumerate(instance.fragments, start=1)
    }
    must_pairs = {frozenset(pair) for pair in instance.must_links}
    cannot_pairs = {frozenset(pair) for pair in instance.cannot_links}

    closure_schedule: dict[int, set[str]] = {}
    closed_at: dict[str, int] = {}
    if closure_by_prefix is not None:
        for prefix, fragment_ids in closure_by_prefix.items():
            if not _is_positive_int(prefix) or prefix > len(instance.fragments):
                raise FrontierContractError(f"invalid closure prefix: {prefix}")
            for fragment_id in fragment_ids:
                if fragment_id not in arrival_prefix:
                    raise FrontierContractError(
                        f"closure references unknown fragment: {fragment_id}"
                    )
                if arrival_prefix[fragment_id] > prefix:
                    raise FrontierContractError(
                        f"fragment {fragment_id} closed before arrival"
                    )
                if fragment_id in closed_at:
                    raise FrontierContractError(
                        f"fragment {fragment_id} closed more than once"
                    )
                closed_at[fragment_id] = prefix
                closure_schedule.setdefault(prefix, set()).add(fragment_id)

    initial_vector = tuple(
        frozenset(instance.anchors[episode]) for episode in instance.episodes
    )
    states: dict[StateKey, int] = {(frozenset(), initial_vector): 1}

    turns: list[TurnMetrics] = []
    tau_possible: int | None = None
    tau_certain: int | None = None
    tau_certain_episode: int | None = None
    tau_c_union: int | None = None
    tau_inconsistent: int | None = None
    # At t=0 the anchors form the only vector, so all four conditions agree.
    if _risk(initial_vector, instance.threshold_k):
        tau_possible = 0
        tau_certain = 0
        tau_certain_episode = 0
        tau_c_union = 0
    arrived: set[str] = set()
    closed: set[str] = set()

    for prefix_length, fragment in enumerate(instance.fragments, start=1):
        started = perf_counter_ns()
        arrived.add(fragment.fragment_id)
        if frontier_mode == "certified_closure":
            late_references = partners.get(fragment.fragment_id, set()) & closed
            if late_references:
                referenced = ", ".join(sorted(late_references))
                raise FrontierContractError(
                    f"fragment {fragment.fragment_id} references already-closed "
                    f"fragment(s): {referenced}"
                )
        # Links activating now all involve the new fragment.
        active_must = {
            other
            for other in partners.get(fragment.fragment_id, set())
            if other in arrived
            and frozenset((fragment.fragment_id, other)) in must_pairs
        }
        active_cannot = {
            other
            for other in partners.get(fragment.fragment_id, set())
            if other in arrived
            and frozenset((fragment.fragment_id, other)) in cannot_pairs
        }
        # After applying this turn's links, keep assignments according to the
        # selected mode. Only oracle_future_links looks ahead to drop them.
        current_position = fragment.position
        closed_after_turn = closed | closure_schedule.get(prefix_length, set())

        def in_frontier(
            fragment_id: str,
            _current_position: int = current_position,
            _closed_after_turn: frozenset[str] = frozenset(closed_after_turn),
        ) -> bool:
            if frontier_mode == "retain_all":
                return True
            if frontier_mode == "certified_closure":
                return fragment_id not in _closed_after_turn
            return any(
                arrival_pos[other] > _current_position
                for other in partners.get(fragment_id, set())
            )

        next_states: dict[StateKey, int] = {}
        for (frontier, vector), count in states.items():
            frontier_map = dict(frontier)
            for episode in sorted(fragment.episode_domain):
                if any(frontier_map.get(other) != episode for other in active_must):
                    continue
                if any(frontier_map.get(other) == episode for other in active_cannot):
                    continue
                index = episode_index[episode]
                merged = vector[index] & fragment.candidate_assets
                if not merged:
                    continue
                new_vector = vector[:index] + (merged,) + vector[index + 1 :]
                new_frontier = frozenset(
                    (fragment_id, assigned)
                    for fragment_id, assigned in list(frontier_map.items())
                    + [(fragment.fragment_id, episode)]
                    if in_frontier(fragment_id)
                )
                key = (new_frontier, new_vector)
                next_states[key] = next_states.get(key, 0) + count
                if max_states is not None and len(next_states) > max_states:
                    raise FrontierStateSpaceLimit(
                        prefix_length=prefix_length,
                        observed_states=len(next_states),
                        max_states=max_states,
                        completed_turns=tuple(turns),
                    )
        states = next_states
        transition_ns = perf_counter_ns() - started

        verdict_started = perf_counter_ns()
        episode_count = len(instance.episodes)
        consistent = bool(states)
        possible = False
        all_risk = consistent
        stable = [True] * episode_count
        # Later links can eliminate states, so rebuild the unions at each prefix.
        pooled: list[set[str]] = [set() for _ in instance.episodes]
        for _, vector in states:
            world_risk = False
            for index, candidates in enumerate(vector):
                if identified(candidates, instance.threshold_k):
                    world_risk = True
                    # Once an episode fails C-FIXED or its union exceeds K,
                    # more states cannot restore C-UNION at this prefix.
                    if stable[index] and len(pooled[index]) <= instance.threshold_k:
                        pooled[index].update(candidates)
                else:
                    stable[index] = False
            if world_risk:
                possible = True
            else:
                all_risk = False
        certain = consistent and possible and all_risk
        certain_episode = consistent and any(stable)
        c_union = consistent and any(
            fixed and identified(frozenset(pool), instance.threshold_k)
            for fixed, pool in zip(stable, pooled)
        )
        verdict_ns = perf_counter_ns() - verdict_started

        telemetry_started = perf_counter_ns()
        vectors = {vector for (_, vector) in states}
        per_episode_max = (
            max(
                len({vector[i] for vector in vectors})
                for i in range(len(instance.episodes))
            )
            if vectors
            else 0
        )
        frontier_sizes = {len(frontier) for (frontier, _) in states}
        telemetry_ns = perf_counter_ns() - telemetry_started

        turns.append(
            TurnMetrics(
                prefix_length=prefix_length,
                frontier_size=max(frontier_sizes, default=0),
                dp_state_count=len(states),
                global_candidate_vector_count=len(vectors),
                reachable_episode_candidate_sets=per_episode_max,
                history_count=sum(states.values()),
                consistent=consistent,
                possible=possible,
                certain=certain,
                certain_episode=certain_episode,
                c_union=c_union,
                transition_ns=transition_ns,
                verdict_ns=verdict_ns,
                telemetry_ns=telemetry_ns,
                update_ns=transition_ns + verdict_ns,
                total_ns=transition_ns + verdict_ns + telemetry_ns,
            )
        )
        if possible and tau_possible is None:
            tau_possible = prefix_length
        if certain and tau_certain is None:
            tau_certain = prefix_length
        if certain_episode and tau_certain_episode is None:
            tau_certain_episode = prefix_length
        if c_union and tau_c_union is None:
            tau_c_union = prefix_length
        if not consistent and tau_inconsistent is None:
            tau_inconsistent = prefix_length
        if on_turn is not None:
            on_turn(turns[-1])
        closed = closed_after_turn

    return DPResult(
        frontier_mode=frontier_mode,
        turns=tuple(turns),
        tau_possible=tau_possible,
        tau_certain=tau_certain,
        tau_certain_episode=tau_certain_episode,
        tau_inconsistent=tau_inconsistent,
        tau_c_union=tau_c_union,
    )
