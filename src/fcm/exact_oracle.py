"""Exhaustive assignment-enumeration oracle.

Ground truth for small instances: enumerate every assignment of fragments to
episodes in their domains, filter by must/cannot-link feasibility and non-empty
candidate intersections, and compute Possible_t / Certain_t per prefix.

Two certainty notions are reported (they coincide when |episodes| == 1):
- Certain_t (forall-world / exists-episode): every feasible world identifies
  *some* episode — aggregate risk; the identified episode may differ by world.
- Certain-episode_t (exists-episode / forall-world): a *fixed* episode has an
  identifying-size candidate set in every feasible world. This does not by
  itself guarantee the same asset ID across worlds. Implies Certain_t.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from fcm.model import Fragment, Instance, identified


@dataclass(frozen=True, slots=True)
class PrefixVerdict:
    prefix_length: int
    feasible_assignment_count: int
    consistent: bool
    possible: bool
    certain: bool  # forall-world exists-episode
    certain_episode: bool  # exists-episode forall-world (implies certain)

    @property
    def certain_any(self) -> bool:
        """Alias matching the proof notation CERTAIN-ANY."""
        return self.certain

    @property
    def c_fixed(self) -> bool:
        """Alias matching the proof notation C-FIXED."""
        return self.certain_episode

    @property
    def status(self) -> str:
        return "CONSISTENT" if self.consistent else "INCONSISTENT"


@dataclass(frozen=True, slots=True)
class OracleResult:
    verdicts: tuple[PrefixVerdict, ...]
    tau_possible: int | None  # first-ever possible crossing (prefix len; 0 = identified at start)
    tau_certain: int | None
    tau_certain_episode: int | None
    tau_inconsistent: int | None


def _feasible(
    instance: Instance,
    fragments: tuple[Fragment, ...],
    assignment: tuple[str, ...],
) -> bool:
    arrived = {fragment.fragment_id for fragment in fragments}
    episode_of = {
        fragment.fragment_id: episode
        for fragment, episode in zip(fragments, assignment)
    }
    must, cannot = instance.active_links(arrived)
    for left, right in must:
        if episode_of[left] != episode_of[right]:
            return False
    for left, right in cannot:
        if episode_of[left] == episode_of[right]:
            return False
    for episode in instance.episodes:
        candidates = set(instance.anchors[episode])
        for fragment, assigned in zip(fragments, assignment):
            if assigned == episode:
                candidates &= fragment.candidate_assets
        if not candidates:
            return False
    return True


def _episode_risks(
    instance: Instance,
    fragments: tuple[Fragment, ...],
    assignment: tuple[str, ...],
) -> tuple[bool, ...]:
    risks = []
    for episode in instance.episodes:
        candidates = set(instance.anchors[episode])
        for fragment, assigned in zip(fragments, assignment):
            if assigned == episode:
                candidates &= fragment.candidate_assets
        risks.append(identified(frozenset(candidates), instance.threshold_k))
    return tuple(risks)


def evaluate(instance: Instance) -> OracleResult:
    verdicts: list[PrefixVerdict] = []
    tau_possible: int | None = None
    tau_certain: int | None = None
    tau_certain_episode: int | None = None
    tau_inconsistent: int | None = None
    # t=0 semantics: before any fragment, every assignment interpretation
    # shares the anchor sets, so an already-identified anchor means onset 0
    # (for a fixed episode, hence for both certainty notions).
    if any(
        identified(frozenset(instance.anchors[episode]), instance.threshold_k)
        for episode in instance.episodes
    ):
        tau_possible = 0
        tau_certain = 0
        tau_certain_episode = 0
    for prefix_length in range(1, len(instance.fragments) + 1):
        fragments = instance.fragments[:prefix_length]
        domains = [sorted(fragment.episode_domain) for fragment in fragments]
        feasible_count = 0
        any_risk = False
        all_risk = True
        stable = [True] * len(instance.episodes)
        for assignment in product(*domains):
            if not _feasible(instance, fragments, assignment):
                continue
            feasible_count += 1
            risks = _episode_risks(instance, fragments, assignment)
            if any(risks):
                any_risk = True
            else:
                all_risk = False
            for index, risk in enumerate(risks):
                if not risk:
                    stable[index] = False
        consistent = feasible_count > 0
        # An empty model is neither SAFE nor ALERT. In particular, universal
        # certainty must not become vacuously true over an empty world set.
        certain = consistent and any_risk and all_risk
        certain_episode = consistent and any(stable)
        verdicts.append(
            PrefixVerdict(
                prefix_length=prefix_length,
                feasible_assignment_count=feasible_count,
                consistent=consistent,
                possible=any_risk,
                certain=certain,
                certain_episode=certain_episode,
            )
        )
        if any_risk and tau_possible is None:
            tau_possible = prefix_length
        if certain and tau_certain is None:
            tau_certain = prefix_length
        if certain_episode and tau_certain_episode is None:
            tau_certain_episode = prefix_length
        if not consistent and tau_inconsistent is None:
            tau_inconsistent = prefix_length
    return OracleResult(
        verdicts=tuple(verdicts),
        tau_possible=tau_possible,
        tau_certain=tau_certain,
        tau_certain_episode=tau_certain_episode,
        tau_inconsistent=tau_inconsistent,
    )
