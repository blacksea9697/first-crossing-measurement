"""Exhaustive assignment-enumeration oracle.

For each prefix, an episode is at risk in an assignment if it has 1 to K
remaining candidates. When at least one assignment is feasible:

- POSSIBLE: some assignment puts at least one episode at risk.
- CERTAIN-ANY: every assignment puts at least one episode at risk.
- C-FIXED: the same episode is at risk in every assignment.
- C-UNION: for some episode, at most K distinct candidates remain across
  all feasible assignments. At K = 1, they all point to the same candidate.
"""

from __future__ import annotations

from collections.abc import Iterator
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
    c_union: bool = False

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
    tau_c_union: int | None = None


def _feasible_vectors(
    instance: Instance,
    fragments: tuple[Fragment, ...],
) -> Iterator[tuple[frozenset[str], ...]]:
    """Yield one candidate vector per feasible assignment, in episode order."""
    ids = [fragment.fragment_id for fragment in fragments]
    domains = [sorted(fragment.episode_domain) for fragment in fragments]
    must, cannot = instance.active_links(set(ids))
    for assignment in product(*domains):
        episode_of = dict(zip(ids, assignment))
        if any(episode_of[a] != episode_of[b] for a, b in must):
            continue
        if any(episode_of[a] == episode_of[b] for a, b in cannot):
            continue

        candidates = dict(instance.anchors)
        for fragment, episode in zip(fragments, assignment):
            candidates[episode] &= fragment.candidate_assets
            if not candidates[episode]:
                break
        else:
            yield tuple(candidates[episode] for episode in instance.episodes)


def evaluate(instance: Instance) -> OracleResult:
    verdicts: list[PrefixVerdict] = []
    tau_possible: int | None = None
    tau_certain: int | None = None
    tau_certain_episode: int | None = None
    tau_c_union: int | None = None
    tau_inconsistent: int | None = None
    # At t=0 the anchors form the only vector, so all four conditions agree.
    if any(
        identified(instance.anchors[episode], instance.threshold_k)
        for episode in instance.episodes
    ):
        tau_possible = 0
        tau_certain = 0
        tau_certain_episode = 0
        tau_c_union = 0
    for prefix_length in range(1, len(instance.fragments) + 1):
        fragments = instance.fragments[:prefix_length]
        feasible_count = 0
        any_risk = False
        all_risk = True
        stable = [True] * len(instance.episodes)
        # A later link can rule out an earlier assignment. Rebuild each
        # episode's union from just the assignments feasible at this prefix.
        pooled: list[set[str]] = [set() for _ in instance.episodes]
        for vector in _feasible_vectors(instance, fragments):
            feasible_count += 1
            world_risk = False
            for index, candidates in enumerate(vector):
                pooled[index].update(candidates)
                if identified(candidates, instance.threshold_k):
                    world_risk = True
                else:
                    stable[index] = False
            if world_risk:
                any_risk = True
            else:
                all_risk = False
        consistent = feasible_count > 0
        # An empty model is neither SAFE nor ALERT. In particular, universal
        # certainty must not become vacuously true over an empty world set.
        certain = consistent and any_risk and all_risk
        certain_episode = consistent and any(stable)
        c_union = consistent and any(
            identified(frozenset(pool), instance.threshold_k) for pool in pooled
        )
        verdicts.append(
            PrefixVerdict(
                prefix_length=prefix_length,
                feasible_assignment_count=feasible_count,
                consistent=consistent,
                possible=any_risk,
                certain=certain,
                certain_episode=certain_episode,
                c_union=c_union,
            )
        )
        if any_risk and tau_possible is None:
            tau_possible = prefix_length
        if certain and tau_certain is None:
            tau_certain = prefix_length
        if certain_episode and tau_certain_episode is None:
            tau_certain_episode = prefix_length
        if c_union and tau_c_union is None:
            tau_c_union = prefix_length
        if not consistent and tau_inconsistent is None:
            tau_inconsistent = prefix_length
    return OracleResult(
        verdicts=tuple(verdicts),
        tau_possible=tau_possible,
        tau_certain=tau_certain,
        tau_certain_episode=tau_certain_episode,
        tau_inconsistent=tau_inconsistent,
        tau_c_union=tau_c_union,
    )
