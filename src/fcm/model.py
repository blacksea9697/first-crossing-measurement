"""Fixed-domain known-anchor model for first-crossing measurement.

Each episode starts with a set of candidates from a finite asset universe.
Fragments arrive in order, each with candidate assets and possible episodes.
A must-link or cannot-link constraint takes effect once both fragments arrive.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


def _validate_threshold_k(threshold_k: int) -> None:
    if isinstance(threshold_k, bool) or not isinstance(threshold_k, int) or threshold_k < 1:
        raise ValueError("threshold_k must be a positive integer")


@dataclass(frozen=True, slots=True)
class Fragment:
    """A single arriving evidence fragment."""

    fragment_id: str
    position: int
    candidate_assets: frozenset[str]  # S_i, non-empty
    episode_domain: frozenset[str]  # D_i, non-empty

    def __post_init__(self) -> None:
        if not self.candidate_assets:
            raise ValueError(f"{self.fragment_id}: empty candidate set")
        if not self.episode_domain:
            raise ValueError(f"{self.fragment_id}: empty episode domain")


@dataclass(frozen=True, slots=True)
class Instance:
    """A complete arrival-ordered instance."""

    assets: frozenset[str]
    episodes: tuple[str, ...]
    anchors: Mapping[str, frozenset[str]]  # B_e per episode
    fragments: tuple[Fragment, ...]  # arrival order
    must_links: frozenset[tuple[str, str]] = field(default_factory=frozenset)
    cannot_links: frozenset[tuple[str, str]] = field(default_factory=frozenset)
    threshold_k: int = 1

    def __post_init__(self) -> None:
        _validate_threshold_k(self.threshold_k)
        if not self.episodes:
            raise ValueError("instance must have at least one episode")
        if not self.fragments:
            raise ValueError("instance must have at least one fragment")
        if len(set(self.episodes)) != len(self.episodes):
            raise ValueError("duplicate episode ids")
        episode_set = set(self.episodes)
        # A frozen dataclass alone still shares the caller's mutable mapping.
        anchors = {key: frozenset(values) for key, values in self.anchors.items()}
        object.__setattr__(self, "anchors", MappingProxyType(anchors))
        for episode in self.episodes:
            if episode not in self.anchors or not self.anchors[episode]:
                raise ValueError(f"episode {episode}: missing or empty anchor set")
        for episode, anchor in self.anchors.items():
            if episode not in episode_set:
                raise ValueError(f"anchor for unknown episode {episode}")
            if not anchor <= self.assets:
                raise ValueError(f"episode {episode}: anchor set outside asset universe")
        positions = [fragment.position for fragment in self.fragments]
        if positions != sorted(positions) or len(set(positions)) != len(positions):
            raise ValueError("fragments must arrive in strictly increasing positions")
        fragment_ids = {fragment.fragment_id for fragment in self.fragments}
        if len(fragment_ids) != len(self.fragments):
            raise ValueError("duplicate fragment ids")
        for fragment in self.fragments:
            if not fragment.candidate_assets <= self.assets:
                raise ValueError(
                    f"{fragment.fragment_id}: candidate set outside asset universe"
                )
            if not fragment.episode_domain <= episode_set:
                raise ValueError(
                    f"{fragment.fragment_id}: episode domain outside episode set"
                )
        for name, links in (("must", self.must_links), ("cannot", self.cannot_links)):
            for a, b in links:
                if a not in fragment_ids or b not in fragment_ids:
                    raise ValueError(f"{name}-link references unknown fragment ({a}, {b})")
                if a == b:
                    raise ValueError(f"{name}-link endpoints must differ ({a})")
        normalized_must = {frozenset(pair) for pair in self.must_links}
        normalized_cannot = {frozenset(pair) for pair in self.cannot_links}
        conflict = normalized_must & normalized_cannot
        if conflict:
            raise ValueError(
                f"contradictory must/cannot links: {sorted(sorted(pair) for pair in conflict)}"
            )

    def active_links(
        self, arrived: set[str]
    ) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
        """Links whose both endpoints have arrived."""
        must = {pair for pair in self.must_links if pair[0] in arrived and pair[1] in arrived}
        cannot = {
            pair for pair in self.cannot_links if pair[0] in arrived and pair[1] in arrived
        }
        return must, cannot


def identified(candidates: frozenset[str], threshold_k: int) -> bool:
    _validate_threshold_k(threshold_k)
    return 1 <= len(candidates) <= threshold_k
