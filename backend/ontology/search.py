"""Generic beam search over a taxonomy, driven by batched Choice judgments.

The chooser is supplied by the caller, so the same traversal works against the
live TypeSafe API, the simulated engine, or a test double. One ``choose_many``
call handles every frontier in a round, which is what makes beam search almost
free in wall-clock terms: sibling questions are evaluated in parallel.
"""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

EPSILON = 1e-9

Tree = Mapping[str, Any]
ChooseMany = Callable[[list[tuple[tuple[str, ...], list[str]]]], Awaitable[list[dict[str, float]]]]


@dataclass
class BeamCandidate:
    path: tuple[str, ...] = ()
    log_sum: float = 0.0
    decisions: int = 0
    probability_product: float = 1.0
    score: float = 1.0
    finished: bool = False

    def extend(self, label: str, probability: float, *, is_decision: bool = True) -> BeamCandidate:
        if not is_decision:
            # A single-option frontier carries no information and must not dilute the
            # length-normalised path score.
            return BeamCandidate(
                path=self.path + (label,),
                log_sum=self.log_sum,
                decisions=self.decisions,
                probability_product=self.probability_product,
                score=self.score,
            )
        probability = max(probability, EPSILON)
        new_decisions = self.decisions + 1
        new_log_sum = self.log_sum + math.log(probability)
        return BeamCandidate(
            path=self.path + (label,),
            log_sum=new_log_sum,
            decisions=new_decisions,
            probability_product=self.probability_product * probability,
            score=math.exp(new_log_sum / new_decisions),
        )


@dataclass
class ChoiceRecord:
    parent_path: tuple[str, ...]
    probabilities: dict[str, float]


@dataclass
class BeamSearchResult:
    beam: list[BeamCandidate] = field(default_factory=list)
    greedy: BeamCandidate = field(default_factory=BeamCandidate)
    records: list[ChoiceRecord] = field(default_factory=list)
    separation_ratio: float = 1.0
    rounds: int = 0
    questions_asked: int = 0
    api_round_trips: int = 0
    retained_paths: list[tuple[str, ...]] = field(default_factory=list)
    pruned_paths: list[tuple[str, ...]] = field(default_factory=list)

    def best(self) -> BeamCandidate:
        return self.beam[0] if self.beam else BeamCandidate()

    def top_paths(self, limit: int = 3) -> list[BeamCandidate]:
        return self.beam[:limit]


def subtree(tree: Tree, path: tuple[str, ...]) -> Tree:
    node: Any = tree
    for label in path:
        if not isinstance(node, Mapping) or label not in node:
            return {}
        node = node[label]
    return node if isinstance(node, Mapping) else {}


def _to_tree(node: Mapping[str, Any] | list[Any]) -> Tree:
    if isinstance(node, Mapping):
        return node
    return {}


async def beam_search(
    tree: Tree,
    choose_many: ChooseMany,
    *,
    beam_width: int = 3,
    max_depth: int = 12,
    seed: list[tuple[tuple[str, ...], float]] | None = None,
) -> BeamSearchResult:
    result = BeamSearchResult()
    if seed:
        # Seeded paths already carry a routing probability and count as one decision,
        # so an upstream Choice is not asked a second time.
        beam: list[BeamCandidate] = []
        for path, probability in seed:
            bounded = max(min(probability, 1.0), EPSILON)
            beam.append(
                BeamCandidate(
                    path=path,
                    log_sum=math.log(bounded),
                    decisions=1,
                    probability_product=bounded,
                    score=bounded,
                )
            )
        beam = sorted(beam, key=lambda candidate: candidate.score, reverse=True)[:beam_width]
        result.retained_paths = [candidate.path for candidate in beam]
    else:
        beam = [BeamCandidate()]
    retained: set[tuple[str, ...]] = {()}

    for _ in range(max_depth):
        expandable = [
            candidate for candidate in beam if subtree(tree, candidate.path)
        ]
        finished = [candidate for candidate in beam if not subtree(tree, candidate.path)]
        if not expandable:
            result.beam = sorted(beam, key=lambda candidate: candidate.score, reverse=True)[:beam_width]
            break

        requests = [
            (candidate.path, list(subtree(tree, candidate.path).keys()))
            for candidate in expandable
        ]
        distributions = await choose_many(requests)
        result.rounds += 1
        result.api_round_trips += 1
        result.questions_asked += sum(1 for _, labels in requests if len(labels) > 1)

        expanded: list[BeamCandidate] = []
        for candidate, distribution in zip(expandable, distributions, strict=True):
            result.records.append(ChoiceRecord(parent_path=candidate.path, probabilities=distribution))
            is_decision = len(distribution) > 1
            for label, probability in distribution.items():
                expanded.append(candidate.extend(label, probability, is_decision=is_decision))

        ranked = sorted(finished + expanded, key=lambda candidate: candidate.score, reverse=True)
        beam = ranked[:beam_width]
        retained = {candidate.path for candidate in beam}
        result.retained_paths = sorted(retained, key=lambda path: (len(path), path))
        result.pruned_paths = [candidate.path for candidate in ranked[beam_width:]]
        result.beam = beam

    result.beam = sorted(beam, key=lambda candidate: candidate.score, reverse=True)[:beam_width]
    top = result.beam[0].score if result.beam else 0.0
    second = result.beam[1].score if len(result.beam) > 1 else 0.0
    result.separation_ratio = top / max(second, EPSILON)
    return result


async def greedy_search(
    tree: Tree,
    choose_many: ChooseMany,
    *,
    max_depth: int = 12,
) -> BeamSearchResult:
    result = BeamSearchResult()
    candidate = BeamCandidate()
    path: tuple[str, ...] = ()

    for _ in range(max_depth):
        labels = list(subtree(tree, path).keys())
        if not labels:
            break
        distributions = await choose_many([(path, labels)])
        result.rounds += 1
        result.api_round_trips += 1
        if len(labels) > 1:
            result.questions_asked += 1
        distribution = distributions[0] if distributions else {}
        result.records.append(ChoiceRecord(parent_path=path, probabilities=distribution))
        label = max(distribution, key=lambda key: distribution[key]) if distribution else None
        if label is None:
            break
        candidate = candidate.extend(label, distribution.get(label, EPSILON))
        path = candidate.path

    result.greedy = candidate
    result.beam = [candidate]
    return result
