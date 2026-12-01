"""Scoring how many values each side holds, whatever they say.

Written against sciencebeam-judge's `ScoringType` interface. The values are not compared,
so every method requested scores the same.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from sciencebeam_judge.evaluation.scoring_types.scoring_type import ScoringType

COUNT_SCORING_TYPE_NAME = "count"
COUNT_EXACT_SCORING_TYPE_NAME = "count_exact"


def _count(values: Union[str, Sequence[str], None]) -> int:
    if not values:
        return 0
    if isinstance(values, str):
        return 1
    return len(values)


def count_match_score(expected_count: int, actual_count: int) -> Dict[str, Any]:
    """The smaller count matched, the excess predicted wrongly, the shortfall missed."""
    return {
        "true_positive": min(expected_count, actual_count),
        "false_positive": max(actual_count - expected_count, 0),
        "false_negative": max(expected_count - actual_count, 0),
        "true_negative": 0,
    }


def count_exact_match_score(expected_count: int, actual_count: int) -> Dict[str, Any]:
    """One document, right if the counts agree; its F1 across documents is the share that
    agree."""
    agrees = expected_count == actual_count
    return {
        "true_positive": 1 if agrees else 0,
        "false_positive": 0 if agrees else 1,
        "false_negative": 0 if agrees else 1,
        "true_negative": 0,
    }


MatchScoreFn = Callable[[int, int], Dict[str, Any]]


class CountScoringType(ScoringType):
    def __init__(self, match_score_fn: MatchScoreFn):
        self._match_score_fn = match_score_fn

    def score(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        expected: Sequence[str],
        actual: Sequence[str],
        include_values: bool = False,
        measures: Optional[List[str]] = None,
        convert_to_lower: bool = False,
    ) -> Dict[str, Any]:
        match_score = self._match_score_fn(_count(expected), _count(actual))
        return {method: dict(match_score) for method in measures or []}


COUNT_SCORING_TYPE = CountScoringType(count_match_score)
COUNT_EXACT_SCORING_TYPE = CountScoringType(count_exact_match_score)
