"""Scoring a field of each item, such as a reference's first page, through a one-to-one
pairing of the items by another field, such as the reference's text."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from sciencebeam_judge.evaluation.document_scoring import DocumentScoringProps
from sciencebeam_judge.evaluation.normalization import normalize_whitespace
from sciencebeam_judge.evaluation.scoring_methods.scoring_methods import (
    get_scoring_method,
    levenshtein_score,
)
from sciencebeam_judge.evaluation.scoring_types.scoring_type import ScoringType
from sciencebeam_judge.evaluation.scoring_types.scoring_types import resolve_scoring_type

PAIRING_METHOD = "edit_sim"

# Counts to add up across pairs, rather than take from the last of them. `score` is
# averaged instead, and the booleans are true where any pair is true.
SUMMED_KEYS = (
    "true_positive", "true_negative", "false_positive", "false_negative",
    "binary_expected", "binary_actual", "sim_sum", "expected_count", "predicted_count",
)


def combine_pair_scores(pair_scores: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """One score per pair, added up, so a document of three pairs is three observations."""
    combined: Dict[str, Any] = {}
    for key in SUMMED_KEYS:
        values = [score[key] for score in pair_scores if key in score]
        if values:
            combined[key] = sum(values)
    for key in ("expected_something", "actual_something"):
        values = [score[key] for score in pair_scores if key in score]
        if values:
            combined[key] = any(values)
    scores = [score["score"] for score in pair_scores if "score" in score]
    if scores:
        combined["score"] = sum(scores) / len(scores)
    return combined


def _comparable_texts(texts: Sequence[str]) -> List[str]:
    preprocess = get_scoring_method(PAIRING_METHOD).preprocessing_fn
    return [preprocess(normalize_whitespace(text)) for text in texts]


def similarity_matrix(
    expected_texts: Sequence[str], actual_texts: Sequence[str]
) -> np.ndarray:
    """The `edit_sim` of every expected text against every actual one."""
    expected_comparable = _comparable_texts(expected_texts)
    actual_comparable = _comparable_texts(actual_texts)
    return np.array(
        [[levenshtein_score(e, a) for a in actual_comparable] for e in expected_comparable],
        dtype=float,
    ).reshape(len(expected_texts), len(actual_texts))


def pair_one_to_one(
    expected_texts: Sequence[str], actual_texts: Sequence[str]
) -> Dict[int, int]:
    """Each expected index's actual partner, maximising the total similarity."""
    if not expected_texts or not actual_texts:
        return {}
    rows, cols = linear_sum_assignment(
        similarity_matrix(expected_texts, actual_texts), maximize=True
    )
    return {int(row): int(col) for row, col in zip(rows, cols)}


def _as_values(value: Any) -> List[str]:
    if isinstance(value, dict) and "items" in value:
        return [item for item in value["items"] if item.strip()]
    return [value] if value and value.strip() else []


def _value_counts(expected: Sequence[Any], actual: Sequence[Any]) -> Dict[str, int]:
    """How many items give a value on each side, so a document whose gold gives none
    reads as recording nothing rather than as all wrong."""
    return {
        "expected_count": sum(1 for value in expected if _as_values(value)),
        "predicted_count": sum(1 for value in actual if _as_values(value)),
    }


def _iter_pair_scores(
    expected: Sequence[Any],
    actual: Sequence[Any],
    pairing: Mapping[int, int],
    score_fn: Callable[[List[str], List[str]], Dict[str, Dict[str, Any]]],
) -> Iterator[Dict[str, Dict[str, Any]]]:
    if not any(_as_values(value) for value in expected):
        return
    for index, expected_value in enumerate(expected):
        expected_values = _as_values(expected_value)
        if not expected_values:
            continue
        partner = pairing.get(index)
        yield score_fn(expected_values, _as_values(actual[partner]) if partner is not None else [])
    paired = set(pairing.values())
    for index, actual_value in enumerate(actual):
        actual_values = _as_values(actual_value)
        if index not in paired and actual_values:
            yield score_fn([], actual_values)


def score_paired_values(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    expected: Sequence[Any],
    actual: Sequence[Any],
    pairing: Mapping[int, int],
    scoring_type: ScoringType,
    measures: Optional[List[str]] = None,
    include_values: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """The scores of each gold value against its partner's, and of each value of a predicted
    item without a partner as wrong, added up per method. Nothing where no gold item has a
    value: the gold then cannot say what is wrong."""
    def score_fn(expected_values: List[str], actual_values: List[str]):
        return scoring_type.score(
            expected_values, actual_values, include_values=include_values, measures=measures
        )

    pair_scores_by_method: Dict[str, List[Dict[str, Any]]] = {}
    for pair_scores in _iter_pair_scores(expected, actual, pairing, score_fn):
        for method, score in pair_scores.items():
            pair_scores_by_method.setdefault(method, []).append(score)
    if pair_scores_by_method:
        scores = {
            method: combine_pair_scores(pair_scores)
            for method, pair_scores in pair_scores_by_method.items()
        }
    else:
        # A document with nothing to score still needs an entry per method, or it
        # cannot be aggregated with the ones that have.
        scores = score_fn([], [])
    counts = _value_counts(expected, actual)
    return {method: {**counts, **score} for method, score in scores.items()}


def _check_aligned(field: str, values: Sequence[Any], pair_by: str, texts: Sequence[str]):
    if len(values) != len(texts):
        raise ValueError(
            f"{field} has {len(values)} values but {pair_by} has {len(texts)}"
        )


def iter_score_paired_fields(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    expected: Mapping[str, Sequence[Any]],
    actual: Mapping[str, Sequence[Any]],
    field_pair_by: Mapping[str, str],
    scoring_types_by_field_map: Mapping[str, List[str]],
    measures: Optional[List[str]] = None,
    include_values: bool = False,
) -> Iterator[dict]:
    """The judge's per-document field scores for fields paired by another field, with
    each pairing made once per document."""
    pairings: Dict[str, Dict[int, int]] = {}
    for field, pair_by in field_pair_by.items():
        if field not in expected:
            continue
        expected_texts = expected.get(pair_by, [])
        actual_texts = actual.get(pair_by, [])
        _check_aligned(field, expected[field], pair_by, expected_texts)
        _check_aligned(field, actual.get(field, []), pair_by, actual_texts)
        if pair_by not in pairings and any(_as_values(value) for value in expected[field]):
            pairings[pair_by] = pair_one_to_one(expected_texts, actual_texts)
        for scoring_type_name in scoring_types_by_field_map.get(field, ["string"]):
            scores = score_paired_values(
                expected[field], actual.get(field, []), pairings.get(pair_by, {}),
                resolve_scoring_type(scoring_type_name),
                measures=measures, include_values=include_values,
            )
            for scoring_method, match_score in scores.items():
                yield {
                    DocumentScoringProps.FIELD_NAME: field,
                    DocumentScoringProps.SCORING_TYPE: scoring_type_name,
                    DocumentScoringProps.SCORING_METHOD: scoring_method,
                    DocumentScoringProps.MATCH_SCORE: match_score,
                }
