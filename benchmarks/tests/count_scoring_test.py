from __future__ import annotations

from benchmarks.count_scoring import COUNT_EXACT_SCORING_TYPE, COUNT_SCORING_TYPE


def _counts(score: dict) -> tuple:
    return score["true_positive"], score["false_positive"], score["false_negative"]


def _values(n: int) -> list:
    return [f"reference {i}" for i in range(n)]


class TestCountScoringType:
    def test_should_count_too_few_as_missed(self):
        score = COUNT_SCORING_TYPE.score(_values(40), _values(38), measures=["exact"])
        assert _counts(score["exact"]) == (38, 0, 2)

    def test_should_count_too_many_as_extra(self):
        score = COUNT_SCORING_TYPE.score(_values(30), _values(33), measures=["exact"])
        assert _counts(score["exact"]) == (30, 3, 0)

    def test_should_not_compare_the_values(self):
        score = COUNT_SCORING_TYPE.score(["a", "b"], ["x", "y"], measures=["exact"])
        assert _counts(score["exact"]) == (2, 0, 0)

    def test_should_count_nothing_predicted_as_all_missed(self):
        score = COUNT_SCORING_TYPE.score(_values(5), [], measures=["exact"])
        assert _counts(score["exact"]) == (0, 0, 5)

    def test_should_score_each_requested_method_the_same(self):
        score = COUNT_SCORING_TYPE.score(_values(2), _values(3), measures=["exact", "edit_sim"])
        assert score["exact"] == score["edit_sim"]


class TestCountExactScoringType:
    def test_should_count_agreeing_counts_as_one_right_document(self):
        score = COUNT_EXACT_SCORING_TYPE.score(_values(20), _values(20), measures=["exact"])
        assert _counts(score["exact"]) == (1, 0, 0)

    def test_should_count_any_difference_as_one_wrong_document(self):
        score = COUNT_EXACT_SCORING_TYPE.score(_values(40), _values(39), measures=["exact"])
        assert _counts(score["exact"]) == (0, 1, 1)

    def test_should_count_no_references_on_either_side_as_agreeing(self):
        score = COUNT_EXACT_SCORING_TYPE.score([], [], measures=["exact"])
        assert _counts(score["exact"]) == (1, 0, 0)
