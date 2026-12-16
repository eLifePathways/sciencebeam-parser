from __future__ import annotations

from unittest.mock import patch

import pytest

from benchmarks import paired_scoring
from benchmarks.gold_presence import gold_records_field
from benchmarks.paired_scoring import iter_score_paired_fields, pair_one_to_one

TIDAL = "Quill A. Tidal rhythms in imaginary estuaries. J Invented Sci. 2001;3:1-9."
MOONLIGHT = "Harrow B. Foraging by moonlight in an invented marsh. Fict Ecol. 2004;7:10-19."
WADERS = "Mossgrove D. A field guide to unreal wading birds. Imaginary Press; 2010."


def _counts(expected: dict, actual: dict, field_types=None) -> dict:
    fields = [f for f in expected if f != "text"]
    scores = iter_score_paired_fields(
        expected, actual,
        field_pair_by={field: "text" for field in fields},
        scoring_types_by_field_map=field_types or {field: ["string"] for field in fields},
        measures=["exact"],
    )
    return {
        score["field_name"]: tuple(
            score["match_score"].get(key, 0)
            for key in ("true_positive", "false_positive", "false_negative")
        )
        for score in scores
    }


class TestPairOneToOne:
    def test_should_pair_by_text_whatever_the_order(self):
        assert pair_one_to_one([TIDAL, MOONLIGHT], [MOONLIGHT, TIDAL]) == {0: 1, 1: 0}

    def test_should_give_one_predicted_reference_to_one_gold_reference_only(self):
        assert pair_one_to_one([TIDAL, TIDAL + " Erratum."], [TIDAL]) in ({0: 0}, {1: 0})

    def test_should_maximise_the_total_rather_than_take_the_best_in_gold_order(self):
        # Taking the first gold reference's best partner first would leave the second
        # with the one it least resembles.
        assert pair_one_to_one(["abcx", "abcd"], ["abcd", "axyz"]) == {0: 1, 1: 0}

    def test_should_pair_nothing_without_predicted_references(self):
        assert not pair_one_to_one([TIDAL], [])


class TestIterScorePairedFields:
    def test_should_score_a_page_against_the_reference_it_belongs_to(self):
        counts = _counts(
            {"text": [TIDAL, MOONLIGHT], "fpage": ["1", "10"]},
            {"text": [MOONLIGHT, TIDAL], "fpage": ["10", "1"]},
        )
        assert counts["fpage"] == (2, 0, 0)

    def test_should_score_a_wrong_value_as_a_false_positive(self):
        counts = _counts(
            {"text": [TIDAL], "fpage": ["1"]},
            {"text": [TIDAL], "fpage": ["2"]},
        )
        assert counts["fpage"] == (0, 1, 0)

    def test_should_count_a_gold_reference_without_a_partner_as_missing(self):
        counts = _counts(
            {"text": [TIDAL, MOONLIGHT], "fpage": ["1", "10"]},
            {"text": [TIDAL], "fpage": ["1"]},
        )
        assert counts["fpage"] == (1, 0, 1)

    def test_should_score_an_unrelated_partner_without_a_threshold(self):
        counts = _counts(
            {"text": [TIDAL], "fpage": ["1"]},
            {"text": [WADERS], "fpage": ["7"]},
        )
        assert counts["fpage"] == (0, 1, 0)

    def test_should_leave_out_a_gold_reference_without_a_value(self):
        counts = _counts(
            {"text": [TIDAL, WADERS], "fpage": ["1", ""]},
            {"text": [TIDAL, WADERS], "fpage": ["1", "5"]},
        )
        assert counts["fpage"] == (1, 0, 0)

    def test_should_not_let_a_reference_without_a_value_free_its_partner(self):
        counts = _counts(
            {"text": [WADERS, TIDAL], "fpage": ["", "1"]},
            {"text": [WADERS], "fpage": ["5"]},
        )
        assert counts["fpage"] == (0, 0, 1)

    def test_should_count_the_value_of_a_predicted_reference_without_a_partner_as_wrong(self):
        counts = _counts(
            {"text": [TIDAL], "fpage": ["1"]},
            {"text": [TIDAL, WADERS], "fpage": ["1", "5"]},
        )
        assert counts["fpage"] == (1, 1, 0)

    def test_should_not_count_a_predicted_reference_without_a_partner_or_a_value(self):
        counts = _counts(
            {"text": [TIDAL], "fpage": ["1"]},
            {"text": [TIDAL, WADERS], "fpage": ["1", ""]},
        )
        assert counts["fpage"] == (1, 0, 0)

    def test_should_not_count_extra_references_where_no_gold_reference_gives_a_value(self):
        counts = _counts(
            {"text": [TIDAL], "fpage": [""]},
            {"text": [TIDAL, WADERS], "fpage": ["1", "5"]},
        )
        assert counts["fpage"] == (0, 0, 0)

    def test_should_count_every_item_of_an_extra_list_value_as_wrong(self):
        counts = _counts(
            {"text": [TIDAL], "surnames": [{"items": ["Quill"]}]},
            {"text": [TIDAL, WADERS],
             "surnames": [{"items": ["Quill"]}, {"items": ["Mossgrove", "Lantern"]}]},
            field_types={"surnames": ["partial_ulist"]},
        )
        assert counts["surnames"] == (1, 2, 0)

    def test_should_score_a_document_with_nothing_to_score(self):
        counts = _counts({"text": [], "fpage": []}, {"text": [TIDAL], "fpage": ["1"]})
        assert counts["fpage"] == (0, 0, 0)

    def test_should_pair_once_for_every_field_paired_by_the_same_text(self):
        with patch.object(
            paired_scoring, "pair_one_to_one", wraps=paired_scoring.pair_one_to_one
        ) as pair:
            _counts(
                {"text": [TIDAL], "fpage": ["1"], "lpage": ["9"]},
                {"text": [TIDAL], "fpage": ["1"], "lpage": ["9"]},
            )
        assert pair.call_count == 1

    def test_should_not_pair_where_no_gold_reference_gives_a_value(self):
        with patch.object(
            paired_scoring, "pair_one_to_one", wraps=paired_scoring.pair_one_to_one
        ) as pair:
            counts = _counts(
                {"text": [TIDAL], "fpage": [""]}, {"text": [TIDAL], "fpage": ["1"]}
            )
        assert pair.call_count == 0
        assert counts["fpage"] == (0, 0, 0)

    def test_should_refuse_a_field_that_is_not_one_value_per_reference(self):
        with pytest.raises(ValueError):
            _counts(
                {"text": [TIDAL, MOONLIGHT], "fpage": ["1"]},
                {"text": [TIDAL], "fpage": ["1"]},
            )

    def test_should_score_every_item_of_a_list_value(self):
        counts = _counts(
            {"text": [TIDAL, MOONLIGHT],
             "surnames": [{"items": ["Quill"]}, {"items": ["Harrow", "Lantern"]}]},
            {"text": [MOONLIGHT, TIDAL],
             "surnames": [{"items": ["Harrow"]}, {"items": ["Quill"]}]},
            field_types={"surnames": ["partial_ulist"]},
        )
        assert counts["surnames"] == (2, 0, 1)


class TestGoldPresence:
    def _entry(self, expected: dict, actual: dict) -> dict:
        (score,) = iter_score_paired_fields(
            expected, actual, field_pair_by={"fpage": "text"},
            scoring_types_by_field_map={"fpage": ["string"]}, measures=["exact"],
        )
        return {"scoring_type": "string", "exact": score["match_score"]}

    def test_should_say_the_gold_records_nothing_where_no_reference_gives_a_value(self):
        entry = self._entry(
            {"text": [TIDAL], "fpage": [""]}, {"text": [TIDAL], "fpage": ["1"]}
        )
        assert gold_records_field(entry) is False
        assert entry["exact"]["predicted_count"] == 1

    def test_should_say_the_gold_records_a_value_where_a_reference_gives_one(self):
        entry = self._entry(
            {"text": [TIDAL, MOONLIGHT], "fpage": ["1", ""]},
            {"text": [TIDAL], "fpage": ["2"]},
        )
        assert gold_records_field(entry) is True
