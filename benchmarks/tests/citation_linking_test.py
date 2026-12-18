from __future__ import annotations

from typing import Optional, Sequence, Tuple

from benchmarks.affiliation_linking import LINKED_SCORING_TYPE
from benchmarks.citation_linking import (
    CITATION_LINK_COUNTS_FIELD,
    count_citation_links,
    extract_citation_links,
    score_citation_links,
)


REFERENCES = [
    "Quill A, Marsh B. Lantern beetles of the lowlands. J Imag Ent. 2011;4:10-19.",
    "Oduya C. Salt marsh drainage revisited. Fen Rev. 2015;12:201-212.",
    "Brennick D, Tal E. A survey of hollow reeds. Reed Sci. 2019;7:33-41.",
]


def _jats(citation_rids: Sequence[str], references: Sequence[str] = tuple(REFERENCES)) -> bytes:
    xrefs = ", ".join(
        f'<xref ref-type="bibr" rid="{rid}">{index + 1}</xref>'
        for index, rid in enumerate(citation_rids)
    )
    refs = "".join(
        f'<ref id="r{index + 1}"><mixed-citation>{text}</mixed-citation></ref>'
        for index, text in enumerate(references)
    )
    return (
        f"<article><body><p>Reeds hollow out {xrefs}.</p></body>"
        f"<back><ref-list>{refs}</ref-list></back></article>"
    ).encode("utf-8")


def _tei(
    citation_targets: Sequence[Optional[str]],
    references: Sequence[str] = tuple(REFERENCES)
) -> bytes:
    refs_xml = " ".join(
        f'<ref type="bibr" target="#{target}">x</ref>' if target else '<ref type="bibr">x</ref>'
        for target in citation_targets
    )
    bibls = "".join(
        f'<biblStruct xml:id="b{index}"><note type="raw_reference">{text}</note></biblStruct>'
        for index, text in enumerate(references)
    )
    return f"""<TEI xmlns="http://www.tei-c.org/ns/1.0"><text>
  <body><p>Reeds hollow out {refs_xml}.</p></body>
  <back><div><listBibl>{bibls}</listBibl></div></back>
</text></TEI>""".encode("utf-8")


def _counts(gold: bytes, predicted: bytes) -> Tuple[int, int, int]:
    counts = count_citation_links(
        extract_citation_links(gold), extract_citation_links(predicted)
    )
    return counts["true_positive"], counts["false_positive"], counts["false_negative"]


class TestExtractCitationLinks:
    def test_should_give_the_reference_index_each_jats_citation_names(self):
        texts, links, _ = extract_citation_links(_jats(["r3", "r1"]))
        assert texts == REFERENCES
        assert links == [2, 0]

    def test_should_give_the_reference_index_each_tei_citation_names(self):
        texts, links, _ = extract_citation_links(_tei(["b1", "b2"]))
        assert texts == REFERENCES
        assert links == [1, 2]

    def test_should_leave_out_a_citation_without_a_target(self):
        assert extract_citation_links(_tei(["b1", None]))[1] == [1]

    def test_should_leave_out_a_target_naming_no_reference(self):
        assert extract_citation_links(_tei(["b9"]))[1] == []

    def test_should_take_jats_citations_in_floats_group(self):
        gold = _jats(["r1"]).replace(
            b"</body>",
            b'</body><floats-group><fig><caption><p>'
            b'<xref ref-type="bibr" rid="r2">2</xref></p></caption></fig></floats-group>'
        )
        assert extract_citation_links(gold)[1] == [0, 1]

    def test_should_take_each_identifier_of_a_citation_naming_several(self):
        gold = _jats([]).replace(b"out .", b'out <xref ref-type="bibr" rid="r1 r2">1,2</xref>.')
        assert extract_citation_links(gold)[1] == [0, 1]

    def test_should_give_the_references_inside_a_range_linked_by_its_endpoints(self):
        gold = _jats([]).replace(b"out .", JATS_RANGE)
        assert extract_citation_links(gold).range_interior == [1]

    def test_should_give_a_range_whose_dash_sits_in_its_own_element(self):
        gold = _jats([]).replace(
            b"out .",
            b'out <sup><xref ref-type="bibr" rid="r1">1</xref></sup><sup>-</sup>'
            b'<sup><xref ref-type="bibr" rid="r3">3</xref></sup>.'
        )
        assert extract_citation_links(gold).range_interior == [1]

    def test_should_give_no_range_for_citations_a_comma_separates(self):
        assert extract_citation_links(_jats(["r1", "r3"])).range_interior == []


JATS_RANGE = (
    'out <xref ref-type="bibr" rid="r1">1</xref>\u2013<xref ref-type="bibr" rid="r3">3</xref>.'
).encode("utf-8")


class TestCountCitationLinks:
    def test_should_count_a_citation_linked_to_its_reference_as_right(self):
        assert _counts(_jats(["r1", "r2"]), _tei(["b0", "b1"])) == (2, 0, 0)

    def test_should_count_a_link_to_the_wrong_reference_as_wrong_and_missed(self):
        assert _counts(_jats(["r2"]), _tei(["b0"])) == (0, 1, 1)

    def test_should_count_an_unlinked_citation_as_missed_only(self):
        assert _counts(_jats(["r1", "r2"]), _tei(["b0", None])) == (1, 0, 1)

    def test_should_ignore_the_order_of_the_citations(self):
        assert _counts(_jats(["r1", "r2"]), _tei(["b1", "b0"])) == (2, 0, 0)

    def test_should_count_a_reference_cited_more_often_than_the_gold_does_as_wrong(self):
        assert _counts(_jats(["r1"]), _tei(["b0", "b0"])) == (1, 1, 0)

    def test_should_pair_the_references_by_their_text_not_their_position(self):
        predicted = _tei(["b0"], references=[REFERENCES[2], REFERENCES[0], REFERENCES[1]])
        assert _counts(_jats(["r3"]), predicted) == (1, 0, 0)

    def test_should_count_a_link_to_a_reference_without_a_gold_partner_as_wrong(self):
        predicted = _tei(["b3"], references=[*REFERENCES, "Vey F. An extra reference. 2020."])
        assert _counts(_jats(["r1"]), predicted) == (0, 1, 1)

    def test_should_count_a_link_inside_a_gold_range_as_neither_right_nor_wrong(self):
        gold = _jats([]).replace(b"out .", JATS_RANGE)
        assert _counts(gold, _tei(["b0", "b1", "b2"])) == (2, 0, 0)

    def test_should_count_a_range_linked_by_its_endpoints_as_right(self):
        gold = _jats([]).replace(b"out .", JATS_RANGE)
        assert _counts(gold, _tei(["b0", "b2"])) == (2, 0, 0)

    def test_should_count_a_link_inside_a_gold_range_once_per_range(self):
        gold = _jats([]).replace(b"out .", JATS_RANGE)
        assert _counts(gold, _tei(["b0", "b1", "b1", "b2"])) == (2, 1, 0)

    def test_should_count_nothing_where_the_gold_links_no_citation(self):
        assert _counts(_jats([]), _tei(["b0", "b1"])) == (0, 0, 0)


class TestScoreCitationLinks:
    def test_should_give_one_judge_record_per_method(self):
        records = score_citation_links(_jats(["r1", "r2"]), _tei(["b0", "b2"]), ["exact"])
        assert len(records) == 1
        record = records[0]
        assert record["field_name"] == CITATION_LINK_COUNTS_FIELD
        assert record["scoring_type"] == LINKED_SCORING_TYPE
        assert record["scoring_method"] == "exact"
        assert record["match_score"]["true_positive"] == 1
        assert record["match_score"]["false_positive"] == 1
        assert record["match_score"]["false_negative"] == 1
        assert record["match_score"]["expected_count"] == 2
        assert record["match_score"]["predicted_count"] == 2

    def test_should_score_a_jats_prediction(self):
        records = score_citation_links(_jats(["r1"]), _jats(["r1"]), ["exact"])
        assert records[0]["match_score"]["true_positive"] == 1
