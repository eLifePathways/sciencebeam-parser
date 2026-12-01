from __future__ import annotations

from io import BytesIO

from lxml import etree
from sciencebeam_judge.parsing.xml import parse_xml

from benchmarks.judge_setup import prepare_judge
from benchmarks.reference_xpath import jats_ref_raw_text

MIXED = (
    "Quill A, Harrow B. Tidal rhythms in imaginary estuaries. J Invented Sci. 2001;3:1-9."
)


def _ref(inner: str) -> etree.ElementBase:
    return etree.fromstring(f"<ref>{inner}</ref>")


class TestJatsRefRawText:
    def test_should_read_the_mixed_citation_where_an_element_citation_repeats_it(self):
        ref = _ref(
            f"<mixed-citation>{MIXED}</mixed-citation>"
            "<element-citation>"
            "<person-group><name><surname>Quill</surname><given-names>A</given-names></name>"
            "</person-group>"
            "<article-title>Tidal rhythms in imaginary estuaries</article-title>"
            "</element-citation>"
        )
        assert jats_ref_raw_text(ref) == MIXED

    def test_should_read_the_whole_reference_where_there_is_no_mixed_citation(self):
        ref = _ref(
            "<element-citation>"
            "<article-title>Tidal rhythms in imaginary estuaries</article-title>"
            "<source>J Invented Sci</source>"
            "</element-citation>"
        )
        assert jats_ref_raw_text(ref) == (
            "Tidal rhythms in imaginary estuaries J Invented Sci"
        )

    def test_should_drop_the_label_beside_a_mixed_citation(self):
        ref = _ref(f"<label>12</label><mixed-citation>{MIXED}</mixed-citation>")
        assert jats_ref_raw_text(ref) == MIXED

    def test_should_drop_the_label_of_a_reference_without_a_mixed_citation(self):
        ref = _ref("<label>12</label><citation>Quill A. Tidal rhythms.</citation>")
        assert jats_ref_raw_text(ref) == "Quill A. Tidal rhythms."


class TestReferenceTextMapping:
    def test_should_give_one_value_per_reference(self):
        jats = (
            "<article><back><ref-list>"
            f"<ref><label>1</label><mixed-citation>{MIXED}</mixed-citation>"
            "<element-citation><source>J Invented Sci</source></element-citation></ref>"
            "<ref><element-citation><source>Imaginary Press</source></element-citation></ref>"
            "</ref-list></back></article>"
        )
        values = parse_xml(BytesIO(jats.encode()), prepare_judge(), fields=["reference_text"])
        assert values["reference_text"] == [MIXED, "Imaginary Press"]
