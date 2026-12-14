from __future__ import annotations

from io import BytesIO

from lxml import etree
from sciencebeam_judge.parsing.xml import parse_xml

from benchmarks.judge_setup import prepare_judge
from benchmarks.reference_xpath import jats_ref_raw_text, tei_ref_raw_text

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


def _tei(bibl_structs: str) -> bytes:
    return (
        '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><back><div><listBibl>'
        f"{bibl_structs}</listBibl></div></back></text></TEI>"
    ).encode()


class TestTeiRefRawText:
    def test_should_read_the_raw_reference_note(self):
        bibl = etree.fromstring(
            "<biblStruct><analytic><title>Tidal rhythms</title></analytic>"
            f'<note type="raw_reference">{MIXED}</note></biblStruct>'
        )
        assert tei_ref_raw_text(bibl) == MIXED

    def test_should_read_the_whole_reference_where_there_is_no_raw_reference(self):
        bibl = etree.fromstring(
            "<biblStruct><analytic><title>Tidal rhythms</title></analytic>"
            "<monogr><title>J Invented Sci</title></monogr></biblStruct>"
        )
        assert tei_ref_raw_text(bibl) == "Tidal rhythms J Invented Sci"


class TestReferencePairingTextMapping:
    def test_should_give_one_value_per_tei_reference(self):
        tei = _tei(
            f'<biblStruct><note type="raw_reference">{MIXED}</note></biblStruct>'
            "<biblStruct><monogr><title>Imaginary Press</title></monogr></biblStruct>"
        )
        values = parse_xml(
            BytesIO(tei), prepare_judge(), fields=["reference_text", "reference_pairing_text"]
        )
        assert values["reference_text"] == [MIXED]
        assert values["reference_pairing_text"] == [MIXED, "Imaginary Press"]

    def test_should_give_the_issue_of_each_tei_reference(self):
        tei = _tei(
            '<biblStruct><monogr><imprint><biblScope unit="issue">4</biblScope>'
            "</imprint></monogr></biblStruct><biblStruct/>"
        )
        values = parse_xml(BytesIO(tei), prepare_judge(), fields=["reference_issue"])
        assert values["reference_issue"] == ["4", ""]

    def test_should_give_the_issue_of_each_jats_reference(self):
        jats = (
            "<article><back><ref-list>"
            "<ref><element-citation><issue>4</issue></element-citation></ref>"
            "<ref><element-citation><source>Imaginary Press</source></element-citation></ref>"
            "</ref-list></back></article>"
        )
        values = parse_xml(BytesIO(jats.encode()), prepare_judge(), fields=["reference_issue"])
        assert values["reference_issue"] == ["4", ""]
