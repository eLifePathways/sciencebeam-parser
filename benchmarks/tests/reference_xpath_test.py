from __future__ import annotations

from io import BytesIO

import pytest
from lxml import etree
from sciencebeam_judge.parsing.xml import parse_xml

from benchmarks.judge_setup import prepare_judge
from benchmarks.jats_conversion import checkout_converter
from benchmarks.reference_xpath import (
    jats_ref_raw_text,
    ref_first_text,
    tei_ref_publication_type,
    tei_ref_raw_text,
)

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


class TestReferencePageMapping:
    @staticmethod
    def _pages(citations: str) -> dict:
        jats = f"<article><back><ref-list>{citations}</ref-list></back></article>"
        return parse_xml(
            BytesIO(jats.encode()), prepare_judge(),
            fields=["reference_fpage", "reference_lpage"]
        )

    def test_should_take_the_elocation_id_where_there_is_no_first_page(self):
        values = self._pages(
            "<ref><element-citation><volume>12</volume>"
            "<elocation-id>e40213</elocation-id></element-citation></ref>"
        )
        assert values == {"reference_fpage": ["e40213"], "reference_lpage": ["e40213"]}

    @pytest.mark.parametrize("elocation_id,pages", [
        ("E32-E40", ("E32", "E40")),
        ("e1201\u2013e1209", ("e1201", "e1209")),
        ("18885-97", ("18885", "18897")),
    ])
    def test_should_take_both_ends_of_an_elocation_id_range(self, elocation_id, pages):
        values = self._pages(
            "<ref><element-citation>"
            f"<elocation-id>{elocation_id}</elocation-id></element-citation></ref>"
        )
        assert values == {
            "reference_fpage": [pages[0]], "reference_lpage": [pages[1]]
        }

    def test_should_keep_an_elocation_id_with_two_dashes_whole(self):
        values = self._pages(
            "<ref><element-citation>"
            "<elocation-id>fernj-2020-101234</elocation-id></element-citation></ref>"
        )
        assert values == {
            "reference_fpage": ["fernj-2020-101234"],
            "reference_lpage": ["fernj-2020-101234"],
        }

    def test_should_keep_the_first_page_beside_an_elocation_id(self):
        values = self._pages(
            "<ref><element-citation><fpage>101</fpage><lpage>9</lpage>"
            "<elocation-id>7731</elocation-id></element-citation></ref>"
        )
        assert values == {"reference_fpage": ["101"], "reference_lpage": ["109"]}

    @pytest.mark.parametrize(
        "identifier", ["10.1234/fern.5", "2020.01.02.20012345", "S0000-0000(20)12345-6"]
    )
    def test_should_not_take_an_identifier_set_as_the_elocation_id(self, identifier: str):
        values = self._pages(
            "<ref><element-citation>"
            f"<elocation-id>{identifier}</elocation-id></element-citation></ref>"
        )
        assert values == {"reference_fpage": [""], "reference_lpage": [""]}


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

    def test_should_read_the_note_s_markup_as_the_text_it_marks(self):
        bibl = etree.fromstring(
            '<biblStruct><note type="raw_reference"><seg type="name">Quill <seg>A</seg>'
            '<seg>B</seg></seg>. <seg type="date"><seg type="year">2001</seg>a</seg>.</note>'
            "</biblStruct>"
        )
        assert tei_ref_raw_text(bibl) == "Quill AB. 2001a."

    def test_should_read_the_whole_reference_where_there_is_no_raw_reference(self):
        bibl = etree.fromstring(
            "<biblStruct><analytic><title>Tidal rhythms</title></analytic>"
            "<monogr><title>J Invented Sci</title></monogr></biblStruct>"
        )
        assert tei_ref_raw_text(bibl) == "Tidal rhythms J Invented Sci"


class TestTeiReferenceTextMapping:
    def test_should_give_each_note_s_text_as_set(self):
        tei = _tei(
            '<biblStruct><note type="raw_reference">Quill <seg>A</seg><seg>B</seg>.</note>'
            "</biblStruct>"
            "<biblStruct><monogr><title>J Invented Sci</title></monogr></biblStruct>"
            '<biblStruct><note type="raw_reference">Harrow B.</note></biblStruct>'
        )
        values = parse_xml(
            BytesIO(tei), prepare_judge(), fields=["reference_text", "first_reference_text"]
        )
        assert values["reference_text"] == ["Quill AB.", "Harrow B."]
        assert values["first_reference_text"] == ["Quill AB."]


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


class TestRefFirstText:
    def test_should_take_the_publication_year_rather_than_join_the_access_year(self):
        ref = _ref(
            "<mixed-citation>Quill A. <year>2009</year>. Tidal rhythms online. "
            "Accessed 13 May <year>2011</year>.</mixed-citation>"
        )
        assert ref_first_text(ref, ".//year") == "2009"

    def test_should_prefer_the_mixed_citation_over_an_element_citation_before_it(self):
        ref = _ref(
            "<element-citation><year>2002</year></element-citation>"
            "<mixed-citation>Quill A. <year>2001</year>.</mixed-citation>"
        )
        assert ref_first_text(ref, ".//year") == "2001"

    def test_should_look_beyond_a_mixed_citation_without_a_match(self):
        ref = _ref(
            "<mixed-citation>Quill A. Tidal rhythms.</mixed-citation>"
            "<element-citation><year>2001</year></element-citation>"
        )
        assert ref_first_text(ref, ".//year") == "2001"

    def test_should_take_an_attribute(self):
        bibl = etree.fromstring(
            '<biblStruct><monogr><imprint><date type="published" when="2001"/>'
            '<date type="published" when="2002"/></imprint></monogr></biblStruct>'
        )
        assert ref_first_text(bibl, './/date[@type="published"]/@when') == "2001"

    def test_should_give_an_empty_value_without_a_match(self):
        assert ref_first_text(_ref("<mixed-citation>Quill A.</mixed-citation>"), ".//year") == ""

    def test_should_give_one_year_per_jats_reference_in_the_mapping(self):
        jats = (
            "<article><back><ref-list>"
            "<ref><mixed-citation><year>2013</year>. J. 13, <year>2013</year>."
            "</mixed-citation></ref>"
            "<ref><mixed-citation>Imaginary Press</mixed-citation></ref>"
            "</ref-list></back></article>"
        )
        values = parse_xml(BytesIO(jats.encode()), prepare_judge(), fields=["reference_year"])
        assert values["reference_year"] == ["2013", ""]


class TestReferenceYearMapping:
    def test_should_give_the_year_of_a_tei_date_with_a_month(self):
        tei = _tei(
            '<biblStruct><monogr><imprint><date type="published" when="2014-03"/>'
            "</imprint></monogr></biblStruct><biblStruct/>"
        )
        values = parse_xml(BytesIO(tei), prepare_judge(), fields=["reference_year"])
        assert values["reference_year"] == ["2014", ""]


TEI_REFERENCE_SHAPES = {
    "article": (
        '<analytic><title level="a" type="main">Tidal rhythms</title></analytic>'
        '<monogr><title level="j">J Invented Sci</title></monogr>'
    ),
    "chapter": (
        '<analytic><title level="a" type="main">Tidal rhythms</title></analytic>'
        '<monogr><title level="m">Imaginary Estuaries</title></monogr>'
    ),
    "book": '<monogr><title level="m">Imaginary Estuaries</title></monogr>',
    "title alone": '<monogr><title level="m" type="main">Tidal rhythms</title></monogr>',
    "no title": '<monogr><imprint><date type="published" when="2001"/></imprint></monogr>',
}


class TestReferenceTypeMapping:
    @pytest.mark.parametrize("shape,publication_type", [
        ("article", "journal"),
        ("chapter", "book"),
        ("book", "book"),
        ("title alone", "journal"),
        ("no title", "journal"),
    ])
    def test_should_type_a_tei_reference_by_its_titles(self, shape: str, publication_type: str):
        values = parse_xml(
            BytesIO(_tei(f"<biblStruct>{TEI_REFERENCE_SHAPES[shape]}</biblStruct>")),
            prepare_judge(), fields=["reference_type"]
        )
        assert values["reference_type"] == [publication_type]

    @pytest.mark.parametrize("shape", sorted(TEI_REFERENCE_SHAPES))
    def test_should_type_a_tei_reference_as_the_service_jats_does(self, shape: str):
        bibl_struct = f"<biblStruct>{TEI_REFERENCE_SHAPES[shape]}</biblStruct>"
        jats = checkout_converter().get_jats_root(etree.fromstring(_tei(bibl_struct)))
        assert ref_first_text(
            jats.find(".//ref"), "./descendant-or-self::*/@publication-type"
        ) == tei_ref_publication_type(etree.fromstring(bibl_struct))

    def test_should_take_an_element_citation_type_beside_an_untyped_mixed_citation(self):
        jats = (
            "<article><back><ref-list>"
            f"<ref><mixed-citation>{MIXED}</mixed-citation>"
            '<element-citation publication-type="book"/></ref>'
            "<ref><mixed-citation>Imaginary Press</mixed-citation></ref>"
            "</ref-list></back></article>"
        )
        values = parse_xml(BytesIO(jats.encode()), prepare_judge(), fields=["reference_type"])
        assert values["reference_type"] == ["book", ""]
