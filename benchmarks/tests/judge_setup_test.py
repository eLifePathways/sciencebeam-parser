from __future__ import annotations

from io import BytesIO

import pytest

from sciencebeam_judge.evaluation.scoring_types.scoring_types import resolve_scoring_type
from sciencebeam_judge.parsing.xml import parse_xml

from benchmarks.best_match_scoring import (
    BEST_MATCH_SCORING_TYPE,
    BEST_MATCH_SCORING_TYPE_NAME,
)
from benchmarks.judge_setup import prepare_judge

GOLD_JATS = b"""<article>
  <front>
    <article-meta>
      <title-group><article-title>The title</article-title></title-group>
      <abstract>the article's own abstract</abstract>
      <trans-abstract xml:lang="en">the translated abstract</trans-abstract>
      <abstract abstract-type="plain-language-summary">the summary</abstract>
    </article-meta>
  </front>
</article>"""


class TestPrepareJudge:
    def test_should_register_the_variants_scoring_type(self):
        prepare_judge()
        assert resolve_scoring_type(BEST_MATCH_SCORING_TYPE_NAME) is BEST_MATCH_SCORING_TYPE

    def test_should_read_the_abstract_as_the_article_own(self):
        xml_mapping = prepare_judge()
        values = parse_xml(BytesIO(GOLD_JATS), xml_mapping, fields=["abstract"])
        assert values["abstract"] == ["the article's own abstract"]

    def test_should_read_the_abstracts_as_every_language(self):
        xml_mapping = prepare_judge()
        values = parse_xml(BytesIO(GOLD_JATS), xml_mapping, fields=["abstracts"])
        assert values["abstracts"] == [
            "the article's own abstract", "the translated abstract"
        ]

    def test_should_keep_the_fields_the_judge_maps_itself(self):
        xml_mapping = prepare_judge()
        values = parse_xml(BytesIO(GOLD_JATS), xml_mapping, fields=["title"])
        assert values["title"] == ["The title"]


ARTICLE_META_SHAPES = {
    "one abstract": "<abstract>only</abstract>",
    "a translation": (
        "<abstract>main</abstract><trans-abstract xml:lang='en'>translated</trans-abstract>"
    ),
    "a translation filed first": (
        "<trans-abstract xml:lang='en'>translated</trans-abstract><abstract>main</abstract>"
    ),
    "three languages": (
        "<abstract>main</abstract>"
        "<trans-abstract xml:lang='en'>english</trans-abstract>"
        "<trans-abstract xml:lang='es'>spanish</trans-abstract>"
    ),
    "a repeated abstract in another language": (
        "<abstract xml:lang='es' abstract-type='short'>spanish</abstract>"
        "<abstract xml:lang='en' abstract-type='short'>english</abstract>"
    ),
    "a plain-language summary": (
        "<abstract>main</abstract>"
        "<abstract abstract-type='plain-language-summary'>summary</abstract>"
    ),
    "no abstract": "<title-group><article-title>The title</article-title></title-group>",
    "translations with no abstract": (
        "<trans-abstract xml:lang='en'>english</trans-abstract>"
        "<trans-abstract xml:lang='es'>spanish</trans-abstract>"
    ),
}


class TestTheFirstAbstractIsTheArticleOwn:
    """The contract `variants` and `first_variant` rely on: whatever else `abstracts` holds,
    its first value is what `abstract` reads on its own."""

    @pytest.mark.parametrize("shape", sorted(ARTICLE_META_SHAPES))
    def test_should_hold_for_every_shape_the_corpora_carry(self, shape: str):
        xml_mapping = prepare_judge()
        article = (
            f"<article><front><article-meta>{ARTICLE_META_SHAPES[shape]}"
            "</article-meta></front></article>"
        ).encode("utf-8")
        values = parse_xml(BytesIO(article), xml_mapping, fields=["abstract", "abstracts"])
        assert values["abstracts"][:1] == values["abstract"]


SUB_ARTICLE_JATS = b"""<article>
  <front>
    <article-meta>
      <abstract>the article's own abstract</abstract>
    </article-meta>
  </front>
  <sub-article>
    <front-stub><abstract>a peer review's abstract</abstract></front-stub>
  </sub-article>
</article>"""


class TestOnlyTheArticleOwnMetadataIsRead:
    """`scielo_br` files 37 abstracts in `sub-article/front-stub`. They were outside the
    mapping before this change and have to stay outside it, or the first abstract in
    document order stops being the article's."""

    def test_should_not_read_a_sub_article_abstract(self):
        xml_mapping = prepare_judge()
        values = parse_xml(
            BytesIO(SUB_ARTICLE_JATS), xml_mapping, fields=["abstract", "abstracts"]
        )
        assert values["abstract"] == ["the article's own abstract"]
        assert values["abstracts"] == ["the article's own abstract"]


REFERENCES_JATS = b"""<article><back><ref-list>
  <ref><element-citation publication-type="journal">
    <article-title>Ferns of the north</article-title><source>Fern Journal</source>
  </element-citation></ref>
  <ref><element-citation publication-type="book">
    <chapter-title>Mosses</chapter-title><source>Northern plants</source>
  </element-citation></ref>
  <ref><element-citation publication-type="book">
    <source>A field guide to lichens</source>
  </element-citation></ref>
  <ref><element-citation publication-type="journal">
    <source>Fern Journal</source>
  </element-citation></ref>
  <ref><mixed-citation>Fernley A. <source>Bracken counts</source>. 2001.</mixed-citation></ref>
  <ref><element-citation publication-type="data">
    <data-title>Fern survey records</data-title><source>Example Repository</source>
  </element-citation></ref>
</ref-list></back></article>"""

REFERENCES_TEI = b"""<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><back><listBibl>
  <biblStruct><analytic><title level="a" type="main">Ferns of the north</title></analytic>
    <monogr><title level="j">Fern Journal</title></monogr></biblStruct>
  <biblStruct><analytic><title level="a" type="main">Mosses</title></analytic>
    <monogr><title level="m">Northern plants</title></monogr></biblStruct>
  <biblStruct><monogr><title level="m" type="main">A field guide to lichens</title></monogr>
    </biblStruct>
  <biblStruct><monogr><title level="j">Fern Journal</title></monogr></biblStruct>
  <biblStruct><monogr><title level="m">Bracken counts</title></monogr></biblStruct>
  <biblStruct><monogr><title level="m" type="main">Fern survey records</title>
    <imprint><publisher>Example Repository</publisher></imprint></monogr></biblStruct>
</listBibl></back></text></TEI>"""

REFERENCE_TITLES = [
    "Ferns of the north", "Mosses", "A field guide to lichens", "", "Bracken counts",
    "Fern survey records",
]


class TestReferenceTitle:
    def test_should_read_the_cited_work_s_title_from_the_jats(self):
        values = parse_xml(
            BytesIO(REFERENCES_JATS), prepare_judge(), fields=["reference_title"]
        )
        assert values["reference_title"] == REFERENCE_TITLES

    def test_should_read_the_cited_work_s_title_from_the_tei(self):
        values = parse_xml(
            BytesIO(REFERENCES_TEI), prepare_judge(), fields=["reference_title"]
        )
        assert values["reference_title"] == REFERENCE_TITLES
