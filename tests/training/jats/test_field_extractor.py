# pylint: disable=too-many-lines
from collections import defaultdict

import pytest
from lxml import etree

from sciencebeam_parser.training.jats.field_extractor import (
    JatsFieldExtractor,
    iter_reference_sub_field_names,
    iter_reference_sub_field_texts,
    iter_reference_surnames
)
from sciencebeam_parser.training.jats.field_vocab import JatsFieldNames, JatsSubFieldNames


def _parse_jats(xml: str) -> etree._Element:
    return etree.fromstring(xml.encode())


def _field_values_for(xml: str):
    root = _parse_jats(xml)
    return list(JatsFieldExtractor().iter_field_values(root))


def _fields_by_name(values):
    d = defaultdict(list)
    for v in values:
        d[v.field_name].append(v)
    return d


class TestTitle:
    def test_extracts_title(self):
        fvs = _field_values_for(
            '<article>'
            '<front><article-meta><title-group>'
            '<article-title>My Title</article-title>'
            '</title-group></article-meta></front>'
            '</article>'
        )
        titles = [v for v in fvs if v.field_name == JatsFieldNames.TITLE]
        assert len(titles) == 1
        assert titles[0].text == 'My Title'
        assert titles[0].sub_field_name is None

    def test_no_title_gives_no_values(self):
        fvs = _field_values_for('<article><front><article-meta></article-meta></front></article>')
        titles = [v for v in fvs if v.field_name == JatsFieldNames.TITLE]
        assert titles == []


class TestAbstract:
    def test_extracts_abstract(self):
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<abstract><p>This is the abstract.</p></abstract>'
            '</article-meta></front></article>'
        )
        abstracts = [v for v in fvs if v.field_name == JatsFieldNames.ABSTRACT]
        assert len(abstracts) == 1
        assert 'abstract' in abstracts[0].text.lower()

    def test_offers_the_heading_above_an_abstract_as_a_sub_field(self):
        """GROBID carries 880 abstracts and not one of them opens with its heading."""
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<abstract><title>Resumo</title><p>Primeiro paragrafo.</p></abstract>'
            '</article-meta></front></article>'
        )
        abstracts = [
            v for v in fvs
            if v.field_name == JatsFieldNames.ABSTRACT and v.sub_field_name is None
        ]
        headings = [
            v for v in fvs
            if v.sub_field_name == JatsSubFieldNames.ABSTRACT_TITLE
        ]
        assert [v.text for v in abstracts] == ['Resumo Primeiro paragrafo.']
        assert [v.text for v in headings] == ['Resumo']

    def test_leaves_the_headings_a_structured_abstract_prints_in_its_run_alone(self):
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<abstract><title>Abstract</title>'
            '<sec><title>Methods</title><p>What was done.</p></sec>'
            '</abstract>'
            '</article-meta></front></article>'
        )
        headings = [
            v.text for v in fvs
            if v.sub_field_name == JatsSubFieldNames.ABSTRACT_TITLE
        ]
        assert headings == ['Abstract']


class TestAuthor:
    def test_extracts_author_name(self):
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<contrib-group>'
            '<contrib contrib-type="author"><name>'
            '<surname>Smith</surname><given-names>John</given-names>'
            '</name></contrib>'
            '</contrib-group>'
            '</article-meta></front></article>'
        )
        authors = [
            v for v in fvs
            if v.field_name == JatsFieldNames.AUTHOR and v.sub_field_name is None
        ]
        assert len(authors) == 1
        assert authors[0].text == 'John Smith'

    def test_authors_merged_per_contrib_group(self):
        # All authors in one <contrib-group> are emitted as a single AUTHOR field
        # value so the aligner labels the full byline (including separators).
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<contrib-group>'
            '<contrib contrib-type="author">'
            '<name><surname>Smith</surname><given-names>John</given-names></name>'
            '<xref ref-type="aff">1</xref>'
            '</contrib>'
            '<contrib contrib-type="author">'
            '<name><surname>Jones</surname><given-names>Mary</given-names></name>'
            '<xref ref-type="aff">1</xref>'
            '<xref ref-type="corresp">*</xref>'
            '</contrib>'
            '</contrib-group>'
            '</article-meta></front></article>'
        )
        authors = [
            v for v in fvs
            if v.field_name == JatsFieldNames.AUTHOR and v.sub_field_name is None
        ]
        assert len(authors) == 1
        assert authors[0].text == 'John Smith 1 Mary Jones 1 *'

    def test_offers_each_author_name_beside_the_merged_byline(self):
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<contrib-group>'
            '<contrib contrib-type="author">'
            '<name><surname>Smith</surname><given-names>John</given-names></name>'
            '<xref ref-type="aff">1</xref>'
            '</contrib>'
            '<contrib contrib-type="author">'
            '<name><surname>Jones</surname><given-names>Mary</given-names></name>'
            '</contrib>'
            '</contrib-group>'
            '</article-meta></front></article>'
        )
        # Each author carries their own markers, as the byline prints them.
        assert [
            v.text for v in fvs
            if v.sub_field_name == JatsSubFieldNames.AUTHOR_NAME
        ] == ['John Smith 1', 'Mary Jones']

    def test_author_multiple_contrib_groups_emit_separately(self):
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<contrib-group>'
            '<contrib contrib-type="author">'
            '<name><surname>Smith</surname><given-names>John</given-names></name>'
            '</contrib>'
            '</contrib-group>'
            '<contrib-group>'
            '<contrib contrib-type="author">'
            '<name><surname>Jones</surname><given-names>Mary</given-names></name>'
            '</contrib>'
            '</contrib-group>'
            '</article-meta></front></article>'
        )
        authors = [
            v for v in fvs
            if v.field_name == JatsFieldNames.AUTHOR and v.sub_field_name is None
        ]
        assert len(authors) == 2
        assert authors[0].text == 'John Smith'
        assert authors[1].text == 'Mary Jones'


class TestKeywords:
    def test_extracts_keyword_values(self):
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<kwd-group>'
            '<title>Keywords</title>'
            '<kwd>machine learning</kwd>'
            '<kwd>deep learning</kwd>'
            '</kwd-group>'
            '</article-meta></front></article>'
        )
        keywords = [v for v in fvs if v.field_name == JatsFieldNames.KEYWORDS]
        assert len(keywords) == 1
        assert keywords[0].text == 'machine learning, deep learning'

    def test_keywords_title_extracted_for_segmentation(self):
        # KEYWORDS_TITLE is emitted so the segmentation model can label the heading
        # line as <header>.  It is intentionally absent from HEADER_LABEL_BY_FIELD
        # so the header model leaves the "Keywords" token unlabelled.
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<kwd-group>'
            '<title>Keywords</title>'
            '<kwd>machine learning</kwd>'
            '</kwd-group>'
            '</article-meta></front></article>'
        )
        kw_titles = [v for v in fvs if v.field_name == JatsFieldNames.KEYWORDS_TITLE]
        assert len(kw_titles) == 1
        assert kw_titles[0].text == 'Keywords'


class TestAffiliation:
    def test_extracts_affiliation_text(self):
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<aff id="a1"><institution>MIT</institution>, Cambridge</aff>'
            '</article-meta></front></article>'
        )
        affs = [v for v in fvs if v.field_name == JatsFieldNames.AUTHOR_AFF]
        assert len(affs) >= 1
        assert 'MIT' in affs[0].text

    def test_extracts_aff_institution_subfield(self):
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<aff id="a1"><institution>MIT</institution></aff>'
            '</article-meta></front></article>'
        )
        sub = [v for v in fvs if v.sub_field_name == JatsSubFieldNames.AUTHOR_AFF_INSTITUTION]
        assert len(sub) == 1
        assert sub[0].text == 'MIT'

    def test_extracts_aff_country_subfield(self):
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<aff id="a1"><institution>MIT</institution><country>USA</country></aff>'
            '</article-meta></front></article>'
        )
        sub = [v for v in fvs if v.sub_field_name == JatsSubFieldNames.AUTHOR_AFF_COUNTRY]
        assert len(sub) == 1
        assert sub[0].text == 'USA'

    def test_addr_bulk_includes_institution_tail_when_no_addr_line(self):
        # Bioarxiv-style affs: <institution>UCL, GOSH</institution>, London WC1N 1EH,
        # <country>United Kingdom</country>  — city/postcode in institution tail, no <addr-line>.
        # The AUTHOR_AFF_ADDR bulk value must cover "London WC1N 1EH United Kingdom" so
        # those tokens get the <address> label rather than staying in <affiliation>.
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<aff id="a1">'
            '<label>1</label>'
            '<institution>UCL, GOSH</institution>'
            ', London WC1N 1EH, '
            '<country>United Kingdom</country>'
            '</aff>'
            '</article-meta></front></article>'
        )
        addr = [v for v in fvs if v.sub_field_name == JatsSubFieldNames.AUTHOR_AFF_ADDR]
        assert len(addr) == 1
        assert 'London WC1N 1EH' in addr[0].text
        assert 'United Kingdom' in addr[0].text

    def test_addr_bulk_empty_when_aff_fully_unstructured(self):
        # Label-only affs (no <institution>, <addr-line>, <country>) cannot be split;
        # no AUTHOR_AFF_ADDR value should be emitted.
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<aff id="a1"><label>1</label>Institut Barcelona Spain</aff>'
            '</article-meta></front></article>'
        )
        addr = [v for v in fvs if v.sub_field_name == JatsSubFieldNames.AUTHOR_AFF_ADDR]
        assert addr == []

    def test_institution_tail_excluded_when_no_country_or_addr_line(self):
        # Guard: institution tail is only address content when a <country> or <addr-line>
        # confirms the aff has structured address content.  Without that anchor the tail
        # may be continuation of the institution/department name: some publishers split a
        # single department name across two <institution> tags, leaving the second half
        # as the tail of the first — e.g.
        #   <institution>Example Department</institution>, Example Division,
        #   <institution>Example University</institution>, City, Country
        # "Example Division" is NOT an address.
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<aff id="a1">'
            '<label>1</label>'
            '<institution>Example Department</institution>'
            ', Example Division, '
            '<institution>Example University</institution>'
            ', Exampleton, Exampleland'
            '</aff>'
            '</article-meta></front></article>'
        )
        addr = [v for v in fvs if v.sub_field_name == JatsSubFieldNames.AUTHOR_AFF_ADDR]
        assert addr == []


class TestReference:
    def test_extracts_reference_text(self):
        fvs = _field_values_for(
            '<article><back><ref-list>'
            '<ref id="b1"><element-citation>'
            '<article-title>A Study</article-title>'
            '<year>2020</year>'
            '</element-citation></ref>'
            '</ref-list></back></article>'
        )
        refs = [v for v in fvs if v.field_name == JatsFieldNames.REFERENCE]
        assert len(refs) >= 1
        assert 'A Study' in refs[0].text

    def test_drops_the_markers_separator_from_a_name_the_conversion_swept_it_into(self):
        """`16.-Example Situation` is numbered, and the dash is the numbering's."""
        fvs = _field_values_for(
            '<article><back><ref-list>'
            '<ref id="b1"><element-citation>'
            '<source>-Example Situation Report</source>'
            '<article-title>\u2013 A Study</article-title>'
            '</element-citation></ref>'
            '</ref-list></back></article>'
        )
        sub = {v.sub_field_name: v.text for v in fvs if v.sub_field_name}
        assert sub[JatsSubFieldNames.REFERENCE_SOURCE] == 'Example Situation Report'
        assert sub[JatsSubFieldNames.REFERENCE_ARTICLE_TITLE] == 'A Study'

    def test_keeps_the_punctuation_a_title_opens_with(self):
        fvs = _field_values_for(
            '<article><back><ref-list>'
            '<ref id="b1"><element-citation>'
            '<article-title>[Quick evidence reviews]</article-title>'
            '<source>"Exampling" in Example Networks</source>'
            '</element-citation></ref>'
            '</ref-list></back></article>'
        )
        sub = {v.sub_field_name: v.text for v in fvs if v.sub_field_name}
        assert sub[JatsSubFieldNames.REFERENCE_ARTICLE_TITLE] == '[Quick evidence reviews]'
        assert sub[JatsSubFieldNames.REFERENCE_SOURCE] == '"Exampling" in Example Networks'

    def test_extracts_reference_author_subfield(self):
        fvs = _field_values_for(
            '<article><back><ref-list>'
            '<ref id="b1"><element-citation>'
            '<person-group person-group-type="author">'
            '<name><surname>Smith</surname><given-names>A</given-names></name>'
            '<name><surname>Jones</surname><given-names>B C</given-names></name>'
            '</person-group>'
            '</element-citation></ref>'
            '</ref-list></back></article>'
        )
        sub = [v for v in fvs if v.sub_field_name == JatsSubFieldNames.REFERENCE_AUTHOR]
        assert len(sub) == 2
        assert sub[0].text == 'Smith A'
        assert sub[1].text == 'Jones B C'
        # fallback_text is set to surname only for per-name author matching fallback
        assert sub[0].fallback_text == 'Smith'
        assert sub[1].fallback_text == 'Jones'

    def test_reference_author_includes_et_al(self):
        fvs = _field_values_for(
            '<article><back><ref-list>'
            '<ref id="b1"><element-citation>'
            '<person-group person-group-type="author">'
            '<name><surname>Smith</surname><given-names>A</given-names></name>'
            '<etal/>'
            '</person-group>'
            '</element-citation></ref>'
            '</ref-list></back></article>'
        )
        sub = [v for v in fvs if v.sub_field_name == JatsSubFieldNames.REFERENCE_AUTHOR]
        assert len(sub) == 2
        assert sub[0].text == 'Smith A'
        assert sub[1].text == 'et al.'
        # et al. has no surname fallback
        assert sub[1].fallback_text is None

    def test_extracts_reference_article_title_subfield(self):
        fvs = _field_values_for(
            '<article><back><ref-list>'
            '<ref id="b1"><element-citation>'
            '<article-title>A Study</article-title>'
            '</element-citation></ref>'
            '</ref-list></back></article>'
        )
        sub = [v for v in fvs if v.sub_field_name == JatsSubFieldNames.REFERENCE_ARTICLE_TITLE]
        assert len(sub) == 1
        assert sub[0].text == 'A Study'

    def test_extracts_reference_year_subfield(self):
        fvs = _field_values_for(
            '<article><back><ref-list>'
            '<ref id="b1"><element-citation><year>2020</year></element-citation></ref>'
            '</ref-list></back></article>'
        )
        sub = [v for v in fvs if v.sub_field_name == JatsSubFieldNames.REFERENCE_YEAR]
        assert sub[0].text == '2020'

    def test_extracts_reference_doi_subfield(self):
        fvs = _field_values_for(
            '<article><back><ref-list>'
            '<ref id="b1"><element-citation>'
            '<pub-id pub-id-type="doi">10.1234/test</pub-id>'
            '</element-citation></ref>'
            '</ref-list></back></article>'
        )
        sub = [v for v in fvs if v.sub_field_name == JatsSubFieldNames.REFERENCE_DOI]
        assert len(sub) == 1
        assert sub[0].text == '10.1234/test'

    def test_extracts_reference_web_subfield_for_url_ext_link(self):
        fvs = _field_values_for(
            '<article xmlns:xlink="http://www.w3.org/1999/xlink"><back><ref-list>'
            '<ref id="b1"><element-citation>'
            '<ext-link ext-link-type="uri"'
            ' xlink:href="http://www.doi.org/10.5281/zenodo.6647010">'
            'http://www.doi.org/10.5281/zenodo.6647010'
            '</ext-link>'
            '</element-citation></ref>'
            '</ref-list></back></article>'
        )
        sub = [v for v in fvs if v.sub_field_name == JatsSubFieldNames.REFERENCE_WEB]
        assert len(sub) == 1
        assert sub[0].text == 'http://www.doi.org/10.5281/zenodo.6647010'

    def test_reference_web_ignores_reference_source_ext_link(self):
        fvs = _field_values_for(
            '<article xmlns:xlink="http://www.w3.org/1999/xlink"><back><ref-list>'
            '<ref id="b1"><element-citation>'
            '<ext-link ext-link-type="uri"'
            ' xlink:href="https://example.com/paper">Reference Source</ext-link>'
            '</element-citation></ref>'
            '</ref-list></back></article>'
        )
        sub = [v for v in fvs if v.sub_field_name == JatsSubFieldNames.REFERENCE_WEB]
        assert len(sub) == 0


def _sub_field_by_text(citation_xml: str) -> dict:
    fvs = _field_values_for(
        f'<article><back><ref-list><ref>{citation_xml}</ref></ref-list></back></article>'
    )
    return {v.text: v.sub_field_name for v in fvs if v.sub_field_name}


class TestReferenceElocationId:
    def test_is_where_the_reference_has_no_first_page(self):
        assert _sub_field_by_text(
            '<element-citation publication-type="journal">'
            '<source>Fern Journal</source><volume>12</volume>'
            '<elocation-id>e40213</elocation-id></element-citation>'
        )['e40213'] == JatsSubFieldNames.REFERENCE_ELOCATION_ID

    @pytest.mark.parametrize('identifier', [
        '10.1234/fern.5', '2020.01.02.20012345', 'S0000-0000(20)12345-6'
    ])
    def test_is_not_an_identifier_set_in_its_place(self, identifier: str):
        assert identifier not in _sub_field_by_text(
            '<element-citation publication-type="journal">'
            '<source>Fern Journal</source>'
            f'<elocation-id>{identifier}</elocation-id></element-citation>'
        )

    def test_is_not_taken_beside_a_first_page(self):
        assert '7731' not in _sub_field_by_text(
            '<element-citation publication-type="journal">'
            '<source>Fern Journal</source><fpage>1</fpage><lpage>9</lpage>'
            '<elocation-id>7731</elocation-id></element-citation>'
        )


class TestReferenceSource:
    def test_is_the_journal_of_a_journal_article(self):
        assert _sub_field_by_text(
            '<element-citation publication-type="journal">'
            '<article-title>Ferns of the north</article-title><source>Fern Journal</source>'
            '</element-citation>'
        ) == {
            'Ferns of the north': JatsSubFieldNames.REFERENCE_ARTICLE_TITLE,
            'Fern Journal': JatsSubFieldNames.REFERENCE_SOURCE,
        }

    def test_is_the_journal_of_a_journal_reference_without_an_article_title(self):
        assert _sub_field_by_text(
            '<element-citation publication-type="journal">'
            '<source>Fern Journal</source></element-citation>'
        ) == {'Fern Journal': JatsSubFieldNames.REFERENCE_SOURCE}

    def test_is_the_title_of_a_book_cited_whole(self):
        assert _sub_field_by_text(
            '<element-citation publication-type="book">'
            '<source>A field guide to lichens</source>'
            '<publisher-name>Example Press</publisher-name></element-citation>'
        ) == {
            'A field guide to lichens': JatsSubFieldNames.REFERENCE_BOOK_TITLE,
            'Example Press': JatsSubFieldNames.REFERENCE_PUBLISHER_NAME,
        }

    def test_is_the_book_title_of_a_chapter(self):
        assert _sub_field_by_text(
            '<element-citation publication-type="book">'
            '<chapter-title>Mosses</chapter-title><source>Northern plants</source>'
            '</element-citation>'
        ) == {
            'Mosses': JatsSubFieldNames.REFERENCE_ARTICLE_TITLE,
            'Northern plants': JatsSubFieldNames.REFERENCE_BOOK_TITLE,
        }

    def test_is_the_title_of_a_web_page(self):
        assert _sub_field_by_text(
            '<element-citation publication-type="web">'
            '<source>Guidance for fern collectors</source></element-citation>'
        ) == {'Guidance for fern collectors': JatsSubFieldNames.REFERENCE_BOOK_TITLE}

    def test_is_the_title_of_an_untyped_reference_with_no_title_of_its_own(self):
        assert _sub_field_by_text(
            '<mixed-citation>Fernley A. <source>Bracken counts</source>.</mixed-citation>'
        ) == {'Bracken counts': JatsSubFieldNames.REFERENCE_BOOK_TITLE}

    def test_is_the_journal_of_an_untyped_reference_with_a_title(self):
        assert _sub_field_by_text(
            '<element-citation>'
            '<article-title>Ferns of the north</article-title><source>Fern Journal</source>'
            '</element-citation>'
        ) == {
            'Ferns of the north': JatsSubFieldNames.REFERENCE_ARTICLE_TITLE,
            'Fern Journal': JatsSubFieldNames.REFERENCE_SOURCE,
        }

    def test_leaves_out_the_medium_a_web_title_is_followed_by(self):
        assert _sub_field_by_text(
            '<element-citation publication-type="web">'
            '<source>Fern counts dashboard [internet]</source></element-citation>'
        ) == {'Fern counts dashboard': JatsSubFieldNames.REFERENCE_BOOK_TITLE}

    def test_leaves_the_series_a_book_belongs_to_as_a_series(self):
        assert _sub_field_by_text(
            '<element-citation publication-type="book">'
            '<source>Notes on fern counting</source>'
            '<series>Example Lecture Notes in Botany</series></element-citation>'
        ) == {
            'Notes on fern counting': JatsSubFieldNames.REFERENCE_BOOK_TITLE,
            'Example Lecture Notes in Botany': JatsSubFieldNames.REFERENCE_SERIES,
        }

    def test_is_the_repository_of_a_dataset(self):
        assert _sub_field_by_text(
            '<element-citation publication-type="data">'
            '<data-title>Fern survey records</data-title><source>Example Repository</source>'
            '</element-citation>'
        ) == {
            'Fern survey records': JatsSubFieldNames.REFERENCE_ARTICLE_TITLE,
            'Example Repository': JatsSubFieldNames.REFERENCE_REPOSITORY,
        }


class TestBodySections:
    def test_extracts_body_section_title(self):
        fvs = _field_values_for(
            '<article><body><sec><title>Introduction</title>'
            '<p>Some text.</p></sec></body></article>'
        )
        titles = [v for v in fvs if v.field_name == JatsFieldNames.BODY_SECTION_TITLE]
        assert len(titles) == 1
        assert titles[0].text == 'Introduction'

    def test_extracts_body_paragraph(self):
        fvs = _field_values_for(
            '<article><body><sec><title>Intro</title>'
            '<p>Paragraph text.</p></sec></body></article>'
        )
        paras = [v for v in fvs if v.field_name == JatsFieldNames.BODY_SECTION_PARAGRAPH]
        assert len(paras) == 1
        assert 'Paragraph' in paras[0].text


class TestAcknowledgement:
    def test_extracts_ack_paragraph(self):
        fvs = _field_values_for(
            '<article><back><ack><p>We thank everyone.</p></ack></back></article>'
        )
        ack = [v for v in fvs if v.field_name == JatsFieldNames.ACK_SECTION_PARAGRAPH]
        assert len(ack) == 1
        assert 'thank' in ack[0].text

    def test_a_title_naming_one_declaration_hands_the_block_over(self):
        fvs = _field_values_for(
            '<article><back><ack><title>Funding</title>'
            '<p>The work was funded by UNICRUZ.</p></ack></back></article>'
        )
        assert [v.field_name for v in fvs] == [
            JatsFieldNames.FUNDING_SECTION_TITLE,
            JatsFieldNames.FUNDING_SECTION_PARAGRAPH,
        ]

    def test_a_title_naming_several_names_none_of_them(self):
        fvs = _field_values_for(
            '<article><back><ack>'
            '<title>Acknowledgement, financial support and full disclosure</title>'
            '<p>The authors are grateful to UNICRUZ for funding the research.</p>'
            '</ack></back></article>'
        )
        assert [v.field_name for v in fvs] == [
            JatsFieldNames.ACK_SECTION_TITLE,
            JatsFieldNames.ACK_SECTION_PARAGRAPH,
        ]


class TestAuthorNotes:
    def test_a_note_is_offered_whole(self):
        fvs = _field_values_for(
            '<article><front><article-meta><author-notes>'
            '<fn fn-type="other"><p>The study needed no ethical approval at all.</p></fn>'
            '</author-notes></article-meta></front></article>'
        )
        notes = [v for v in fvs if v.field_name == JatsFieldNames.AUTHOR_NOTES]
        assert [v.text for v in notes] == [
            'The study needed no ethical approval at all.'
        ]

    def test_a_resolver_url_written_into_it_breaks_it_into_its_prose(self):
        fvs = _field_values_for(
            '<article><front><article-meta><author-notes>'
            '<fn fn-type="edited-by"><p>Editorial Responsibility Editor-in-chief:'
            ' Ada Lovelace https://orcid.org/0000-0003-4181-613X .'
            ' Deputy Editor: Grace Hopper https://orcid.org/0000-0002-2983-3968 .'
            '</p></fn></author-notes></article-meta></front></article>'
        )
        notes = [v for v in fvs if v.field_name == JatsFieldNames.AUTHOR_NOTES]
        assert [v.text for v in notes] == [
            'Editorial Responsibility Editor-in-chief: Ada Lovelace',
            '. Deputy Editor: Grace Hopper',
        ]

    def test_an_address_block_headed_authorship_is_an_author_note(self):
        fvs = _field_values_for(
            '<article><front><article-meta><author-notes>'
            '<fn fn-type="current-aff"><p><bold>Authorship</bold>'
            ' Ada Lovelace, Marsh Institute, 1 Reed Lane, Tubarao, Brazil.'
            '</p></fn>'
            '</author-notes></article-meta></front></article>'
        )
        assert not [
            v for v in fvs if v.field_name == JatsFieldNames.CONTRIBUTION_NOTE
        ]
        assert [
            v.text for v in fvs if v.field_name == JatsFieldNames.AUTHOR_NOTES
        ] == ['Authorship Ada Lovelace, Marsh Institute, 1 Reed Lane, Tubarao, Brazil.']

    def test_the_translation_declares_in_its_own_language(self):
        fvs = _field_values_for(
            '<article><front><article-meta><author-notes>'
            '<fn fn-type="con"><p>Colaboradores A Garca escreveu o texto.</p></fn>'
            '</author-notes></article-meta></front>'
            '<sub-article article-type="translation"><front-stub><author-notes>'
            '<fn fn-type="con"><p>Collaborations A Egret wrote the text.</p></fn>'
            '</author-notes></front-stub></sub-article></article>'
        )
        assert [
            v.text for v in fvs
            if v.field_name == JatsFieldNames.CONTRIBUTION_NOTE
        ] == [
            'Colaboradores A Garca escreveu o texto.',
            'Collaborations A Egret wrote the text.',
        ]


class TestFunding:
    def test_extracts_funding_statement(self):
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<funding-group>'
            '<funding-statement>Supported by grant 123.</funding-statement>'
            '</funding-group>'
            '</article-meta></front></article>'
        )
        funding = [v for v in fvs if v.field_name == JatsFieldNames.FUNDING]
        assert len(funding) == 1
        assert 'grant 123' in funding[0].text

    def test_extracts_multiple_funding_statements(self):
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<funding-group>'
            '<funding-statement>Grant A funded this.</funding-statement>'
            '<funding-statement>The funder had no role.</funding-statement>'
            '</funding-group>'
            '</article-meta></front></article>'
        )
        funding = [v for v in fvs if v.field_name == JatsFieldNames.FUNDING]
        assert len(funding) == 2


class TestCopyright:
    def test_extracts_a_translated_title_beside_the_article_title(self):
        root = etree.fromstring(
            '<article><front><article-meta><title-group>'
            '<article-title>The first title</article-title>'
            '<trans-title-group xml:lang="pt">'
            '<trans-title>The translated title</trans-title>'
            '</trans-title-group>'
            '</title-group></article-meta></front></article>'
        )
        assert [
            field_value.text
            for field_value in JatsFieldExtractor().iter_field_values(root)
            if field_value.field_name == JatsFieldNames.TITLE
        ] == ['The first title', 'The translated title']

    def test_extracts_copyright_statement(self):
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<permissions>'
            '<copyright-statement>Copyright 2022 Author et al.</copyright-statement>'
            '</permissions>'
            '</article-meta></front></article>'
        )
        cr = [v for v in fvs if v.field_name == JatsFieldNames.COPYRIGHT]
        assert len(cr) == 1
        assert '2022' in cr[0].text

    def test_extracts_license_paragraph(self):
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<permissions>'
            '<license>'
            '<license-p>Open access under CC-BY 4.0.</license-p>'
            '</license>'
            '</permissions>'
            '</article-meta></front></article>'
        )
        cr = [v for v in fvs if v.field_name == JatsFieldNames.COPYRIGHT]
        assert len(cr) == 1
        assert 'CC-BY' in cr[0].text


class TestAvailability:
    def test_a_data_availability_section_has_its_own_field(self):
        fvs = _field_values_for(
            '<article><back>'
            '<sec sec-type="data-availability"><title>Data availability</title>'
            '<p>The original data is available from the archive.</p></sec>'
            '<sec><title>Author contributions</title><p>AB wrote the paper.</p></sec>'
            '</back></article>'
        )
        by_field = {v.field_name: v.text for v in fvs}
        assert by_field[JatsFieldNames.AVAILABILITY_SECTION_TITLE] == 'Data availability'
        assert 'available from the archive' in (
            by_field[JatsFieldNames.AVAILABILITY_SECTION_PARAGRAPH]
        )

    def test_it_is_not_also_emitted_as_back_matter(self):
        fvs = _field_values_for(
            '<article><back>'
            '<sec sec-type="data-availability"><title>Data availability</title>'
            '<p>The original data is available from the archive.</p></sec>'
            '<sec><title>Ethics</title><p>Approved by the review board.</p></sec>'
            '</back></article>'
        )
        back = [
            v.text for v in fvs
            if v.field_name in (
                JatsFieldNames.BACK_SECTION_TITLE, JatsFieldNames.BACK_SECTION_PARAGRAPH
            )
        ]
        assert back == ['Ethics', 'Approved by the review board.']


def _back_matter_values(xml: str):
    return [
        v.text for v in _field_values_for(xml)
        if v.field_name in (
            JatsFieldNames.BACK_SECTION_TITLE,
            JatsFieldNames.BACK_SECTION_PARAGRAPH,
        )
    ]


class TestEthicsSection:
    def test_an_ethics_section_among_the_declarations_is_back_matter(self):
        back = _back_matter_values(
            '<article><body>'
            '<sec sec-type="methods"><title>Methods</title><p>We measured it.</p></sec>'
            '<sec><title>Ethical considerations</title><p>The board approved it.</p></sec>'
            '<sec sec-type="data-availability"><title>Data availability</title>'
            '<p>In the archive.</p></sec>'
            '</body></article>'
        )
        assert back == ['Ethical considerations', 'The board approved it.']

    def test_an_ethics_section_the_results_follow_stays_in_the_body(self):
        # Some pages print "Aspectos éticos" between their
        # methods and their results, which is the article arguing rather than
        # declaring.
        back = _back_matter_values(
            '<article><body>'
            '<sec sec-type="methods"><title>Methods</title><p>We measured it.</p></sec>'
            '<sec><title>Ethical considerations</title><p>The board approved it.</p></sec>'
            '<sec sec-type="results"><title>Results</title><p>It went up.</p></sec>'
            '</body></article>'
        )
        assert back == []


class TestNoticeSection:
    def test_a_legal_notice_at_the_end_is_back_matter(self):
        # A page prints "Aviso legal" after its conclusions, and another
        # prints "Patents" there; GROBID files a publisher's note under annex.
        back = _back_matter_values(
            '<article><body>'
            '<sec><title>Considerac oes Finais</title><p>We conclude it.</p></sec>'
            '<sec><title>Aviso legal</title><p>The views are the authors.</p></sec>'
            '</body></article>'
        )
        assert back == ['Aviso legal', 'The views are the authors.']

    def test_a_disclaimer_the_article_follows_stays_in_the_body(self):
        # A document opens with "Disclaimer" before its introduction.
        back = _back_matter_values(
            '<article><body>'
            '<sec><title>Disclaimer</title><p>Not an official position.</p></sec>'
            '<sec sec-type="intro"><title>Introduction</title><p>We begin.</p></sec>'
            '</body></article>'
        )
        assert back == []


class TestSubArticle:
    def test_extracts_sub_article_paragraphs(self):
        fvs = _field_values_for(
            '<article>'
            '<sub-article article-type="peer-review">'
            '<body><p>This manuscript is well written.</p></body>'
            '</sub-article>'
            '</article>'
        )
        sub = [v for v in fvs if v.field_name == JatsFieldNames.SUB_ARTICLE]
        assert len(sub) == 1
        assert 'well written' in sub[0].text

    def test_extracts_sub_article_titles(self):
        fvs = _field_values_for(
            '<article>'
            '<sub-article article-type="peer-review">'
            '<front><title>Reviewer Report</title></front>'
            '<body><p>Some comments.</p></body>'
            '</sub-article>'
            '</article>'
        )
        sub = [v for v in fvs if v.field_name == JatsFieldNames.SUB_ARTICLE]
        texts = [v.text for v in sub]
        assert any('Reviewer Report' in t for t in texts)
        assert any('comments' in t for t in texts)

    def test_extracts_the_report_heading_from_the_front_stub(self):
        fvs = _field_values_for(
            '<article>'
            '<sub-article article-type="reviewer-report">'
            '<front-stub>'
            '<article-id pub-id-type="doi">10.21956/openreseurope.1.r1</article-id>'
            '<contrib-group>'
            '<contrib contrib-type="author"><name>'
            '<surname>Black</surname><given-names>Alice</given-names></name></contrib>'
            '<aff id="a1"><label>1</label>Example Institute Exampleton</aff>'
            '</contrib-group>'
            '<permissions><license><license-p>This is an open access peer review report.'
            '</license-p></license></permissions>'
            '</front-stub>'
            '<body><p>Thank you for addressing the comments.</p></body>'
            '</sub-article>'
            '</article>'
        )
        sub = [v for v in fvs if v.field_name == JatsFieldNames.SUB_ARTICLE]
        texts = [v.text for v in sub]
        assert 'Alice Black' in texts
        assert 'Example Institute Exampleton' in texts
        assert 'This is an open access peer review report.' in texts
        assert '10.21956/openreseurope.1.r1' not in texts
        by_text = {v.text: v for v in sub}
        assert by_text['Alice Black'].exact_only
        assert by_text['Example Institute Exampleton'].exact_only
        assert by_text['This is an open access peer review report.'].exact_only

    def test_a_report_paragraph_is_not_exact_only(self):
        fvs = _field_values_for(
            '<article>'
            '<sub-article article-type="peer-review">'
            '<body><p>This manuscript is well written.</p></body>'
            '</sub-article>'
            '</article>'
        )
        sub = [v for v in fvs if v.field_name == JatsFieldNames.SUB_ARTICLE]
        assert not sub[0].exact_only

    def test_main_article_body_not_labeled_as_sub_article(self):
        fvs = _field_values_for(
            '<article>'
            '<body><sec><title>Introduction</title>'
            '<p>Main article text.</p></sec></body>'
            '<sub-article article-type="peer-review">'
            '<body><p>Review text.</p></body>'
            '</sub-article>'
            '</article>'
        )
        sub = [v for v in fvs if v.field_name == JatsFieldNames.SUB_ARTICLE]
        body = [v for v in fvs if v.field_name == JatsFieldNames.BODY_SECTION_PARAGRAPH]
        assert len(sub) == 1
        assert 'Review text' in sub[0].text
        assert len(body) == 1
        assert 'Main article' in body[0].text


class TestIterReferenceSubFieldTexts:
    def test_yields_the_first_value_of_each_sub_field_per_reference(self):
        texts = list(iter_reference_sub_field_texts(_parse_jats(
            '<article><back><ref-list>'
            '<ref><element-citation>'
            '<article-title>First Title</article-title>'
            '<volume>12</volume><issue>3\u20134</issue>'
            '<fpage>5</fpage><lpage>9</lpage>'
            '</element-citation></ref>'
            '<ref><element-citation>'
            '<article-title>Second Title</article-title><year>2020</year>'
            '</element-citation></ref>'
            '</ref-list></back></article>'
        )))
        assert texts == [
            {
                JatsSubFieldNames.REFERENCE_ARTICLE_TITLE: 'First Title',
                JatsSubFieldNames.REFERENCE_VOLUME: '12',
                JatsSubFieldNames.REFERENCE_ISSUE: '3\u20134',
                JatsSubFieldNames.REFERENCE_FPAGE: '5',
                JatsSubFieldNames.REFERENCE_LPAGE: '9',
            },
            {
                JatsSubFieldNames.REFERENCE_ARTICLE_TITLE: 'Second Title',
                JatsSubFieldNames.REFERENCE_YEAR: '2020',
            },
        ]


class TestIterReferenceSurnames:
    def test_yields_the_authors_surnames_per_reference(self):
        surnames = list(iter_reference_surnames(_parse_jats(
            '<article><back><ref-list>'
            '<ref><element-citation>'
            '<person-group person-group-type="author">'
            '<name><surname>Pemberton</surname><given-names>A</given-names></name>'
            '<name><surname>van  Quist</surname></name>'
            '</person-group>'
            '<article-title>Tidal bay</article-title>'
            '</element-citation></ref>'
            '<ref><element-citation><article-title>Sediment drift</article-title>'
            '</element-citation></ref>'
            '</ref-list></back></article>'
        )))
        assert surnames == [['Pemberton', 'van Quist'], []]

    def test_leaves_out_editors_and_inventors(self):
        surnames = list(iter_reference_surnames(_parse_jats(
            '<article><back><ref-list>'
            '<ref><element-citation>'
            '<person-group person-group-type="author">'
            '<name><surname>Pemberton</surname></name>'
            '</person-group>'
            '<person-group person-group-type="editor">'
            '<name><surname>Marlow</surname></name>'
            '</person-group>'
            '<person-group person-group-type="inventor">'
            '<name><surname>Fenwick</surname></name>'
            '</person-group>'
            '<chapter-title>Tidal bay</chapter-title>'
            '</element-citation></ref>'
            '</ref-list></back></article>'
        )))
        assert surnames == [['Pemberton']]


class TestIterReferenceSubFieldNames:
    def test_yields_the_sub_fields_each_reference_carries(self):
        sub_field_names = list(iter_reference_sub_field_names(_parse_jats(
            '<article><back><ref-list>'
            '<ref><label>1</label><element-citation>'
            '<person-group person-group-type="author"><name><surname>Smith</surname></name>'
            '</person-group>'
            '<article-title>First Title</article-title><source>Journal One</source>'
            '<year>2020</year>'
            '</element-citation></ref>'
            '<ref><element-citation>'
            '<article-title>Second Title</article-title>'
            '<pub-id pub-id-type="doi">10.1234/abc</pub-id>'
            '</element-citation></ref>'
            '</ref-list></back></article>'
        )))
        assert sub_field_names == [
            frozenset({
                JatsSubFieldNames.REFERENCE_LABEL,
                JatsSubFieldNames.REFERENCE_AUTHOR,
                JatsSubFieldNames.REFERENCE_ARTICLE_TITLE,
                JatsSubFieldNames.REFERENCE_SOURCE,
                JatsSubFieldNames.REFERENCE_YEAR,
            }),
            frozenset({
                JatsSubFieldNames.REFERENCE_ARTICLE_TITLE,
                JatsSubFieldNames.REFERENCE_DOI,
            }),
        ]

    def test_excludes_a_sub_article_reference_list(self):
        # Those entries are never offered to the aligner, so counting them would
        # report a shortfall the pipeline never had.
        sub_field_names = list(iter_reference_sub_field_names(_parse_jats(
            '<article>'
            '<back><ref-list><ref><element-citation>'
            '<article-title>Main Title</article-title>'
            '</element-citation></ref></ref-list></back>'
            '<sub-article article-type="peer-review">'
            '<back><ref-list><ref><element-citation>'
            '<article-title>Review Title</article-title>'
            '</element-citation></ref></ref-list></back>'
            '</sub-article>'
            '</article>'
        )))
        assert sub_field_names == [frozenset({JatsSubFieldNames.REFERENCE_ARTICLE_TITLE})]

    def test_skips_a_reference_with_no_text(self):
        sub_field_names = list(iter_reference_sub_field_names(_parse_jats(
            '<article><back><ref-list>'
            '<ref><element-citation><article-title>A Title</article-title>'
            '</element-citation></ref>'
            '<ref><element-citation/></ref>'
            '</ref-list></back></article>'
        )))
        assert sub_field_names == [frozenset({JatsSubFieldNames.REFERENCE_ARTICLE_TITLE})]

    def test_yields_nothing_for_a_jats_declaring_no_references(self):
        assert not list(iter_reference_sub_field_names(_parse_jats(
            '<article><back><sec><p>Some appendix text.</p></sec></back></article>'
        )))


class TestFloatsGroup:
    def test_should_extract_table_and_figure_captions_from_floats_group(self):
        fields = _fields_by_name(_field_values_for("""
            <article>
              <body><sec><p>Body text citing Table 1.</p></sec></body>
              <floats-group>
                <table-wrap id="T1">
                  <label>Tabela 1</label>
                  <caption><p>Measures for control</p></caption>
                  <table><tr><td>cell</td></tr></table>
                </table-wrap>
                <fig id="F1">
                  <label>Figura 1</label>
                  <caption><p>Model fit</p></caption>
                </fig>
              </floats-group>
            </article>
        """))
        assert [v.text for v in fields[JatsFieldNames.FLOAT_TABLE]] == [
            'Tabela 1 Measures for control'
        ]
        assert [v.text for v in fields[JatsFieldNames.FLOAT_FIGURE]] == ['Figura 1 Model fit']

    def test_should_not_take_the_cells_of_a_float_table(self):
        fields = _fields_by_name(_field_values_for("""
            <article>
              <floats-group>
                <table-wrap id="T1">
                  <label>Tabela 1</label>
                  <caption><p>Measures</p></caption>
                  <table><tr><td>a distinctive cell value</td></tr></table>
                </table-wrap>
              </floats-group>
            </article>
        """))
        assert 'distinctive cell value' not in fields[JatsFieldNames.FLOAT_TABLE][0].text

    def test_should_not_confuse_a_body_table_with_a_float(self):
        fields = _fields_by_name(_field_values_for("""
            <article>
              <body><sec>
                <table-wrap id="T1">
                  <label>Table 1</label><caption><p>In body</p></caption>
                </table-wrap>
              </sec></body>
            </article>
        """))
        assert fields[JatsFieldNames.BODY_TABLE]
        assert not fields[JatsFieldNames.FLOAT_TABLE]


class TestContribution:
    def test_it_should_use_the_section_title_when_sec_type_is_absent(self):
        fvs = _field_values_for(
            '<article><back>'
            "<sec><title>Authors' contributions</title><p>AB wrote the paper.</p></sec>"
            '</back></article>'
        )
        assert [
            (v.field_name, v.text) for v in fvs
        ] == [
            (JatsFieldNames.CONTRIBUTION_SECTION_TITLE, "Authors' contributions"),
            (JatsFieldNames.CONTRIBUTION_SECTION_PARAGRAPH, 'AB wrote the paper.'),
        ]

    def test_it_should_not_claim_a_nested_section(self):
        fvs = _field_values_for(
            '<article><body>'
            '<sec><title>Methods</title>'
            '<sec><title>Author contributions</title><p>AB ran the model.</p></sec>'
            '</sec>'
            '</body></article>'
        )
        assert JatsFieldNames.CONTRIBUTION_SECTION_TITLE not in {
            v.field_name for v in fvs
        }

    def test_it_should_read_a_back_matter_footnote_as_a_section(self):
        fvs = _field_values_for(
            '<article><back><fn-group>'
            '<fn fn-type="con"><p><bold>Contributions:</bold></p>'
            '<p>Both authors drew the maps.</p></fn>'
            '</fn-group></back></article>'
        )
        assert [
            (v.field_name, v.text) for v in fvs
        ] == [
            (JatsFieldNames.CONTRIBUTION_SECTION_TITLE, 'Contributions:'),
            (JatsFieldNames.CONTRIBUTION_SECTION_PARAGRAPH, 'Both authors drew the maps.'),
        ]

    def test_it_should_leave_out_a_lead_in_the_paragraph_opens_with(self):
        fvs = _field_values_for(
            '<article><back><fn-group>'
            '<fn fn-type="con"><p><bold>Contributions: </bold>'
            'Both authors drew the maps.</p></fn>'
            '</fn-group></back></article>'
        )
        assert [
            (v.field_name, v.text) for v in fvs
        ] == [
            (JatsFieldNames.CONTRIBUTION_SECTION_PARAGRAPH, 'Both authors drew the maps.'),
        ]

    def test_it_should_keep_a_bold_name_that_is_the_statement(self):
        """A contribution statement sets each author's name in bold."""
        fvs = _field_values_for(
            '<article><back><fn-group>'
            '<fn fn-type="con"><p><bold>Contributions</bold></p>'
            '<p><bold>Author 1</bold> drew the maps.</p>'
            '<p><bold>Author 2</bold> counted the ferries.</p></fn>'
            '</fn-group></back></article>'
        )
        assert [
            v.text for v in fvs
            if v.field_name == JatsFieldNames.CONTRIBUTION_SECTION_PARAGRAPH
        ] == ['Author 1 drew the maps.', 'Author 2 counted the ferries.']

    def test_it_should_state_the_roles_as_one_statement_per_contrib_group(self):
        fvs = _field_values_for(
            '<article><front><article-meta><contrib-group>'
            '<contrib contrib-type="author">'
            '<name><surname>Smith</surname><given-names>Mary</given-names></name>'
            '<role content-type="http://credit.niso.org/">Methodology</role>'
            '<role content-type="http://credit.niso.org/">Validation</role>'
            '</contrib>'
            '<contrib contrib-type="author">'
            '<name><surname>Jones</surname><given-names>J.L.</given-names></name>'
            '<role content-type="http://credit.niso.org/">Supervision</role>'
            '</contrib>'
            '</contrib-group></article-meta></front></article>'
        )
        assert [
            v.text for v in fvs if v.field_name == JatsFieldNames.CONTRIBUTION_NOTE
        ] == ['Smith M: Methodology, Validation; Jones JL: Supervision']


class TestConflict:
    def test_it_should_read_an_author_note_as_a_conflict_note(self):
        fvs = _field_values_for(
            '<article><front><article-meta><author-notes>'
            '<fn fn-type="conflict"><p>No competing interests were declared.</p></fn>'
            '</author-notes></article-meta></front></article>'
        )
        assert [
            (v.field_name, v.text) for v in fvs
        ] == [
            (JatsFieldNames.CONFLICT_NOTE, 'No competing interests were declared.'),
        ]

    def test_it_should_leave_out_the_words_introducing_the_statement(self):
        fvs = _field_values_for(
            '<article><front><article-meta><author-notes>'
            '<fn fn-type="conflict"><p><bold>Competing interests: </bold>'
            'The authors own no shares in the ferry company.</p></fn>'
            '</author-notes></article-meta></front></article>'
        )
        assert [
            (v.field_name, v.text) for v in fvs
        ] == [
            (
                JatsFieldNames.CONFLICT_NOTE,
                'The authors own no shares in the ferry company.',
            ),
        ]

    def test_it_should_leave_a_correspondence_note_unlabelled(self):
        fvs = _field_values_for(
            '<article><front><article-meta><author-notes>'
            '<corresp>Write to <email>petra@example.org</email></corresp>'
            '</author-notes></article-meta></front></article>'
        )
        assert JatsFieldNames.CORRESPONDENCE in {v.field_name for v in fvs}
        assert JatsFieldNames.CONFLICT_NOTE not in {v.field_name for v in fvs}

    def test_it_should_keep_a_section_as_a_section(self):
        fvs = _field_values_for(
            '<article><back>'
            '<sec sec-type="COI-statement"><title>Competing interests</title>'
            '<p>The authors declare none.</p></sec>'
            '</back></article>'
        )
        assert [
            (v.field_name, v.text) for v in fvs
        ] == [
            (JatsFieldNames.CONFLICT_SECTION_TITLE, 'Competing interests'),
            (JatsFieldNames.CONFLICT_SECTION_PARAGRAPH, 'The authors declare none.'),
        ]


class TestCorrespondingAuthorNote:
    def test_it_should_offer_the_email_after_the_note_holding_it(self):
        """Whichever is matched last is the label the tokens keep."""
        fvs = _field_values_for(
            '<article><front><article-meta><author-notes>'
            '<corresp>Write to <email>petra@example.org</email></corresp>'
            '</author-notes></article-meta></front></article>'
        )
        fields = [v.field_name for v in fvs]
        assert fields.index(JatsFieldNames.CORRESPONDENCE) < fields.index(
            JatsFieldNames.EMAIL
        )


class TestOrcid:
    def test_offers_the_bare_identifier_where_the_page_prints_no_resolver(self):
        fvs = _field_values_for(
            '<article><front><article-meta><contrib-group><contrib>'
            '<contrib-id contrib-id-type="orcid">https://orcid.org/0000-0002-1672-9686'
            '</contrib-id></contrib></contrib-group></article-meta></front></article>'
        )
        orcid = [v for v in fvs if v.field_name == JatsFieldNames.ORCID]
        assert len(orcid) == 1
        assert orcid[0].text == 'https://orcid.org/0000-0002-1672-9686'
        assert orcid[0].fallback_text == '0000-0002-1672-9686'


class TestIdentifier:
    def test_it_should_read_the_doi_as_the_page_prints_it(self):
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<article-id pub-id-type="doi">10.1234/preprints.567</article-id>'
            '<article-id pub-id-type="archive">PPR1</article-id>'
            '</article-meta></front></article>'
        )
        assert [
            v.text for v in fvs if v.field_name == JatsFieldNames.DOI
        ] == ['https://doi.org/10.1234/preprints.567']


class TestPublicationDate:
    def test_it_should_read_the_date_as_the_version_history_prints_it(self):
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<pub-date pub-type="epub"><day>6</day><month>9</month><year>2023</year></pub-date>'
            '<pub-date pub-type="collection"><year>2022</year></pub-date>'
            '</article-meta></front></article>'
        )
        dates = [v for v in fvs if v.field_name == JatsFieldNames.PUBLICATION_DATE]
        assert [v.text for v in dates] == ['06 Sep 2023']
        assert dates[0].exact_only is True

    def test_it_should_say_nothing_for_a_date_without_a_day(self):
        fvs = _field_values_for(
            '<article><front><article-meta>'
            '<pub-date pub-type="epub"><month>9</month><year>2023</year></pub-date>'
            '</article-meta></front></article>'
        )
        assert JatsFieldNames.PUBLICATION_DATE not in {v.field_name for v in fvs}


class TestSelfCitation:
    JATS = (
        '<article>'
        '<front>'
        '<journal-meta><journal-title-group>'
        '<journal-title>Ferry Studies</journal-title>'
        '</journal-title-group></journal-meta>'
        '<article-meta>'
        '<title-group><article-title>Counting the western ferries</article-title></title-group>'
        '<contrib-group>'
        '<contrib contrib-type="author">'
        '<name><surname>Smith</surname><given-names>Mary</given-names></name></contrib>'
        '<contrib contrib-type="author">'
        '<name><surname>Jones</surname><given-names>J.L.</given-names></name></contrib>'
        '<contrib contrib-type="author">'
        '<name><surname>Brown</surname><given-names>Bob</given-names></name></contrib>'
        '<contrib contrib-type="author">'
        '<name><surname>Green</surname><given-names>Carol</given-names></name></contrib>'
        '</contrib-group>'
        '<volume>4</volume><elocation-id>266</elocation-id>'
        '<pub-date pub-type="epub"><day>3</day><month>5</month><year>2024</year></pub-date>'
        '{extra}'
        '</article-meta></front></article>'
    )

    def test_it_should_name_four_authors_and_where_it_appeared(self):
        fvs = _field_values_for(self.JATS.format(extra=''))
        assert [
            (v.sub_field_name, v.text) for v in fvs
            if v.field_name == JatsFieldNames.SELF_CITATION
        ] == [
            (None, 'Smith M, Jones JL, Brown B, Green C Counting the western ferries'),
            (JatsSubFieldNames.SELF_CITATION_SOURCE, 'Ferry Studies 2024, 4:266'),
        ]

    def test_it_should_name_three_of_five_authors(self):
        fvs = _field_values_for(self.JATS.replace(
            '</contrib-group>',
            '<contrib contrib-type="author">'
            '<name><surname>White</surname><given-names>Dave</given-names></name>'
            '</contrib></contrib-group>',
        ).format(extra=''))
        assert [
            v.text for v in fvs
            if v.field_name == JatsFieldNames.SELF_CITATION and v.sub_field_name is None
        ] == ['Smith M, Jones JL, Brown B Counting the western ferries']

    def test_it_should_say_nothing_where_the_metadata_is_incomplete(self):
        fvs = _field_values_for(
            self.JATS.format(extra='').replace(
                '<volume>4</volume>', ''
            )
        )
        assert JatsFieldNames.SELF_CITATION not in {v.field_name for v in fvs}


class TestManuscriptType:
    def test_it_should_read_the_heading_subject_group(self):
        fvs = _field_values_for(
            '<article><front><article-meta><article-categories>'
            '<subj-group subj-group-type="heading"><subject>Method Article</subject></subj-group>'
            '<subj-group><subject>Articles</subject></subj-group>'
            '</article-categories></article-meta></front></article>'
        )
        assert [
            v.text for v in fvs if v.field_name == JatsFieldNames.MANUSCRIPT_TYPE
        ] == ['Method Article']


class TestTheNameAPageShortens:
    """An author declared with more than one given name is offered shortened too."""

    @staticmethod
    def _values(given: str, surname: str):
        root = etree.fromstring(f'''
            <article><front><article-meta><contrib-group>
              <contrib contrib-type="author"><name>
                <surname>{surname}</surname><given-names>{given}</given-names>
              </name></contrib>
            </contrib-group></article-meta></front></article>
        '''.encode('utf-8'))
        return [
            value for value in JatsFieldExtractor().iter_field_values(root)
            if value.sub_field_name == JatsSubFieldNames.AUTHOR_NAME
        ]

    def test_the_middle_names_become_initials(self):
        values = self._values('Mary Jane', 'Doe')
        assert [value.shortened_texts for value in values] == [
            ('Mary J. Doe', 'Mary Doe', 'Doe MJ')
        ]

    def test_a_name_of_two_parts_is_still_offered_surname_first(self):
        values = self._values('Mary', 'Doe')
        assert [value.shortened_texts for value in values] == [('Doe M',)]

    def test_a_name_with_no_surname_is_not_shortened(self):
        values = self._values('Mary', '')
        assert [value.shortened_texts for value in values] == [()]


class TestTheReviewersAPlatformNames:
    """Who reviewed the article, from the reports an open platform files."""

    @staticmethod
    def _values(reports_xml: str):
        root = etree.fromstring(
            f'<article><front><article-meta/></front>{reports_xml}</article>'.encode('utf-8')
        )
        return [
            (value.field_name, value.text)
            for value in JatsFieldExtractor().iter_field_values(root)
            if value.field_name in (
                JatsFieldNames.REVIEWER, JatsFieldNames.REVIEWER_AFF
            )
        ]

    REPORT = '''
        <sub-article article-type="reviewer-report">
          <front-stub>
            <contrib-group><contrib><name>
              <surname>Doe</surname><given-names>Mary Jane</given-names>
            </name></contrib></contrib-group>
            <aff><label>1</label>Example Institute, Exampleton, Exampleland</aff>
          </front-stub>
          <body/>
        </sub-article>
    '''

    def test_the_name_is_given_first_as_the_panel_sets_it(self):
        assert self._values(self.REPORT) == [
            (JatsFieldNames.REVIEWER, 'Mary Jane Doe'),
            (JatsFieldNames.REVIEWER_AFF, 'Example Institute, Exampleton, Exampleland'),
        ]

    def test_a_reply_filed_inside_a_report_is_not_a_reviewer(self):
        # The platform files the authors' answer as a sub-article of the report
        # it answers, and its contributor is an author of the article.
        with_reply = self.REPORT.replace('<body/>', '''<body/>
          <sub-article article-type="reply">
            <front-stub><contrib-group><contrib><name>
              <surname>Roe</surname><given-names>John</given-names>
            </name></contrib></contrib-group></front-stub>
          </sub-article>''')
        assert ('reviewer', 'John Roe') not in self._values(with_reply)

    def test_a_reviewer_of_two_versions_is_offered_once(self):
        assert self._values(self.REPORT + self.REPORT) == self._values(self.REPORT)


class TestCorrespondenceBlockValues:
    """What a correspondence block declares beyond the name and the email."""

    CORRESP = (
        '<article><front><article-meta><author-notes>'
        '<corresp>Correspondence: <institution>Example University</institution>,'
        ' <addr-line>1 Example Road, Exampleton</addr-line>.'
        ' <phone>(00) 0000-0000</phone>'
        ' <email>someone@example.org</email></corresp>'
        '</author-notes></article-meta></front></article>'
    )

    def _values(self, xml: str):
        return {
            value.field_name: value.text
            for value in _field_values_for(xml)
            if value.field_name in {
                JatsFieldNames.CORRESP_AFF,
                JatsFieldNames.CORRESP_ADDRESS,
                JatsFieldNames.CORRESP_PHONE,
            }
        }

    def test_the_institution_address_and_telephone_are_each_a_value(self):
        assert self._values(self.CORRESP) == {
            JatsFieldNames.CORRESP_AFF: 'Example University',
            JatsFieldNames.CORRESP_ADDRESS: '1 Example Road, Exampleton',
            JatsFieldNames.CORRESP_PHONE: '(00) 0000-0000',
        }

    def test_a_block_the_deposit_holds_as_prose_declares_none_of_them(self):
        prose = (
            '<article><front><article-meta><author-notes>'
            '<corresp>Correspondence: Example University, 1 Example Road,'
            ' Exampleton. (00) 0000-0000</corresp>'
            '</author-notes></article-meta></front></article>'
        )
        assert self._values(prose) == {}

    def test_the_block_is_still_offered_whole_to_the_region(self):
        notes = [
            value.text for value in _field_values_for(self.CORRESP)
            if value.field_name == JatsFieldNames.CORRESPONDENCE
        ]
        assert len(notes) == 1
        assert 'Example University' in notes[0]


class TestATranslationOfTheArticle:
    """A `sub-article` the deposit marks as a translation is the article again."""

    XML = (
        '<article>'
        '<front><article-meta><title-group>'
        '<article-title>The article as the journal prints it</article-title>'
        '</title-group></article-meta></front>'
        '<sub-article article-type="translation">'
        '<front-stub><title-group>'
        '<article-title>The article in another language</article-title>'
        '</title-group></front-stub>'
        '<body><sec><title>A section of the translation</title>'
        '<p>The argument of it, translated.</p></sec></body>'
        '<back><fn-group><fn><p>1 From the original: a note the translator wrote.</p>'
        '</fn></fn-group></back>'
        '</sub-article>'
        '</article>'
    )

    def test_its_title_is_the_article_s_own_field(self):
        titles = [
            v.text for v in _field_values_for(self.XML)
            if v.field_name == JatsFieldNames.TITLE
        ]
        assert 'The article in another language' in titles

    def test_the_translator_s_note_is_a_back_footnote(self):
        notes = [
            v.text for v in _field_values_for(self.XML)
            if v.field_name == JatsFieldNames.BACK_FOOTNOTE
        ]
        assert notes == ['1 From the original: a note the translator wrote.']

    def test_its_body_is_the_article_s_own_field(self):
        body = [
            v.text for v in _field_values_for(self.XML)
            if v.field_name in (
                JatsFieldNames.BODY_SECTION_TITLE,
                JatsFieldNames.BODY_SECTION_PARAGRAPH,
            )
        ]
        assert body == [
            'A section of the translation', 'The argument of it, translated.',
        ]


class TestASubjectClassification:
    """A classification the publisher files among the footnotes."""

    @staticmethod
    def _fields_of(note: str):
        return _fields_by_name(_field_values_for(
            '<article><back><fn-group>'
            f'<fn><p>{note}</p></fn>'
            '</fn-group></back></article>'
        ))

    def test_it_is_not_read_as_a_footnote(self):
        fields = self._fields_of('JEL Classification: D15, D91.')
        assert fields[JatsFieldNames.SUBJECT_CLASSIFICATION]
        assert not fields[JatsFieldNames.BACK_FOOTNOTE]

    def test_a_note_that_names_no_scheme_is_a_footnote(self):
        fields = self._fields_of('1 The classification used here: see Table 3.')
        assert fields[JatsFieldNames.BACK_FOOTNOTE]
        assert not fields[JatsFieldNames.SUBJECT_CLASSIFICATION]


class TestTitlePageRepeatedInTheBody:
    """A deposit that carries the title page inside `<body>` as well."""

    @staticmethod
    def _article(opening_paragraphs, title='Herons of the northern marshes'):
        body = ''.join(f'<p>{text}</p>' for text in opening_paragraphs)
        return (
            '<article>'
            '<front><article-meta><title-group>'
            f'<article-title>{title}</article-title>'
            '</title-group>'
            '<aff>Varanger Institute of Marsh Ecology</aff>'
            '<abstract><p>The heron count on the Varanger marshes was repeated '
            'over four seasons. Numbers fell in every season but the last.</p>'
            '</abstract>'
            '</article-meta></front>'
            f'<body>{body}<p>The marsh was walked on four mornings of each '
            'season, and every bird standing in open water was counted.</p>'
            '</body></article>'
        )

    def test_the_repeated_title_page_is_not_body(self):
        values = _field_values_for(self._article([
            'Original Article',
            'Herons of the northern marshes',
            'A Nilsson, B Olsen',
            'Varanger Institute of Marsh Ecology, Varanger.',
            'The heron count on the Varanger marshes was repeated over four '
            'seasons.',
        ]))
        paragraphs = [
            v.text for v in values
            if v.field_name == JatsFieldNames.BODY_SECTION_PARAGRAPH
        ]
        assert paragraphs == [
            'The marsh was walked on four mornings of each season, and every '
            'bird standing in open water was counted.'
        ]

    def test_a_body_that_opens_with_its_own_words_keeps_them(self):
        values = _field_values_for(self._article([
            'Numbers fell in every season but the last, which is what this '
            'paper sets out to explain.',
        ]))
        paragraphs = [
            v.text for v in values
            if v.field_name == JatsFieldNames.BODY_SECTION_PARAGRAPH
        ]
        assert len(paragraphs) == 2


class TestReferenceOrganisationAuthor:
    def test_is_a_collaboration_where_the_deposit_says_so(self):
        assert _sub_field_by_text(
            '<element-citation publication-type="journal">'
            '<person-group person-group-type="author">'
            '<collab collab-type="collaboration">Example Fern Consortium</collab>'
            '</person-group>'
            '<article-title>Ferns of the north</article-title><source>Fern Journal</source>'
            '</element-citation>'
        )['Example Fern Consortium'] == JatsSubFieldNames.REFERENCE_COLLABORATION

    def test_is_the_publisher_of_a_journal_article_otherwise(self):
        assert _sub_field_by_text(
            '<element-citation publication-type="journal">'
            '<collab>Example Ministry of Ferns</collab>'
            '<article-title>Ferns of the north</article-title><source>Fern Journal</source>'
            '</element-citation>'
        )['Example Ministry of Ferns'] == JatsSubFieldNames.REFERENCE_ORGANISATION

    def test_is_the_publisher_of_a_web_page(self):
        assert _sub_field_by_text(
            '<element-citation publication-type="web">'
            '<collab>Example Ministry of Ferns [Internet]</collab>'
            '<source>Fern counts dashboard</source></element-citation>'
        ) == {
            'Example Ministry of Ferns': JatsSubFieldNames.REFERENCE_ORGANISATION,
            'Fern counts dashboard': JatsSubFieldNames.REFERENCE_BOOK_TITLE,
        }

    def test_is_not_an_editor(self):
        assert 'Example Fern Society' not in _sub_field_by_text(
            '<element-citation publication-type="book">'
            '<person-group person-group-type="editor">'
            '<collab>Example Fern Society</collab></person-group>'
            '<source>A field guide to lichens</source></element-citation>'
        )


class TestReferenceWeb:
    def test_takes_a_link_set_without_its_scheme_or_with_it_misspelt(self):
        assert _sub_field_by_text(
            '<element-citation xmlns:xlink="http://www.w3.org/1999/xlink" publication-type="web">'
            '<source>Fern counts</source><comment>'
            '<ext-link ext-link-type="uri" xlink:href="http://www.example.org">'
            'www.example.org</ext-link> '
            '<ext-link ext-link-type="uri" xlink:href="https://example.org/ferns">'
            'ttps://example.org/ferns</ext-link></comment></element-citation>'
        ) == {
            'Fern counts': JatsSubFieldNames.REFERENCE_BOOK_TITLE,
            'www.example.org': JatsSubFieldNames.REFERENCE_WEB,
            'ttps://example.org/ferns': JatsSubFieldNames.REFERENCE_WEB,
        }
