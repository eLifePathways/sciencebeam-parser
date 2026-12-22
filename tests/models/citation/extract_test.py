import logging
from typing import List, Optional, Tuple

import pytest

from sciencebeam_parser.document.layout_document import (
    LayoutBlock,
    LayoutDocument,
    LayoutLine,
    LayoutLink,
    LayoutPageCoordinates
)
from sciencebeam_parser.document.semantic_document import (
    NonWhitespaceSpan,
    SemanticDate,
    SemanticExternalIdentifier,
    SemanticExternalIdentifierTypes,
    SemanticExternalUrl,
    SemanticInvalidReference,
    SemanticIssue,
    SemanticBookTitle,
    SemanticJournal,
    SemanticLabel,
    SemanticLocation,
    SemanticNote,
    SemanticPageRange,
    SemanticPublisher,
    SemanticRawAuthors,
    SemanticRawEditors,
    SemanticRawReference,
    SemanticRawReferenceText,
    SemanticReference,
    SemanticTitle,
    SemanticVolume
)
from sciencebeam_parser.utils.tokenizer import get_subdigit_tokenized_tokens
from sciencebeam_parser.models.citation.extract import (
    CitationSemanticExtractor,
    ReferenceDoisMode,
    ReferenceTitlesMode,
    parse_page_range,
    parse_web,
    parse_pubnum,
    parse_date
)


LOGGER = logging.getLogger(__name__)


PII_1 = 'S0123-1234(11)01234-5'


class TestParsePageRange:
    def test_should_parse_page_range_from_to(self):
        page_range = parse_page_range(LayoutBlock.for_text('12-15'))
        assert page_range.from_page == '12'
        assert page_range.to_page == '15'

    def test_should_ignore_spaces(self):
        page_range = parse_page_range(LayoutBlock.for_text(' 12 - 15 '))
        assert page_range.from_page == '12'
        assert page_range.to_page == '15'

    @pytest.mark.parametrize(
        'separator', ['\u2010', '\u2011', '\u2012', '\u2013', '\u2014', '\u2015', '\u2212']
    )
    def test_should_parse_page_range_with_any_dash(self, separator: str):
        page_range = parse_page_range(LayoutBlock.for_text(f'309{separator}321'))
        assert page_range.from_page == '309'
        assert page_range.to_page == '321'

    @pytest.mark.parametrize('separator', ['--', '---', '-----', ' -- ', '\u00ad-'])
    def test_should_parse_page_range_with_a_run_of_dashes(self, separator: str):
        page_range = parse_page_range(LayoutBlock.for_text(f'1423{separator}4'))
        assert page_range.from_page == '1423'
        assert page_range.to_page == '1424'
        assert page_range.from_page_span == NonWhitespaceSpan(0, 4)
        to_start = 4 + len(separator.strip())
        assert page_range.to_page_span == NonWhitespaceSpan(to_start, to_start + 1)

    @pytest.mark.parametrize('page_range_text, from_page, to_page', [
        ('727 733', '727', '733'),
        ('e99 e101', 'e99', 'e101'),
        ('1259 67', '1259', '1267')
    ])
    def test_should_parse_two_page_numbers_with_only_a_space_between_them(
        self, page_range_text: str, from_page: str, to_page: str
    ):
        page_range = parse_page_range(LayoutBlock.for_text(page_range_text))
        assert (page_range.from_page, page_range.to_page) == (from_page, to_page)
        assert page_range.from_page_span == NonWhitespaceSpan(0, len(from_page))

    @pytest.mark.parametrize('page_range_text', ['123 p', '200 pp', '075039 (22pp)', '1 KB 256'])
    def test_should_not_parse_a_page_count_as_a_range(self, page_range_text: str):
        page_range = parse_page_range(LayoutBlock.for_text(page_range_text))
        assert page_range.from_page is None
        assert page_range.to_page is None

    def test_should_parse_page_range_with_en_dash_and_spaces(self):
        page_range = parse_page_range(LayoutBlock.for_text('309 \u2013 321'))
        assert page_range.from_page == '309'
        assert page_range.to_page == '321'

    def test_should_complete_end_page(self):
        page_range = parse_page_range(LayoutBlock.for_text('1234-56'))
        assert page_range.from_page == '1234'
        assert page_range.to_page == '1256'

    def test_should_complete_end_page_after_en_dash(self):
        page_range = parse_page_range(LayoutBlock.for_text('1234\u201356'))
        assert page_range.from_page == '1234'
        assert page_range.to_page == '1256'

    def test_should_give_where_each_page_is_set_in_a_shortened_range(self):
        page_range = parse_page_range(LayoutBlock.for_text('1234 - 56'))
        assert page_range.from_page_span == NonWhitespaceSpan(0, 4)
        assert page_range.to_page_span == NonWhitespaceSpan(5, 7)

    def test_should_leave_a_label_and_trailing_full_stop_outside_the_page_spans(self):
        page_range = parse_page_range(LayoutBlock.for_text('pp. 12-34.'))
        assert page_range.from_page_span == NonWhitespaceSpan(3, 5)
        assert page_range.to_page_span == NonWhitespaceSpan(6, 8)

    @pytest.mark.parametrize('text', [
        'pp. 123-145.', 'p 123 - 145', 'P. 123-145', 'p123-145', 'pp123-45', 'p123-p145'
    ])
    def test_should_leave_a_label_out_of_the_pages(self, text: str):
        page_range = parse_page_range(LayoutBlock.for_text(text))
        assert page_range.from_page == '123'
        assert page_range.to_page == '145'

    def test_should_leave_a_label_set_against_the_number_outside_the_page_spans(self):
        page_range = parse_page_range(LayoutBlock.for_text('p123-p145'))
        assert page_range.from_page_span == NonWhitespaceSpan(1, 4)
        assert page_range.to_page_span == NonWhitespaceSpan(6, 9)

    @pytest.mark.parametrize('text, from_page, to_page', [
        ('e123-e145', 'e123', 'e145'),
        ('S12-S19', 'S12', 'S19'),
        ('P06007-P06020', 'P06007', 'P06020'),
        ('app1-app9', 'app1', 'app9'),
    ])
    def test_should_keep_a_prefix_that_is_part_of_the_page(
        self, text: str, from_page: str, to_page: str
    ):
        page_range = parse_page_range(LayoutBlock.for_text(text))
        assert page_range.from_page == from_page
        assert page_range.to_page == to_page

    def test_should_complete_end_page_after_a_label(self):
        page_range = parse_page_range(LayoutBlock.for_text('p. 1234 - 56'))
        assert page_range.from_page == '1234'
        assert page_range.to_page == '1256'

    def test_should_leave_a_unit_after_the_end_page_out_of_it(self):
        page_range = parse_page_range(LayoutBlock.for_text('208 - 227 p'))
        assert page_range.to_page == '227'

    def test_should_give_no_end_page_span_for_a_range_without_an_end(self):
        page_range = parse_page_range(LayoutBlock.for_text('1234-'))
        assert page_range.from_page_span == NonWhitespaceSpan(0, 4)
        assert page_range.to_page_span is None

    def test_should_give_no_spans_for_a_single_page_number(self):
        page_range = parse_page_range(LayoutBlock.for_text('12'))
        assert page_range.from_page_span is None
        assert page_range.to_page_span is None

    def test_should_parse_single_page_number(self):
        page_range = parse_page_range(LayoutBlock.for_text('12'))
        assert page_range.from_page is None
        assert page_range.to_page is None


class TestParseWeb:
    def test_should_parse_url(self):
        external_url = parse_web(LayoutBlock.for_text('http://host/path'))
        assert isinstance(external_url, SemanticExternalUrl)
        assert external_url.value == 'http://host/path'

    def test_should_remove_spaces(self):
        external_url = parse_web(LayoutBlock.for_text('http : // host / path'))
        assert external_url.value == 'http://host/path'

    def test_should_detect_doi_url(self):
        external_identifier = parse_web(LayoutBlock.for_text('http://doi.org/10.1234/test'))
        assert isinstance(external_identifier, SemanticExternalIdentifier)
        assert external_identifier.external_identifier_type == SemanticExternalIdentifierTypes.DOI
        assert external_identifier.value == '10.1234/test'

    def test_should_give_where_a_doi_url_sets_the_doi(self):
        external_identifier = parse_web(LayoutBlock.for_text('https://doi.org/10.1234/fern'))
        assert isinstance(external_identifier, SemanticExternalIdentifier)
        assert external_identifier.value_span == NonWhitespaceSpan(16, 28)


class TestParsePubNum:
    def test_should_use_none_type_for_unknown_pattern(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('xyz'))
        assert external_identifier.external_identifier_type is None
        assert external_identifier.value == 'xyz'

    def test_should_join_a_doi_broken_across_lines(self):
        external_identifier = parse_pubnum(LayoutBlock(lines=[
            LayoutLine.for_text('doi: 10.1234/fern.'),
            LayoutLine.for_text('2001')
        ]))
        assert external_identifier.value == '10.1234/fern.2001'

    def test_should_detect_doi_with_label(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('doi: 10.1234/test'))
        assert external_identifier.external_identifier_type == SemanticExternalIdentifierTypes.DOI
        assert external_identifier.value == '10.1234/test'

    def test_should_detect_doi_without_label(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('10.1234/test'))
        assert external_identifier.external_identifier_type == SemanticExternalIdentifierTypes.DOI
        assert external_identifier.value == '10.1234/test'

    def test_should_end_the_doi_before_a_further_link(self):
        external_identifier = parse_pubnum(
            LayoutBlock.for_text('doi: 10.1234/fern http://ferns.test/map')
        )
        assert external_identifier.value == '10.1234/fern'

    def test_should_drop_a_closing_bracket_after_the_doi(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('(doi: 10.1234/fern)'))
        assert external_identifier.value == '10.1234/fern'

    def test_should_detect_pmid_with_pmid_colon_label(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('PMID: 1234567'))
        assert external_identifier.external_identifier_type == SemanticExternalIdentifierTypes.PMID
        assert external_identifier.value == '1234567'

    def test_should_detect_pmid_with_pmid_label_without_colon_and_space(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('PMID1234567'))
        assert external_identifier.external_identifier_type == SemanticExternalIdentifierTypes.PMID
        assert external_identifier.value == '1234567'

    def test_should_detect_pmid_with_a_label_in_any_case(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('PMid:13271655.'))
        assert external_identifier.external_identifier_type == SemanticExternalIdentifierTypes.PMID
        assert external_identifier.value == '13271655'

    def test_should_detect_pmid_with_pubmed_colon_label(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('PubMed: 1234567'))
        assert external_identifier.external_identifier_type == SemanticExternalIdentifierTypes.PMID
        assert external_identifier.value == '1234567'

    def test_should_detect_pmid_with_pubmedid_colon_label(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('PubMedID: 1234567'))
        assert external_identifier.external_identifier_type == SemanticExternalIdentifierTypes.PMID
        assert external_identifier.value == '1234567'

    def test_should_detect_pmcids_with_pmc_prefix(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('PMC1234567'))
        assert external_identifier.external_identifier_type == SemanticExternalIdentifierTypes.PMCID
        assert external_identifier.value == 'PMC1234567'

    def test_should_detect_pmcids_with_double_pmc_prefix(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('PMCPMC1234567'))
        assert external_identifier.external_identifier_type == SemanticExternalIdentifierTypes.PMCID
        assert external_identifier.value == 'PMC1234567'

    def test_should_detect_pmcids_with_pmc_prefix_and_label(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('PubMed Central: PMC1234567'))
        assert external_identifier.external_identifier_type == SemanticExternalIdentifierTypes.PMCID
        assert external_identifier.value == 'PMC1234567'

    def test_should_parse_arxiv_with_arxiv_colon_label(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('arXiv: 0706.0001'))
        assert external_identifier.external_identifier_type == SemanticExternalIdentifierTypes.ARXIV
        assert external_identifier.value == '0706.0001'

    def test_should_parse_arxiv_with_old_arxiv_id(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('arXiv: math.GT/0309136'))
        assert external_identifier.external_identifier_type == SemanticExternalIdentifierTypes.ARXIV
        assert external_identifier.value == 'math.GT/0309136'

    def test_should_parse_pii_without_label(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text(PII_1))
        assert external_identifier.external_identifier_type == SemanticExternalIdentifierTypes.PII
        assert external_identifier.value == PII_1

    def test_should_parse_pii_with_pii_colon_label(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('pii: ' + PII_1))
        assert external_identifier.external_identifier_type == SemanticExternalIdentifierTypes.PII
        assert external_identifier.value == PII_1

    def test_should_parse_pii_with_pii_square_brackets_suffix(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text(PII_1 + ' [pii]'))
        assert external_identifier.external_identifier_type == SemanticExternalIdentifierTypes.PII
        assert external_identifier.value == PII_1


class TestParsePubNumValueSpan:
    def test_should_give_where_a_doi_is_set_after_its_label(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('doi: 10.1234/fern.'))
        assert external_identifier.value_span == NonWhitespaceSpan(4, 16)

    def test_should_give_where_a_doi_broken_across_lines_is_set(self):
        external_identifier = parse_pubnum(LayoutBlock(lines=[
            LayoutLine.for_text('doi: 10.1234/fern.'),
            LayoutLine.for_text('2001')
        ]))
        assert external_identifier.value_span == NonWhitespaceSpan(4, 21)

    def test_should_give_where_a_pmid_is_set_after_its_label(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('PMID: 1234567'))
        assert external_identifier.value_span == NonWhitespaceSpan(5, 12)

    def test_should_give_where_a_pmcid_is_set_after_a_repeated_prefix(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('PMCPMC1234567'))
        assert external_identifier.value_span == NonWhitespaceSpan(3, 13)

    def test_should_give_where_an_arxiv_id_is_set_after_its_label(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('arXiv: math.GT/0309136'))
        assert external_identifier.value_span == NonWhitespaceSpan(6, 21)

    def test_should_give_where_a_pii_is_set_before_its_suffix(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text(PII_1 + ' [pii]'))
        assert external_identifier.value_span == NonWhitespaceSpan(0, len(PII_1))

    def test_should_give_the_whole_field_as_the_span_of_an_unknown_identifier(self):
        external_identifier = parse_pubnum(LayoutBlock.for_text('xy z'))
        assert external_identifier.value_span == NonWhitespaceSpan(0, 3)


class TestParseDate:
    def test_should_parse_invalid_value(self):
        semantic_date = parse_date(LayoutBlock.for_text('xyz'))
        assert semantic_date.get_text() == 'xyz'
        assert semantic_date.year is None

    def test_should_parse_four_digit_year(self):
        semantic_date = parse_date(LayoutBlock.for_text('1991'))
        assert semantic_date.get_text() == '1991'
        assert semantic_date.year == 1991

    def test_should_give_where_the_year_is_set_after_a_season(self):
        semantic_date = parse_date(LayoutBlock.for_text('Autumn 2018'))
        assert semantic_date.year_span == NonWhitespaceSpan(6, 10)

    def test_should_give_where_the_year_is_set_before_a_letter(self):
        semantic_date = parse_date(LayoutBlock.for_text('2016b'))
        assert semantic_date.year_span == NonWhitespaceSpan(0, 4)

    def test_should_give_no_year_span_without_a_year(self):
        assert parse_date(LayoutBlock.for_text('xyz')).year_span is None

    def test_should_parse_four_digit_year_in_iso_date(self):
        semantic_date = parse_date(LayoutBlock.for_text('1991-01-01'))
        assert semantic_date.get_text() == '1991-01-01'
        assert semantic_date.year == 1991


GROBID_REFERENCE_FIELDS = ['title', 'journal', 'book_title', 'authors', 'collaboration', 'doi']


def _identifiers_of(
    *entity_tokens: Tuple[str, str]
) -> List[Tuple[Optional[str], Optional[str]]]:
    ref = next(iter(CitationSemanticExtractor().iter_semantic_content_for_entity_blocks([
        (name, LayoutBlock.for_text(text)) for name, text in entity_tokens
    ])))
    assert isinstance(ref, SemanticReference)
    return [
        (
            semantic_content.external_identifier_type
            if isinstance(semantic_content, SemanticExternalIdentifier)
            else 'url',
            semantic_content.value
        )
        for semantic_content in ref
        if isinstance(semantic_content, (SemanticExternalIdentifier, SemanticExternalUrl))
    ]


class TestSplitIdentifiers:
    def test_should_split_a_pmid_from_a_doi_url_before_it(self):
        assert _identifiers_of(
            ('<web>', 'https://doi.org/10.1234/fern PMID: 12345678')
        ) == [
            (SemanticExternalIdentifierTypes.DOI, '10.1234/fern'),
            (SemanticExternalIdentifierTypes.PMID, '12345678')
        ]

    def test_should_split_a_doi_from_a_pmid_before_it(self):
        assert _identifiers_of(('<pubnum>', 'PMID: 12345678 doi:10.1234/fern')) == [
            (SemanticExternalIdentifierTypes.PMID, '12345678'),
            (SemanticExternalIdentifierTypes.DOI, '10.1234/fern')
        ]

    @pytest.mark.parametrize('text', [
        'PMID: 12345678; PMCID: PMC1234567',
        'PMID: 12345678 PMCID: PMC1234567'
    ])
    def test_should_split_a_pmcid_from_a_pmid(self, text: str):
        assert _identifiers_of(('<pubnum>', text)) == [
            (SemanticExternalIdentifierTypes.PMID, '12345678'),
            (SemanticExternalIdentifierTypes.PMCID, 'PMC1234567')
        ]

    def test_should_split_a_pmid_from_a_pubmed_url_before_it(self):
        assert _identifiers_of(
            ('<web>', 'https://pubmed.ncbi.nlm.nih.gov/12345678/ PMID: 12345678')
        ) == [
            ('url', 'https://pubmed.ncbi.nlm.nih.gov/12345678/'),
            (SemanticExternalIdentifierTypes.PMID, '12345678')
        ]

    def test_should_not_split_a_doi_broken_before_its_digits(self):
        assert _identifiers_of(('<pubnum>', 'doi:10.1097/ALN. 0000000000001660')) == [
            (SemanticExternalIdentifierTypes.DOI, '10.1097/ALN.0000000000001660')
        ]

    def test_should_keep_a_pubmed_label_with_the_identifier_after_it(self):
        assert _identifiers_of((
            '<pubnum>', 'PubMed PMID: 25296721; PubMed Central PMCID: PMC4213456'
        )) == [
            (SemanticExternalIdentifierTypes.PMID, '25296721'),
            (SemanticExternalIdentifierTypes.PMCID, 'PMC4213456')
        ]

    def test_should_split_a_labelled_pmid_from_a_doi_before_it(self):
        assert _parts_of(('<pubnum>', 'doi:10.1234/fern PubMed PMID: 12345678')) == [
            (SemanticExternalIdentifierTypes.DOI, 'doi:10.1234/fern'),
            (SemanticExternalIdentifierTypes.PMID, 'PubMed PMID: 12345678')
        ]

    def test_should_not_split_a_pmid_from_its_label(self):
        assert _identifiers_of(('<pubnum>', 'PubMed ID: 12345678')) == [
            (SemanticExternalIdentifierTypes.PMID, '12345678')
        ]


def _parts_of(*entity_tokens: Tuple[str, str]) -> List[Tuple[str, str]]:
    ref = next(iter(CitationSemanticExtractor().iter_semantic_content_for_entity_blocks([
        (name, LayoutBlock.for_text(text)) for name, text in entity_tokens
    ])))
    assert isinstance(ref, SemanticReference)
    return [
        (
            str(semantic_content.external_identifier_type)
            if isinstance(semantic_content, SemanticExternalIdentifier)
            else type(semantic_content).__name__,
            semantic_content.get_text()
        )
        for semantic_content in ref
    ]


class TestPubMedIdentifiersFromUnlabelledText:
    @pytest.mark.parametrize('text,identifier_text', [
        ('. [PubMed: 25667170]', 'PubMed: 25667170'),
        ('. PubMed PMID: 25296721.', 'PMID: 25296721'),
        ('. PMid:13271655.', 'PMid:13271655'),
        ('. PubMed ID: 25296721', 'PubMed ID: 25296721')
    ])
    def test_should_find_a_labelled_pmid(self, text: str, identifier_text: str):
        assert _identifiers_of(('<title>', 'Ferns'), ('O', text)) == [
            (SemanticExternalIdentifierTypes.PMID, identifier_text.rsplit(':', 1)[-1].strip())
        ]
        assert (SemanticExternalIdentifierTypes.PMID, identifier_text) in _parts_of(
            ('<title>', 'Ferns'), ('O', text)
        )

    def test_should_keep_the_text_around_the_identifier_as_notes(self):
        assert _parts_of(('<title>', 'Ferns'), ('O', '. [PubMed: 25667170] Free text')) == [
            ('SemanticTitle', 'Ferns'),
            ('SemanticNote', '. ['),
            (SemanticExternalIdentifierTypes.PMID, 'PubMed: 25667170'),
            ('SemanticNote', '] Free text')
        ]

    def test_should_find_a_pmid_in_text_labelled_other(self):
        assert _identifiers_of(('<title>', 'Ferns'), ('<other>', '. PMID: 12345678.')) == [
            (SemanticExternalIdentifierTypes.PMID, '12345678')
        ]

    def test_should_find_a_pmcid_split_from_its_digits(self):
        layout_block = LayoutBlock.for_tokens(list(LayoutDocument.for_blocks([
            LayoutBlock.for_text('. PMCID: PMC1234567.')
        ]).retokenize(tokenize_fn=get_subdigit_tokenized_tokens).iter_all_tokens()))
        assert [token.text for token in layout_block.iter_all_tokens()][3:5] == [
            'PMC', '1234567'
        ]
        ref = next(iter(CitationSemanticExtractor().iter_semantic_content_for_entity_blocks([
            ('<title>', LayoutBlock.for_text('Ferns')), ('O', layout_block)
        ])))
        assert isinstance(ref, SemanticReference)
        assert [
            (semantic_content.external_identifier_type, semantic_content.value)
            for semantic_content in ref.iter_by_type(SemanticExternalIdentifier)
        ] == [(SemanticExternalIdentifierTypes.PMCID, 'PMC1234567')]

    def test_should_find_a_pmid_and_a_pmcid(self):
        assert _identifiers_of(
            ('<title>', 'Ferns'), ('O', '. PMID: 12345678; PMCID: PMC1234567.')
        ) == [
            (SemanticExternalIdentifierTypes.PMID, '12345678'),
            (SemanticExternalIdentifierTypes.PMCID, 'PMC1234567')
        ]

    def test_should_not_add_a_pmid_where_the_model_labelled_one(self):
        assert _identifiers_of(
            ('<pubnum>', 'PMID: 12345678'), ('O', '. PubMed: 87654321')
        ) == [(SemanticExternalIdentifierTypes.PMID, '12345678')]

    @pytest.mark.parametrize('text', [
        'PubMed Abstract',
        'https://pubmed.ncbi.nlm.nih.gov/25667170/',
        'Retrieved from PubMed 2019',
        '25667170'
    ])
    def test_should_not_take_a_number_without_a_label_before_it(self, text: str):
        assert not _identifiers_of(('<title>', 'Ferns'), ('O', text))

    def test_should_only_search_unlabelled_text(self):
        assert not _identifiers_of(('<title>', 'PMID: 12345678 and ferns'))


class TestReferenceSegmenterSemanticExtractor:
    def test_should_extract_single_raw_reference(self):
        semantic_content_list = list(
            CitationSemanticExtractor().iter_semantic_content_for_entity_blocks([
                ('<author>', LayoutBlock.for_text('Author 1')),
                ('<editor>', LayoutBlock.for_text('Editor 1')),
                ('<title>', LayoutBlock.for_text('Title 1')),
                ('<journal>', LayoutBlock.for_text('Journal 1')),
                ('<volume>', LayoutBlock.for_text('Volume 1')),
                ('<issue>', LayoutBlock.for_text('Issue 1')),
                ('<pages>', LayoutBlock.for_text('12-15')),
                ('<publisher>', LayoutBlock.for_text('Publisher 1')),
                ('<location>', LayoutBlock.for_text('Location 1')),
                ('<web>', LayoutBlock.for_text('http : // host / path')),
                ('<pubnum>', LayoutBlock.for_text('doi: 10.1234/test')),
                ('<date>', LayoutBlock.for_text('1991'))
            ])
        )
        assert len(semantic_content_list) == 1
        ref = semantic_content_list[0]
        assert isinstance(ref, SemanticReference)
        assert ref.view_by_type(SemanticRawAuthors).get_text() == 'Author 1'
        assert ref.view_by_type(SemanticRawEditors).get_text() == 'Editor 1'
        assert ref.view_by_type(SemanticTitle).get_text() == 'Title 1'
        assert ref.view_by_type(SemanticJournal).get_text() == 'Journal 1'
        assert ref.view_by_type(SemanticVolume).get_text() == 'Volume 1'
        assert ref.view_by_type(SemanticIssue).get_text() == 'Issue 1'
        assert ref.view_by_type(SemanticPageRange).get_text() == '12-15'
        page_range = list(ref.iter_by_type(SemanticPageRange))[0]
        assert page_range.from_page == '12'
        assert page_range.to_page == '15'
        assert ref.view_by_type(SemanticPublisher).get_text() == 'Publisher 1'
        assert ref.view_by_type(SemanticLocation).get_text() == 'Location 1'
        assert ref.view_by_type(SemanticExternalUrl).get_text() == 'http : // host / path'
        assert ref.view_by_type(SemanticExternalIdentifier).get_text() == 'doi: 10.1234/test'
        external_url = list(ref.iter_by_type(SemanticExternalUrl))[0]
        assert external_url.value == 'http://host/path'
        external_identifier = list(ref.iter_by_type(SemanticExternalIdentifier))[0]
        assert external_identifier.value == '10.1234/test'
        assert ref.view_by_type(SemanticDate).get_text() == '1991'
        semantic_date = list(ref.iter_by_type(SemanticDate))[0]
        assert semantic_date.year == 1991
        assert ref.content_id == 'b0'

    def test_should_extract_book_title(self):
        ref = next(iter(
            CitationSemanticExtractor().iter_semantic_content_for_entity_blocks([
                ('<booktitle>', LayoutBlock.for_text('A Field Guide to Ferns'))
            ])
        ))
        assert isinstance(ref, SemanticReference)
        assert ref.view_by_type(SemanticBookTitle).get_text() == 'A Field Guide to Ferns'

    def test_should_add_raw_reference_semantic_content(self):
        semantic_marker = SemanticLabel(layout_block=LayoutBlock.for_text('1'))
        semantic_raw_ref_text = SemanticRawReferenceText(
            layout_block=LayoutBlock.for_text('Reference 1')
        )
        semantic_raw_ref = SemanticRawReference([
            semantic_marker, semantic_raw_ref_text
        ], content_id='raw1')
        semantic_content_list = list(
            CitationSemanticExtractor().iter_semantic_content_for_entity_blocks([
                ('<author>', LayoutBlock.for_text('Author 1')),
                ('<title>', LayoutBlock.for_text('Title 1'))
            ], semantic_raw_reference=semantic_raw_ref)
        )
        assert len(semantic_content_list) == 1
        ref = semantic_content_list[0]
        assert isinstance(ref, SemanticReference)
        assert ref.view_by_type(SemanticLabel).get_text() == semantic_marker.get_text()
        assert (
            ref.view_by_type(SemanticRawReferenceText).get_text()
            == semantic_raw_ref_text.get_text()
        )
        assert ref.view_by_type(SemanticRawAuthors).get_text() == 'Author 1'
        assert ref.view_by_type(SemanticTitle).get_text() == 'Title 1'
        assert ref.content_id == semantic_raw_ref.content_id

    def test_should_reject_reference_without_any_detected_fields(self):
        semantic_raw_ref_text = SemanticRawReferenceText(
            layout_block=LayoutBlock.for_text('Reference 1')
        )
        semantic_raw_ref = SemanticRawReference([
            semantic_raw_ref_text
        ], content_id='raw1')
        semantic_content_list = list(
            CitationSemanticExtractor().iter_semantic_content_for_entity_blocks([
                ('O', LayoutBlock.for_text(semantic_raw_ref_text.get_text())),
            ], semantic_raw_reference=semantic_raw_ref)
        )
        assert len(semantic_content_list) == 1
        ref = semantic_content_list[0]
        assert isinstance(ref, SemanticInvalidReference)
        assert ref.get_text() == semantic_raw_ref_text.get_text()

    def test_should_reject_raw_reference_without_any_labelled_tokens(self):
        semantic_raw_ref = SemanticRawReference([
            SemanticLabel(layout_block=LayoutBlock.for_text('7'))
        ], content_id='raw1')
        semantic_content_list = list(
            CitationSemanticExtractor().iter_semantic_content_for_entity_blocks(
                [], semantic_raw_reference=semantic_raw_ref
            )
        )
        assert len(semantic_content_list) == 1
        ref = semantic_content_list[0]
        assert isinstance(ref, SemanticInvalidReference)
        assert ref.get_text() == '7'

    def test_should_accept_reference_with_only_a_url_by_default(self):
        ref = next(iter(
            CitationSemanticExtractor().iter_semantic_content_for_entity_blocks([
                ('<web>', LayoutBlock.for_text('https://ferns.test/map'))
            ])
        ))
        assert isinstance(ref, SemanticReference)

    def test_should_reject_reference_with_only_a_url_date_and_editor_among_grobid_fields(self):
        ref = next(iter(
            CitationSemanticExtractor().iter_semantic_content_for_entity_blocks([
                ('<editor>', LayoutBlock.for_text('Fernley A')),
                ('<date>', LayoutBlock.for_text('2021')),
                ('<web>', LayoutBlock.for_text('https://ferns.test/map'))
            ], reference_kept_by_any_of=GROBID_REFERENCE_FIELDS)
        ))
        assert isinstance(ref, SemanticInvalidReference)

    def test_should_reject_reference_with_only_a_pmid_among_grobid_fields(self):
        ref = next(iter(
            CitationSemanticExtractor().iter_semantic_content_for_entity_blocks([
                ('<pubnum>', LayoutBlock.for_text('PMID: 1234567'))
            ], reference_kept_by_any_of=GROBID_REFERENCE_FIELDS)
        ))
        assert isinstance(ref, SemanticInvalidReference)

    def test_should_accept_reference_with_only_a_doi_among_grobid_fields(self):
        ref = next(iter(
            CitationSemanticExtractor().iter_semantic_content_for_entity_blocks([
                ('<web>', LayoutBlock.for_text('https://doi.org/10.1234/ferns'))
            ], reference_kept_by_any_of=GROBID_REFERENCE_FIELDS)
        ))
        assert isinstance(ref, SemanticReference)

    @pytest.mark.parametrize('kept_by_any_of,expected_type,expected_dois', [
        (['title', 'doi'], SemanticReference, ['10.12345/fern.2001']),
        (['title'], SemanticInvalidReference, [])
    ])
    def test_should_keep_a_link_doi_on_its_own_reference_where_a_doi_keeps_one(
        self,
        kept_by_any_of: List[str],
        expected_type: type,
        expected_dois: List[str]
    ):
        coordinates = LayoutPageCoordinates(x=10, y=10, width=100, height=10)
        fragment_block = LayoutBlock.for_text('Publisher Full Text', coordinates=coordinates)
        ref = next(iter(
            CitationSemanticExtractor().iter_semantic_content_for_entity_blocks(
                [('<publisher>', fragment_block)],
                semantic_raw_reference=SemanticRawReference([
                    SemanticRawReferenceText(layout_block=fragment_block)
                ]),
                reference_kept_by_any_of=kept_by_any_of,
                links=[LayoutLink(
                    uri='https://doi.org/10.12345/fern.2001', coordinates_list=[coordinates]
                )],
                fragment_link_doi='own_reference'
            )
        ))
        assert isinstance(ref, expected_type)
        assert isinstance(ref, (SemanticReference, SemanticInvalidReference))
        assert [
            identifier.value for identifier in ref.iter_by_type(SemanticExternalIdentifier)
        ] == expected_dois

    def test_should_accept_reference_with_only_a_collaboration_among_grobid_fields(self):
        ref = next(iter(
            CitationSemanticExtractor().iter_semantic_content_for_entity_blocks([
                ('<collaboration>', LayoutBlock.for_text('Mossby Fern Survey Group'))
            ], reference_kept_by_any_of=GROBID_REFERENCE_FIELDS)
        ))
        assert isinstance(ref, SemanticReference)


def _get_reference(entity_texts: List[Tuple[str, str]], **kwargs) -> SemanticReference:
    ref = next(iter(CitationSemanticExtractor().iter_semantic_content_for_entity_blocks(
        [(name, LayoutBlock.for_text(text)) for name, text in entity_texts],
        **kwargs
    )))
    assert isinstance(ref, SemanticReference)
    return ref


def _get_doi_values(ref: SemanticReference) -> List[str]:
    return [str(identifier.value) for identifier in ref.iter_by_type(SemanticExternalIdentifier)]


class TestCitationSemanticExtractorPageRangeSplitAtTheDash:
    def _page_ranges(self, entity_tokens) -> list:
        ref = next(iter(CitationSemanticExtractor().iter_semantic_content_for_entity_blocks(
            [('<title>', LayoutBlock.for_text('Ferns')), *entity_tokens]
        )))
        assert isinstance(ref, SemanticReference)
        return [
            (page_range.from_page, page_range.to_page)
            for page_range in ref.iter_by_type(SemanticPageRange)
        ]

    def test_should_join_two_page_spans_with_a_dash_between_them(self):
        assert self._page_ranges([
            ('<pages>', LayoutBlock.for_text('1234')),
            ('O', LayoutBlock.for_text('\u2013')),
            ('<pages>', LayoutBlock.for_text('56'))
        ]) == [('1234', '1256')]

    def test_should_join_two_page_spans_with_a_run_of_dashes_between_them(self):
        assert self._page_ranges([
            ('<pages>', LayoutBlock.for_text('22')),
            ('O', LayoutBlock.for_text('--')),
            ('<pages>', LayoutBlock.for_text('28'))
        ]) == [('22', '28')]

    def test_should_keep_two_page_spans_with_other_text_between_them_apart(self):
        assert self._page_ranges([
            ('<pages>', LayoutBlock.for_text('12')),
            ('O', LayoutBlock.for_text(', and')),
            ('<pages>', LayoutBlock.for_text('34'))
        ]) == [(None, None), (None, None)]


class TestCitationSemanticExtractorTitlesAndDois:
    TWO_TITLES = [
        ('<title>', 'Ferns of the north'),
        ('<title>', 'The Journal of Fernley')
    ]
    TWO_DOIS = [
        ('<title>', 'Ferns of the north'),
        ('<pubnum>', 'doi: 10.1234/fern'),
        ('<pubnum>', 'doi: 10.5678/moss')
    ]

    def test_should_keep_every_title_by_default(self):
        ref = _get_reference(self.TWO_TITLES)
        assert [title.get_text() for title in ref.iter_by_type(SemanticTitle)] == [
            'Ferns of the north', 'The Journal of Fernley'
        ]

    def test_should_keep_the_longest_title_and_note_the_others(self):
        ref = _get_reference(self.TWO_TITLES, select_titles=ReferenceTitlesMode.LONGEST)
        assert [title.get_text() for title in ref.iter_by_type(SemanticTitle)] == [
            'The Journal of Fernley'
        ]
        assert [note.get_text() for note in ref.iter_by_type(SemanticNote)] == [
            'Ferns of the north'
        ]

    def test_should_keep_the_first_of_titles_of_equal_length(self):
        ref = _get_reference([
            ('<title>', 'Ferns'), ('<title>', 'Mossy')
        ], select_titles=ReferenceTitlesMode.LONGEST)
        assert [title.get_text() for title in ref.iter_by_type(SemanticTitle)] == ['Ferns']

    def test_should_keep_every_doi_by_default(self):
        assert _get_doi_values(_get_reference(self.TWO_DOIS)) == [
            '10.1234/fern', '10.5678/moss'
        ]

    def test_should_keep_the_first_doi_and_note_the_others(self):
        ref = _get_reference(self.TWO_DOIS, select_dois=ReferenceDoisMode.FIRST)
        assert _get_doi_values(ref) == ['10.1234/fern']
        assert [note.get_text() for note in ref.iter_by_type(SemanticNote)] == [
            'doi: 10.5678/moss'
        ]
