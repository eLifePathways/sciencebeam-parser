from typing import List, Optional, Tuple

from sciencebeam_parser.document.layout_document import LayoutBlock
from sciencebeam_parser.document.semantic_document import (
    SemanticParagraph,
    SemanticReferenceCitation
)
from sciencebeam_parser.processors.fulltext.reference_citations import (
    ReferenceCitationLinker,
    get_names_before,
    link_reference_citations,
    split_citation_tokens
)


LABEL_BY_ID = {'b0': '1.', 'b1': '2.', 'b2': '3.', 'b3': '4.'}

NUMBERED_TEXT_BY_ID = {
    'b0': '1. Quill A. Lantern beetles of the lowlands. J Imag Ent. 2011;3:1-9.',
    'b1': '2. Oduya C. Salt marsh drainage. Fen Rev. 2015;4:10-20.',
    'b2': '3. Brennick D. Hollow reeds. Reed Sci. 2019;2:3-4.',
    'b3': '4. Tal E. Sedge counts. Marsh Lett. 2020;1:2-3.'
}

AUTHOR_YEAR_TEXT_BY_ID = {
    'b0': 'Quill, A. & Marsh, B. (2011). Lantern beetles of the lowlands. J Imag Ent, 3.',
    'b1': 'Oduya, C. (2015). Salt marsh drainage. Fen Rev, 4.',
    'b2': 'Oduya, C. (2018). Salt marsh drainage revisited. Fen Rev, 7.',
    'b3': 'Brennick, D. (2015). Hollow reeds. Reed Sci, 2.'
}


def _split(text: str) -> List[Tuple[str, bool]]:
    tokens = list(LayoutBlock.for_text(text).iter_all_tokens())
    return [(part.text, part.is_citation) for part in split_citation_tokens(tokens)]


def _link(
    callout: str,
    preceding_text: str = 'As reported by ',
    label_by_id: Optional[dict] = None,
    text_by_id: Optional[dict] = None
) -> List[Tuple[str, Optional[str]]]:
    paragraph = SemanticParagraph()
    paragraph.add_block_content(LayoutBlock.for_text(preceding_text))
    paragraph.add_content(SemanticReferenceCitation(layout_block=LayoutBlock.for_text(callout)))
    link_reference_citations(paragraph, ReferenceCitationLinker(
        LABEL_BY_ID if label_by_id is None else label_by_id,
        NUMBERED_TEXT_BY_ID if text_by_id is None else text_by_id
    ))
    return [
        (content.get_text(), ' '.join(content.target_content_ids) or None)
        for content in paragraph
        if isinstance(content, SemanticReferenceCitation)
    ]


def _link_author_year(callout: str, preceding_text: str = 'As reported by ') -> list:
    return _link(callout, preceding_text, label_by_id={}, text_by_id=AUTHOR_YEAR_TEXT_BY_ID)


class TestSplitNumberCitationTokens:
    def test_should_keep_a_single_number_as_one_citation(self):
        assert _split('1') == [('1', True)]

    def test_should_put_enclosing_brackets_outside_the_citation(self):
        assert _split('[1]') == [('[', False), ('1', True), (']', False)]

    def test_should_split_a_list_of_numbers(self):
        assert _split('[1, 2]') == [
            ('[', False), ('1', True), (',', False), ('2', True), (']', False)
        ]

    def test_should_split_a_range_into_its_endpoints(self):
        assert _split('1-4') == [('1', True), ('-', False), ('4', True)]

    def test_should_split_a_range_set_with_three_hyphens(self):
        assert _split('1---4') == [('1', True), ('---', False), ('4', True)]

    def test_should_split_a_range_set_with_an_em_dash(self):
        assert _split('1\u20144') == [('1', True), ('\u2014', False), ('4', True)]

    def test_should_split_numbers_joined_by_and(self):
        assert [text for text, is_citation in _split('[1, 2 and 3]') if is_citation] == [
            '1', '2', '3'
        ]

    def test_should_split_numbers_with_a_full_stop_after_the_bracket(self):
        assert [text for text, is_citation in _split('[1, 2].') if is_citation] == ['1', '2']

    def test_should_split_numbers_in_two_bracketed_groups(self):
        assert [text for text, is_citation in _split('[1] [2]') if is_citation] == ['1', '2']

    def test_should_split_numbers_joined_by_et(self):
        assert [text for text, is_citation in _split('(1, 2 et 3)') if is_citation] == [
            '1', '2', '3'
        ]

    def test_should_split_numbers_set_together_in_one_token(self):
        assert [text for text, is_citation in _split('1,2') if is_citation] == ['1', '2']

    def test_should_keep_a_callout_running_into_prose_as_one_citation(self):
        assert _split('7,17 Additionally, Quill et al. 24') == [
            ('7,17 Additionally, Quill et al. 24', True)
        ]


class TestSplitAuthorYearCitationTokens:
    def test_should_split_author_year_citations_at_and_after_a_year(self):
        assert _split('(Quill 2011 and Oduya 2015)') == [
            ('(', False), ('Quill 2011', True), ('and', False), ('Oduya 2015', True),
            (')', False)
        ]

    def test_should_keep_authors_joined_by_a_semicolon_in_one_citation(self):
        assert _split('(TAL, 2011; QUILL; ODUYA, 2015)') == [
            ('(', False), ('TAL, 2011', True), (';', False), ('QUILL; ODUYA, 2015', True),
            (')', False)
        ]

    def test_should_keep_an_original_year_in_brackets_in_its_citation(self):
        assert _split('([1984] 1996, 63)') == [
            ('([', False), ('1984] 1996, 63', True), (')', False)
        ]

    def test_should_keep_a_year_letter_after_a_year_as_a_citation(self):
        assert _split('(Quill 2010a, b)') == [
            ('(', False), ('Quill 2010a', True), (',', False), ('b', True), (')', False)
        ]

    def test_should_put_punctuation_after_the_closing_bracket_outside(self):
        assert _split('(Quill 2010a, b).') == [
            ('(', False), ('Quill 2010a', True), (',', False), ('b', True), (').', False)
        ]

    def test_should_keep_pages_that_look_like_years_in_their_citation(self):
        assert _split('(Quill 2011, 1712-1720)') == [
            ('(', False), ('Quill 2011, 1712-1720', True), (')', False)
        ]

    def test_should_keep_a_table_after_a_year_in_its_citation(self):
        assert _split('(Quill 2011, Table 2; Oduya 2015)') == [
            ('(', False), ('Quill 2011, Table 2', True), (';', False), ('Oduya 2015', True),
            (')', False)
        ]

    def test_should_split_author_year_citations_at_semicolons(self):
        assert _split('(Quill, 2011; Oduya, 2015)') == [
            ('(', False), ('Quill, 2011', True), (';', False), ('Oduya, 2015', True),
            (')', False)
        ]

    def test_should_split_author_year_citations_at_a_comma_after_a_year(self):
        assert _split('Quill 2011, Oduya 2015a') == [
            ('Quill 2011', True), (',', False), ('Oduya 2015a', True)
        ]

    def test_should_keep_the_pages_after_a_year_in_the_citation(self):
        assert _split('(Quill 2011, 12-14; Oduya 2015)') == [
            ('(', False), ('Quill 2011, 12-14', True), (';', False), ('Oduya 2015', True),
            (')', False)
        ]

    def test_should_not_split_at_a_comma_inside_an_author_year_citation(self):
        assert _split('(Quill, Marsh & Tal, 2011)') == [
            ('(', False), ('Quill, Marsh & Tal, 2011', True), (')', False)
        ]


class TestLinkNumberCitations:
    def test_should_link_a_number_to_the_reference_it_labels(self):
        assert _link('2') == [('2', 'b1')]

    def test_should_link_each_number_of_a_list_to_its_own_reference(self):
        assert _link('[2, 3]') == [('2', 'b1'), ('3', 'b2')]

    def test_should_link_a_range_as_one_citation_to_every_reference_in_it(self):
        assert _link('[1-3]') == [('1-3', 'b0 b1 b2')]

    def test_should_link_a_range_set_with_an_en_dash_and_spaces(self):
        assert _link('2 \u2013 4') == [('2 \u2013 4', 'b1 b2 b3')]

    def test_should_skip_a_label_inside_a_range_naming_no_reference(self):
        assert _link('1-3', label_by_id={'b0': '1.', 'b2': '3.'}) == [('1-3', 'b0 b2')]

    def test_should_link_the_numbers_of_a_range_apart_where_an_end_names_no_reference(self):
        assert _link('3-9') == [('3', 'b2'), ('9', None)]

    def test_should_link_the_numbers_of_a_descending_range_apart(self):
        assert _link('3-1') == [('3', 'b2'), ('1', 'b0')]

    def test_should_link_a_range_beside_a_single_number(self):
        assert _link('[1-2, 4]') == [('1-2', 'b0 b1'), ('4', 'b3')]

    def test_should_leave_a_number_naming_no_label_unlinked(self):
        assert _link('2, 9') == [('2', 'b1'), ('9', None)]

    def test_should_not_link_a_number_to_a_reference_holding_it_as_a_page(self):
        assert _link('9', label_by_id={}) == [('9', None)]

    def test_should_keep_the_separators_as_text_between_the_citations(self):
        paragraph = SemanticParagraph()
        paragraph.add_content(SemanticReferenceCitation(layout_block=LayoutBlock.for_text('[2,3]')))
        link_reference_citations(paragraph, ReferenceCitationLinker(LABEL_BY_ID, {}))
        assert [content.get_text() for content in paragraph] == ['[', '2', ',', '3', ']']


class TestLinkAuthorYearCitations:
    def test_should_link_each_author_year_citation_to_its_own_reference(self):
        assert _link_author_year('(Quill & Marsh, 2011; Oduya, 2018)') == [
            ('Quill & Marsh, 2011', 'b0'), ('Oduya, 2018', 'b2')
        ]

    def test_should_link_an_author_year_citation_only_to_a_reference_holding_its_year(self):
        assert _link_author_year('Brennick, 2011') == [('Brennick, 2011', None)]

    def test_should_give_a_year_alone_in_a_group_the_name_before_it(self):
        assert _link_author_year('Oduya (2015; 2018)') == [
            ('Oduya (2015', 'b1'), ('2018', 'b2')
        ]

    def test_should_link_a_year_alone_through_the_name_before_the_callout(self):
        assert _link_author_year('(2018)', preceding_text='as Oduya ') == [('2018', 'b2')]

    def test_should_leave_a_year_alone_unlinked_without_a_name_naming_one_reference(self):
        assert _link_author_year('(2015)', preceding_text='as the Treaty ') == [('2015', None)]

    def test_should_give_a_year_alone_every_name_before_the_callout(self):
        text_by_id = {
            'b0': 'Quill, A. & Marsh, B. (2011). Lantern beetles. J Imag Ent, 3.',
            'b1': 'Marsh, B. (2011). Beetle lanterns. J Imag Ent, 4.'
        }
        assert _link(
            '(2011)', 'as Quill and Marsh ', label_by_id={}, text_by_id=text_by_id
        ) == [('2011', 'b0')]

    def test_should_link_a_citation_giving_a_page_that_looks_like_a_year(self):
        assert _link_author_year('(Brennick, 2015: 1715)') == [
            ('Brennick, 2015: 1715', 'b3')
        ]

    def test_should_link_a_year_letter_to_the_year_before_it(self):
        text_by_id = {
            'b0': 'Quill, A. (2010a). Lantern beetles. J Imag Ent, 3.',
            'b1': 'Quill, A. (2010b). Beetle lanterns. J Imag Ent, 4.'
        }
        assert _link(
            '(Quill 2010a, b)', 'as ', label_by_id={}, text_by_id=text_by_id
        ) == [('Quill 2010a', 'b0'), ('b', 'b1')]

    def test_should_take_a_possessive_name_before_the_callout(self):
        assert get_names_before("as in Quill\u2019s (") == ['Quill']

    def test_should_give_a_year_callout_the_names_of_the_callout_before_it(self):
        paragraph = SemanticParagraph()
        paragraph.add_block_content(LayoutBlock.for_text('as Oduya ('))
        paragraph.add_content(SemanticReferenceCitation(layout_block=LayoutBlock.for_text('2015')))
        paragraph.add_block_content(LayoutBlock.for_text(', '))
        paragraph.add_content(SemanticReferenceCitation(layout_block=LayoutBlock.for_text('2018')))
        link_reference_citations(paragraph, ReferenceCitationLinker({}, AUTHOR_YEAR_TEXT_BY_ID))
        assert [
            content.target_content_ids
            for content in paragraph
            if isinstance(content, SemanticReferenceCitation)
        ] == [['b1'], ['b2']]

    def test_should_take_a_year_with_a_table_as_naming_no_author(self):
        assert _link_author_year('(2015, Table 2)', preceding_text='as Brennick ') == [
            ('2015, Table 2', 'b3')
        ]

    def test_should_not_take_the_sentence_before_as_names(self):
        assert get_names_before('the lowlands of the Amazon. Quill and Marsh (') == [
            'Quill', 'Marsh'
        ]

    def test_should_take_the_names_of_et_al_and_initials(self):
        assert get_names_before('as shown by Quill A. et al. (') == ['Quill']

    def test_should_not_take_a_lower_case_word_before_the_callout_as_a_name(self):
        assert _link_author_year('(2018)', preceding_text='Oduya found the results ') == [
            ('2018', None)
        ]

    def test_should_leave_a_year_alone_unlinked_where_its_year_alone_is_unique(self):
        assert _link_author_year('(2011)', preceding_text='the Accord ') == [('2011', None)]
