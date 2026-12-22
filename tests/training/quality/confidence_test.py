from typing import List, Optional, Tuple

from sciencebeam_parser.document.layout_document import LayoutDocument, LayoutToken
from sciencebeam_parser.models.data import LabeledLayoutModelData
from sciencebeam_parser.training.jats.annotated_document import JatsAnnotatedLayoutDocument
from sciencebeam_parser.training.jats.field_vocab import JatsFieldNames, JatsSubFieldNames
from sciencebeam_parser.training.quality.confidence import (
    get_reference_confidences,
    get_unlabelled_share,
    iter_occurrences
)


Token = Tuple[str, Optional[str]]

_PEMBERTON = (
    ('Pemberton', 'B-<author>'), ('A', '<author>'), ('.', None),
    ('Tidal', 'B-<title>'), ('bay', '<title>'), ('.', None),
    ('Coast', 'B-<journal>'), ('Rev', '<journal>'), ('.', None),
    ('2019', 'B-<date>'), (';', None),
    ('12', 'B-<volume>'), (':', None),
    ('34', 'B-<pages>'), ('-', '<pages>'), ('56', '<pages>'), ('.', None),
)

_PEMBERTON_JATS = {
    JatsSubFieldNames.REFERENCE_YEAR: '2019',
    JatsSubFieldNames.REFERENCE_VOLUME: '12',
    JatsSubFieldNames.REFERENCE_FPAGE: '34',
    JatsSubFieldNames.REFERENCE_ARTICLE_TITLE: 'Tidal bay',
    JatsSubFieldNames.REFERENCE_SOURCE: 'Coast Rev',
}


def _empty_annotated() -> JatsAnnotatedLayoutDocument:
    return JatsAnnotatedLayoutDocument(layout_document=LayoutDocument(pages=[]))


def _sequence(
    annotated: JatsAnnotatedLayoutDocument,
    instance_ids: Tuple[int, ...],
    *tokens: Token
) -> List[LabeledLayoutModelData]:
    """A reference's sequence, its tokens aligned to the given JATS references in turn."""
    sequence = []
    for index, (text, label) in enumerate(tokens):
        token = LayoutToken(text)
        if instance_ids:
            instance_id = instance_ids[index * len(instance_ids) // len(tokens)]
            annotated.set_token_label(token, JatsFieldNames.REFERENCE, None, instance_id)
        sequence.append(LabeledLayoutModelData(data_line=text, label=label, layout_token=token))
    return sequence


def _get_issues(*tokens: Token, jats=None, surnames=('Pemberton',)) -> Tuple[str, ...]:
    annotated = _empty_annotated()
    return get_reference_confidences(
        [_sequence(annotated, (1,), *tokens)],
        annotated,
        [jats if jats is not None else _PEMBERTON_JATS],
        [list(surnames)],
    )[0].issues


def _relabel(tokens, text: str, label: Optional[str]):
    return tuple((token, label if token == text else token_label) for token, token_label in tokens)


class TestIterOccurrences:
    def test_should_find_a_value_set_over_several_tokens(self):
        assert list(iter_occurrences(['10', '.', '1234', '/', 'ab'], '10.1234/AB')) == [
            range(0, 5)
        ]

    def test_should_find_a_number_where_it_meets_letters(self):
        assert list(iter_occurrences(['2020Jul', '.', '1'], '2020')) == [range(0, 1)]

    def test_should_not_find_a_number_inside_a_longer_one(self):
        assert not list(iter_occurrences(['123'], '12'))


class TestGetUnlabelledShare:
    def test_should_count_letters_and_digits_no_label_holds(self):
        annotated = _empty_annotated()
        assert get_unlabelled_share(_sequence(
            annotated, (), ('Tidal', 'B-<title>'), ('.', None), ('Paper', None)
        )) == 0.5

    def test_should_leave_out_a_link_text(self):
        annotated = _empty_annotated()
        assert get_unlabelled_share(_sequence(
            annotated, (), ('Tidal', 'B-<title>'), ('Full', None), ('Text', None)
        ), ['Full Text']) == 0.0


class TestGetReferenceConfidences:
    def test_should_find_nothing_against_a_reference_labelled_as_the_jats_gives_it(self):
        assert _get_issues(*_PEMBERTON) == ()

    def test_should_report_a_year_left_unlabelled(self):
        assert _get_issues(*_relabel(_PEMBERTON, '2019', None)) == (
            "year '2019' not labelled",
        )

    def test_should_report_a_volume_labelled_as_another_number(self):
        assert _get_issues(*_relabel(_PEMBERTON, '12', 'B-<issue>')) == (
            "volume '12' not labelled",
        )

    def test_should_report_a_surname_no_label_holds(self):
        assert "name 'Pemberton' not labelled" in _get_issues(
            *_relabel(_PEMBERTON, 'Pemberton', None)
        )

    def test_should_accept_a_title_under_another_label(self):
        tokens = _relabel(_relabel(_PEMBERTON, 'Tidal', 'B-<booktitle>'), 'bay', '<booktitle>')
        assert _get_issues(*tokens) == ()

    def test_should_accept_a_doi_inside_a_link(self):
        tokens = _PEMBERTON + (
            ('https', 'B-<web>'), (':', '<web>'), ('//', '<web>'), ('doi', '<web>'),
            ('.', '<web>'), ('org', '<web>'), ('/', '<web>'), ('10', '<web>'),
            ('.', '<web>'), ('1234', '<web>'), ('/', '<web>'), ('tb', '<web>'),
        )
        jats = {**_PEMBERTON_JATS, JatsSubFieldNames.REFERENCE_DOI: '10.1234/tb'}
        assert _get_issues(*tokens, jats=jats) == ()

    def test_should_report_a_number_unlabelled_between_volume_and_pages(self):
        tokens = _PEMBERTON[:12] + (('(', None), ('3', None), (')', None)) + _PEMBERTON[12:]
        assert _get_issues(*tokens) == (
            'a number sits unlabelled between volume, issue and pages',
        )

    def test_should_report_a_mostly_unlabelled_reference(self):
        tokens = _PEMBERTON + (
            ('Harbour', None), ('Press', None), ('Oldport', None), ('Society', None),
        )
        assert _get_issues(*tokens) == ('42% of its text unlabelled',)

    def test_should_report_a_sequence_aligned_to_no_jats_reference(self):
        annotated = _empty_annotated()
        assert get_reference_confidences(
            [_sequence(annotated, (), *_PEMBERTON)], annotated, [_PEMBERTON_JATS], [[]]
        )[0].issues == ('no JATS reference',)

    def test_should_report_a_sequence_holding_two_jats_references(self):
        annotated = _empty_annotated()
        assert get_reference_confidences(
            [_sequence(annotated, (1, 2), *_PEMBERTON)],
            annotated,
            [_PEMBERTON_JATS, _PEMBERTON_JATS],
            [[], []],
        )[0].issues == ('holds more than one JATS reference',)

    def test_should_report_both_sequences_a_jats_reference_is_split_over(self):
        annotated = _empty_annotated()
        confidences = get_reference_confidences(
            [
                _sequence(annotated, (1,), *_PEMBERTON[:9]),
                _sequence(annotated, (1,), *_PEMBERTON[9:]),
            ],
            annotated,
            [_PEMBERTON_JATS],
            [[]],
        )
        assert [confidence.issues[0] for confidence in confidences] == [
            'shares its JATS reference with another reference'
        ] * 2
