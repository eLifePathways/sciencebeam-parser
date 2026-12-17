from typing import List, Optional, Tuple

from lxml import etree

from sciencebeam_parser.models.citation.labels import IDENTIFIER_LABEL
from sciencebeam_parser.document.layout_document import (
    LayoutDocument,
    LayoutLine,
    LayoutToken
)
from sciencebeam_parser.models.data import (
    LabeledLayoutModelData,
    LabeledLayoutToken,
    LayoutModelData
)
from sciencebeam_parser.training.jats.annotated_document import JatsAnnotatedLayoutDocument
from sciencebeam_parser.training.jats.field_vocab import JatsFieldNames, JatsSubFieldNames
from sciencebeam_parser.training.quality.counting import (
    count_citation_labels,
    count_citation_numbers,
    count_entity_elements,
    count_entity_starts,
    count_field_instances,
    count_label_starts_per_sequence,
    count_segmentation_lines,
    get_labels_for_model_data_list,
    get_number_value_tokens,
    has_numbers_apart,
    is_model_counted_by_label
)


TEI_NS = 'http://www.tei-c.org/ns/1.0'


def _labeled(label) -> LabeledLayoutModelData:
    return LabeledLayoutModelData(data_line='token', label=label)


class TestCountEntityElements:
    def test_should_count_reference_segmenter_elements(self):
        tei_root = etree.fromstring(
            '<tei><text><listBibl>'
            '<bibl>Reference 1</bibl><bibl>Reference 2</bibl>'
            '</listBibl></text></tei>'
        )
        assert count_entity_elements('reference-segmenter', tei_root) == 2

    def test_should_count_namespaced_citation_elements(self):
        tei_root = etree.fromstring(
            f'<TEI xmlns="{TEI_NS}"><text><back><listBibl>'
            '<bibl>Reference 1</bibl><bibl>Reference 2</bibl><bibl>Reference 3</bibl>'
            '</listBibl></back></text></TEI>'
        )
        assert count_entity_elements('citation', tei_root) == 3

    def test_should_count_an_element_holding_only_a_label(self):
        # An element with no token of its own still exists in the TEI, and is the
        # difference between the element count and the entity count after parsing.
        tei_root = etree.fromstring(
            '<tei><text><listBibl>'
            '<bibl><label>1</label>Reference 1</bibl><bibl><label>2</label></bibl>'
            '</listBibl></text></tei>'
        )
        assert count_entity_elements('reference-segmenter', tei_root) == 2

    def test_should_return_none_for_a_model_declared_as_having_no_entity_count(self):
        tei_root = etree.fromstring('<tei><text>Some text</text></tei>')
        assert count_entity_elements('segmentation', tei_root) is None

    def test_should_return_none_for_an_undeclared_model(self):
        tei_root = etree.fromstring('<tei><text>Some text</text></tei>')
        assert count_entity_elements('not-a-model', tei_root) is None


class TestGetLabelsForModelDataList:
    def test_should_strip_the_begin_prefix(self):
        assert get_labels_for_model_data_list([
            _labeled('B-<title>'), _labeled('<title>')
        ]) == {'<title>'}

    def test_should_ignore_unlabeled_model_data(self):
        assert get_labels_for_model_data_list([
            LayoutModelData(data_line='token'), _labeled(None), _labeled('<date>')
        ]) == {'<date>'}


class TestCountCitationLabels:
    def test_should_count_a_label_the_jats_carries_and_the_data_marks(self):
        counts = count_citation_labels(
            [frozenset({JatsSubFieldNames.REFERENCE_ARTICLE_TITLE})],
            [[_labeled('<title>')]]
        )
        assert counts['<title>'] == {'jats': 1, 'marked': 1}

    def test_should_count_a_sub_field_the_page_does_not_print_as_unmarked(self):
        counts = count_citation_labels(
            [frozenset({JatsSubFieldNames.REFERENCE_DOI})],
            [[_labeled('<title>')]]
        )
        assert counts[IDENTIFIER_LABEL] == {'jats': 1, 'marked': 0}

    def test_should_count_identifiers_of_different_kinds_under_one_label(self):
        counts = count_citation_labels(
            [frozenset({
                JatsSubFieldNames.REFERENCE_DOI, JatsSubFieldNames.REFERENCE_PMID
            })],
            [[_labeled(IDENTIFIER_LABEL), _labeled('B-' + IDENTIFIER_LABEL)]]
        )
        assert counts[IDENTIFIER_LABEL] == {'jats': 1, 'marked': 1}

    def test_should_count_presence_per_reference_rather_than_occurrences(self):
        # <author> covers a whole author list, so several author tokens in one
        # reference are one reference marking the label.
        counts = count_citation_labels(
            [frozenset({JatsSubFieldNames.REFERENCE_AUTHOR})],
            [[_labeled('B-<author>'), _labeled('<author>'), _labeled('<author>')]]
        )
        assert counts['<author>'] == {'jats': 1, 'marked': 1}

    def test_should_count_a_sub_field_appearing_twice_in_one_reference_once(self):
        # fpage and lpage both map to <pages>, and a reference can set two page
        # values apart, so neither side may count an occurrence.
        counts = count_citation_labels(
            [frozenset({
                JatsSubFieldNames.REFERENCE_FPAGE, JatsSubFieldNames.REFERENCE_LPAGE
            })],
            [[_labeled('B-<pages>'), _labeled('B-<pages>')]]
        )
        assert counts['<pages>'] == {'jats': 1, 'marked': 1}

    def test_should_count_over_all_references(self):
        counts = count_citation_labels(
            [
                frozenset({JatsSubFieldNames.REFERENCE_ARTICLE_TITLE}),
                frozenset({JatsSubFieldNames.REFERENCE_ARTICLE_TITLE}),
                frozenset({JatsSubFieldNames.REFERENCE_YEAR}),
            ],
            [[_labeled('<title>')], [_labeled('<date>')], [_labeled('<date>')]]
        )
        assert counts['<title>'] == {'jats': 2, 'marked': 1}
        assert counts['<date>'] == {'jats': 1, 'marked': 2}


def _labeled_token(label: str) -> LabeledLayoutToken:
    return LabeledLayoutToken(label=label, layout_token=LayoutToken('token'))


def _line(*token_texts: str) -> LayoutLine:
    return LayoutLine([LayoutToken(text) for text in token_texts])


def _labeled_line(label, layout_line: LayoutLine) -> LabeledLayoutModelData:
    return LabeledLayoutModelData(
        data_line='line', label=label, layout_line=layout_line
    )


def _annotated(*grounded_lines: LayoutLine) -> JatsAnnotatedLayoutDocument:
    """A document in which every token of the given lines aligned to a JATS field."""
    annotated = JatsAnnotatedLayoutDocument(layout_document=LayoutDocument(pages=[]))
    for layout_line in grounded_lines:
        for token in layout_line.tokens:
            annotated.token_label_by_id[id(token)] = (JatsFieldNames.ABSTRACT, None, 0)
    return annotated


class TestCountSegmentationLines:
    def test_should_count_lines_and_grounded_lines_per_label(self):
        grounded, ungrounded = _line('alpha'), _line('beta')
        counts = count_segmentation_lines(
            [[_labeled_line('<header>', grounded), _labeled_line('<body>', ungrounded)]],
            _annotated(grounded)
        )
        assert counts == {
            '<header>': {'lines': 1, 'grounded': 1},
            '<body>': {'lines': 1, 'grounded': 0},
        }

    def test_should_separate_the_body_sink_from_grounded_body(self):
        grounded, sink = _line('alpha'), _line('beta')
        counts = count_segmentation_lines(
            [[_labeled_line('<body>', grounded), _labeled_line('<body>', sink)]],
            _annotated(grounded)
        )
        assert counts['<body>'] == {'lines': 2, 'grounded': 1}

    def test_should_ground_a_line_where_any_token_aligned(self):
        partly = _line('alpha', 'beta')
        annotated = JatsAnnotatedLayoutDocument(layout_document=LayoutDocument(pages=[]))
        annotated.token_label_by_id[id(partly.tokens[1])] = (JatsFieldNames.TITLE, None, 0)
        counts = count_segmentation_lines([[_labeled_line('<header>', partly)]], annotated)
        assert counts['<header>'] == {'lines': 1, 'grounded': 1}

    def test_should_strip_an_iob_prefix_so_a_region_is_counted_once(self):
        first, second = _line('alpha'), _line('beta')
        counts = count_segmentation_lines(
            [[_labeled_line('B-<references>', first), _labeled_line('I-<references>', second)]],
            _annotated(first, second)
        )
        assert counts == {'<references>': {'lines': 2, 'grounded': 2}}

    def test_should_ignore_unlabeled_lines(self):
        counts = count_segmentation_lines(
            [[_labeled_line(None, _line('alpha'))]], _annotated()
        )
        assert not counts


class TestCountEntityStarts:
    def test_should_count_one_entity_per_start(self):
        assert count_entity_starts('reference-segmenter', [[
            _labeled_token('B-<reference>'),
            _labeled_token('I-<reference>'),
            _labeled_token('B-<reference>'),
        ]]) == 2

    def test_should_count_across_sequences(self):
        assert count_entity_starts('reference-segmenter', [
            [_labeled_token('B-<reference>')],
            [_labeled_token('B-<reference>')],
        ]) == 2

    def test_should_not_count_another_label(self):
        assert count_entity_starts('reference-segmenter', [[
            _labeled_token('B-<label>'),
            _labeled_token('B-<reference>'),
        ]]) == 1

    def test_should_count_an_element_that_returned_no_entity_as_missing(self):
        # Two elements sharing a label came back as one entity before the parse
        # kept element boundaries; the count is what says so.
        assert count_entity_starts('reference-segmenter', [[
            _labeled_token('B-<reference>'),
            _labeled_token('I-<reference>'),
            _labeled_token('I-<reference>'),
        ]]) == 1

    def test_should_return_none_for_a_model_counted_by_label(self):
        assert count_entity_starts('citation', [[_labeled_token('B-<title>')]]) is None


class TestCountLabelStartsPerSequence:
    def test_should_count_a_label_once_per_sequence(self):
        assert count_label_starts_per_sequence([[
            _labeled_token('B-<author>'),
            _labeled_token('I-<author>'),
            _labeled_token('B-<author>'),
        ]]) == {'<author>': 1}

    def test_should_count_each_sequence_that_marks_the_label(self):
        assert count_label_starts_per_sequence([
            [_labeled_token('B-<title>'), _labeled_token('B-<date>')],
            [_labeled_token('B-<title>')],
        ]) == {'<title>': 2, '<date>': 1}

    def test_should_ignore_tokens_outside_any_entity(self):
        assert count_label_starts_per_sequence([[
            _labeled_token('O'), _labeled_token('B-<title>'), _labeled_token('O'),
        ]]) == {'<title>': 1}


class TestGetCanonicalModelName:
    def test_should_accept_the_underscored_spelling_the_delft_cli_takes(self):
        # generate_delft_data is invoked with --model-name=reference_segmenter,
        # while generation names the same model reference-segmenter.
        assert count_entity_starts('reference_segmenter', [[
            _labeled_token('B-<reference>'), _labeled_token('B-<reference>'),
        ]]) == 2

    def test_should_accept_the_underscored_spelling_for_elements(self):
        tei_root = etree.fromstring(
            '<tei><text><listBibl><bibl>Reference 1</bibl></listBibl></text></tei>'
        )
        assert count_entity_elements('reference_segmenter', tei_root) == 1

    def test_should_recognise_a_label_counted_model_either_way(self):
        assert is_model_counted_by_label('citation')
        assert not is_model_counted_by_label('reference_segmenter')


def _token_labeled(label, layout_token: LayoutToken) -> LabeledLayoutModelData:
    return LabeledLayoutModelData(
        data_line='token', label=label, layout_token=layout_token
    )


def _annotated_tokens(
    *field_instance_tokens
) -> JatsAnnotatedLayoutDocument:
    """A document where each given token aligned to a field value instance."""
    annotated = JatsAnnotatedLayoutDocument(layout_document=LayoutDocument(pages=[]))
    for field_name, instance_id, token in field_instance_tokens:
        annotated.token_label_by_id[id(token)] = (field_name, None, instance_id)
    return annotated


class TestCountFieldInstances:
    def test_should_count_a_value_declared_located_and_marked(self):
        token = LayoutToken('title')
        counts = count_field_instances(
            {JatsFieldNames.TITLE: 1},
            _annotated_tokens((JatsFieldNames.TITLE, 1, token)),
            [[_token_labeled('<title>', token)]],
            {JatsFieldNames.TITLE},
        )
        assert counts[JatsFieldNames.TITLE] == {
            'declared': 1, 'located': 1, 'marked': 1
        }

    def test_should_count_a_value_located_outside_the_region_as_unmarked(self):
        located = LayoutToken('title')
        counts = count_field_instances(
            {JatsFieldNames.TITLE: 1},
            _annotated_tokens((JatsFieldNames.TITLE, 1, located)),
            [[_token_labeled('O', LayoutToken('other'))]],
            {JatsFieldNames.TITLE},
        )
        assert counts[JatsFieldNames.TITLE] == {
            'declared': 1, 'located': 1, 'marked': 0
        }

    def test_should_count_a_value_the_page_never_printed_as_unlocated(self):
        counts = count_field_instances(
            {JatsFieldNames.COPYRIGHT: 1},
            _annotated_tokens(),
            [],
            {JatsFieldNames.COPYRIGHT},
        )
        assert counts[JatsFieldNames.COPYRIGHT] == {
            'declared': 1, 'located': 0, 'marked': 0
        }

    def test_should_omit_the_marked_count_for_a_field_the_model_has_no_label_for(self):
        token = LayoutToken('copyright')
        counts = count_field_instances(
            {JatsFieldNames.COPYRIGHT: 1},
            _annotated_tokens((JatsFieldNames.COPYRIGHT, 1, token)),
            [[_token_labeled('O', token)]],
            {JatsFieldNames.TITLE},
        )
        assert counts[JatsFieldNames.COPYRIGHT] == {'declared': 1, 'located': 1}

    def test_should_count_instances_rather_than_elements(self):
        first, second = LayoutToken('alpha'), LayoutToken('beta')
        counts = count_field_instances(
            {JatsFieldNames.ABSTRACT: 1},
            _annotated_tokens(
                (JatsFieldNames.ABSTRACT, 1, first),
                (JatsFieldNames.ABSTRACT, 1, second),
            ),
            [[
                _token_labeled('<abstract>', first),
                _token_labeled('<abstract>', second),
            ]],
            {JatsFieldNames.ABSTRACT},
        )
        assert counts[JatsFieldNames.ABSTRACT] == {
            'declared': 1, 'located': 1, 'marked': 1
        }

    def test_should_count_a_partly_marked_repeated_field(self):
        marked, unmarked = LayoutToken('alpha'), LayoutToken('beta')
        counts = count_field_instances(
            {JatsFieldNames.AUTHOR_AFF: 4},
            _annotated_tokens(
                (JatsFieldNames.AUTHOR_AFF, 1, marked),
                (JatsFieldNames.AUTHOR_AFF, 2, unmarked),
            ),
            [[_token_labeled('<affiliation>', marked)]],
            {JatsFieldNames.AUTHOR_AFF},
        )
        assert counts[JatsFieldNames.AUTHOR_AFF] == {
            'declared': 4, 'located': 2, 'marked': 1
        }

    def test_should_count_a_value_the_aligner_reached_through_a_sub_field(self):
        # Instance numbers are assigned per parent match, so a byline matched
        # name by name carries none; the field is still located and marked.
        token = LayoutToken('Smith')
        annotated = JatsAnnotatedLayoutDocument(layout_document=LayoutDocument(pages=[]))
        annotated.token_label_by_id[id(token)] = (
            JatsFieldNames.AUTHOR, JatsSubFieldNames.AUTHOR_NAME, 0
        )
        counts = count_field_instances(
            {JatsFieldNames.AUTHOR: 1},
            annotated,
            [[_token_labeled('<author>', token)]],
            {JatsFieldNames.AUTHOR},
        )
        assert counts[JatsFieldNames.AUTHOR] == {
            'declared': 1, 'located': 1, 'marked': 1
        }

    def test_should_count_a_value_matched_both_whole_and_by_part_once(self):
        # The byline matched name by name, and the merged run matched a few of
        # its own words elsewhere. One declared value, one placement.
        by_part, whole = LayoutToken('Smith'), LayoutToken('elsewhere')
        annotated = JatsAnnotatedLayoutDocument(layout_document=LayoutDocument(pages=[]))
        annotated.token_label_by_id[id(by_part)] = (
            JatsFieldNames.AUTHOR, JatsSubFieldNames.AUTHOR_NAME, 0
        )
        annotated.token_label_by_id[id(whole)] = (JatsFieldNames.AUTHOR, None, 1)
        counts = count_field_instances(
            {JatsFieldNames.AUTHOR: 1},
            annotated,
            [[_token_labeled('<author>', by_part)]],
            {JatsFieldNames.AUTHOR},
        )
        assert counts[JatsFieldNames.AUTHOR] == {
            'declared': 1, 'located': 1, 'marked': 1
        }

    def test_should_not_count_an_unlabelled_token_as_marked(self):
        token = LayoutToken('title')
        counts = count_field_instances(
            {JatsFieldNames.TITLE: 1},
            _annotated_tokens((JatsFieldNames.TITLE, 1, token)),
            [[_token_labeled(None, token)]],
            {JatsFieldNames.TITLE},
        )
        assert counts[JatsFieldNames.TITLE]['marked'] == 0


def _reference_sequence(
    annotated: JatsAnnotatedLayoutDocument,
    instance_id: int,
    *labelled_tokens: Tuple[str, Optional[str]],
) -> List[LabeledLayoutModelData]:
    """One reference's training sequence, its tokens aligned to the given JATS reference."""
    sequence = []
    for text, label in labelled_tokens:
        token = LayoutToken(text)
        annotated.token_label_by_id[id(token)] = (JatsFieldNames.REFERENCE, None, instance_id)
        sequence.append(LabeledLayoutModelData(data_line=text, label=label, layout_token=token))
    return sequence


def _empty_annotated() -> JatsAnnotatedLayoutDocument:
    return JatsAnnotatedLayoutDocument(layout_document=LayoutDocument(pages=[]))


class TestGetNumberValueTokens:
    def test_should_split_a_range_at_its_dash(self):
        assert get_number_value_tokens('3\u20134') == ('3', '-', '4')

    def test_should_take_a_single_number(self):
        assert get_number_value_tokens('42') == ('42',)

    def test_should_reject_a_value_that_is_not_a_number(self):
        assert get_number_value_tokens('Suppl 2') is None


class TestCountCitationNumbers:
    def test_should_count_a_number_set_and_marked(self):
        annotated = _empty_annotated()
        counts = count_citation_numbers(
            [{JatsSubFieldNames.REFERENCE_VOLUME: '12'}],
            annotated,
            [_reference_sequence(annotated, 1, ('Journal', None), ('12', 'B-<volume>'))]
        )
        assert counts == {'<volume>': {'set': 1, 'unmarked': 0}}

    def test_should_count_an_issue_range_set_and_left_unmarked(self):
        annotated = _empty_annotated()
        counts = count_citation_numbers(
            [{JatsSubFieldNames.REFERENCE_ISSUE: '3\u20134'}],
            annotated,
            [_reference_sequence(
                annotated, 1,
                ('12', 'B-<volume>'), ('(', None), ('3', None), ('-', None), ('4', None),
                (')', None)
            )]
        )
        assert counts['<issue>'] == {'set': 1, 'unmarked': 1}

    def test_should_not_count_a_number_the_reference_does_not_set(self):
        annotated = _empty_annotated()
        counts = count_citation_numbers(
            [{JatsSubFieldNames.REFERENCE_FPAGE: '55'}],
            annotated,
            [_reference_sequence(annotated, 1, ('Journal', None), ('12', None))]
        )
        assert '<pages>' not in counts

    def test_should_take_the_values_of_the_jats_reference_the_sequence_aligned_to(self):
        annotated = _empty_annotated()
        counts = count_citation_numbers(
            [
                {JatsSubFieldNames.REFERENCE_YEAR: '1999'},
                {JatsSubFieldNames.REFERENCE_YEAR: '2001'},
            ],
            annotated,
            [_reference_sequence(annotated, 2, ('2001', 'B-<date>'), ('1999', None))]
        )
        assert counts == {'<date>': {'set': 1, 'unmarked': 0}}

    def test_should_count_a_first_page_marked_where_any_occurrence_is(self):
        annotated = _empty_annotated()
        counts = count_citation_numbers(
            [{JatsSubFieldNames.REFERENCE_FPAGE: '5'}],
            annotated,
            [_reference_sequence(
                annotated, 1,
                ('ed', None), ('.', None), ('5', None), (',', None),
                ('5', 'B-<pages>'), ('-', '<pages>'), ('9', '<pages>')
            )]
        )
        assert counts['<pages>'] == {'set': 1, 'unmarked': 0}


def _sequence(*labelled_tokens: Tuple[str, Optional[str]]) -> List[LabeledLayoutModelData]:
    return _reference_sequence(_empty_annotated(), 1, *labelled_tokens)


class TestHasNumbersApart:
    def test_should_accept_volume_issue_and_pages_side_by_side(self):
        assert not has_numbers_apart(_sequence(
            ('12', 'B-<volume>'), ('(', None), ('3', 'B-<issue>'), (')', None),
            (':', None), ('5', 'B-<pages>'), ('-', '<pages>'), ('9', '<pages>')
        ))

    def test_should_flag_an_unlabelled_number_between_volume_and_pages(self):
        assert has_numbers_apart(_sequence(
            ('12', 'B-<volume>'), ('(', None), ('3', None), (')', None),
            (':', None), ('5', 'B-<pages>'), ('-', '<pages>'), ('9', '<pages>')
        ))

    def test_should_flag_a_page_range_labelled_as_two_spans_far_apart(self):
        assert has_numbers_apart(_sequence(
            ('(', None), ('1', 'B-<pages>'), ('-', None), ('2', None), (')', None),
            (':', None), ('1', None), ('-', None), ('7', 'B-<pages>')
        ))

    def test_should_not_flag_a_number_outside_the_labelled_numbers(self):
        assert not has_numbers_apart(_sequence(
            ('cited', None), ('15', None), (';', None), ('12', 'B-<volume>'),
            ('(', None), ('3', 'B-<issue>'), (')', None)
        ))

    def test_should_not_flag_a_number_another_label_carries(self):
        assert not has_numbers_apart(_sequence(
            ('12', 'B-<volume>'), ('(', None), ('1999', 'B-<date>'), (')', None),
            ('5', 'B-<pages>')
        ))
