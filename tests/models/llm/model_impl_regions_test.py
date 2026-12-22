"""The regions shape through `predict_labels`, where segmentation differs from
every other task: its rows are already lines, so the text is a feature column.
"""
import json
import re
from typing import Any, Callable, List, Mapping, Set

import pytest

from sciencebeam_parser.models.llm.client import FIRST_ATTEMPT

from sciencebeam_parser.models.llm.config import LlmEngineConfig
from sciencebeam_parser.models.llm.decode import (
    LlmInputTooLargeError, LlmMalformedResponseError
)
from sciencebeam_parser.models.llm.features import get_feature_column_index
from sciencebeam_parser.models.llm.model_impl import LlmModelImpl

from tests.models.llm.model_impl_test import FakeClient, FakeContent


SEGMENTATION_CONFIG = {
    'task': 'segmentation',
    'model': 'qwen/qwen3.5-9b',
    'prompt_version': 'regions-v1',
    'response_shape': 'regions',
    'provider': 'venice',
}

SEGMENTATION_LINE_TEXTS = ['Title of it', 'Introduction', 'References', '[1] Smith']

WHOLE_LINE_TEXT_INDEX = get_feature_column_index('segmentation', 'whole_line_text')


def segmentation_feature_rows():
    """Segmentation's rows are lines, so one row per line and the text is a column."""
    return [
        ['x'] * WHOLE_LINE_TEXT_INDEX + [line_text]
        for line_text in SEGMENTATION_LINE_TEXTS
    ]


SEGMENTATION_TOKENS = ['Title', 'Introduction', 'References', '[1]']


def get_segmentation_model_impl(content: FakeContent = None, **overrides):
    return LlmModelImpl(
        LlmEngineConfig.from_model_config({**SEGMENTATION_CONFIG, **overrides}),
        client=FakeClient(content=content)
    )


def get_regions_content(*regions) -> str:
    """Regions are given 1-based, as the prompt numbers them."""
    return json.dumps({
        'regions': [
            {'start': start + 1, 'end': end + 1, 'label': label}
            for start, end, label in regions
        ]
    })


class TestLlmModelImplRegionsShape:
    def test_should_resolve_the_whole_line_text_column_by_name(self):
        model_impl = get_segmentation_model_impl(get_regions_content((0, 3, 'front_matter')))
        assert model_impl.whole_line_text_index == WHOLE_LINE_TEXT_INDEX

    def test_should_label_every_row(self):
        model_impl = get_segmentation_model_impl(
            get_regions_content(
                (0, 0, 'front_matter'), (1, 1, 'body'), (2, 3, 'references')
            )
        )
        result = model_impl.predict_labels(
            [SEGMENTATION_TOKENS], [segmentation_feature_rows()]
        )
        assert result[0] == [
            ('Title', 'B-<header>'),
            ('Introduction', 'B-<body>'),
            ('References', 'B-<references>'),
            ('[1]', 'I-<references>'),
        ]

    def test_should_prompt_with_the_line_text_rather_than_the_row_token(self):
        model_impl = get_segmentation_model_impl(get_regions_content((0, 3, 'front_matter')))
        model_impl.predict_labels([SEGMENTATION_TOKENS], [segmentation_feature_rows()])
        prompt = model_impl.client.prompts[0]
        assert '1\tTitle of it' in prompt
        assert '4\t[1] Smith' in prompt

    def test_should_close_the_label_set_in_the_schema_it_sends(self):
        model_impl = get_segmentation_model_impl(get_regions_content((0, 3, 'front_matter')))
        assert model_impl.labels == [
            'front_matter', 'body', 'acknowledgements', 'appendix', 'references',
            'other',
        ]

    def test_should_return_nothing_for_an_empty_document(self):
        model_impl = get_segmentation_model_impl(get_regions_content((0, 3, 'front_matter')))
        assert model_impl.predict_labels([[]], [[]]) == [[]]

    def test_should_raise_when_the_document_exceeds_max_input_lines(self):
        model_impl = get_segmentation_model_impl(
            get_regions_content((0, 3, 'front_matter')), max_input_lines=2
        )
        with pytest.raises(LlmInputTooLargeError, match='may not label reliably'):
            model_impl.predict_labels(
                [SEGMENTATION_TOKENS], [segmentation_feature_rows()]
            )


WINDOWED = {'window_lines': 2, 'window_overlap': 0, 'max_concurrent_requests': 1}

FIRST_WINDOW_ANSWER = json.dumps(
    {'regions': [{'start': 1, 'end': 2, 'label': 'front_matter'}]}
)


class TestWindowThatFails:
    """A window whose call fails is carried by the region before it. The first
    window has no region before it."""

    def test_should_fail_the_document_when_the_first_window_fails(self):
        model_impl = get_segmentation_model_impl(content='not json', **WINDOWED)
        with pytest.raises(LlmMalformedResponseError) as exc_info:
            model_impl.predict_labels(
                [SEGMENTATION_TOKENS], [segmentation_feature_rows()]
            )
        assert 'no region before it to carry' in str(exc_info.value)

    def test_should_carry_the_previous_region_when_a_later_window_fails(self):
        model_impl = get_segmentation_model_impl(
            content=[FIRST_WINDOW_ANSWER, 'not json'], **WINDOWED
        )
        result = model_impl.predict_labels(
            [SEGMENTATION_TOKENS], [segmentation_feature_rows()]
        )
        assert [label for _, label in result[0]] == [
            'B-<header>', 'I-<header>', 'I-<header>', 'I-<header>'
        ]


LINE_LABELS = ['front_matter'] * 3 + ['body'] * 4 + ['references']

LINE_TEXT_PATTERN = re.compile(r'^(\d+)\tLine text (\d+)$', re.MULTILINE)


def document_feature_rows():
    return [
        ['x'] * WHOLE_LINE_TEXT_INDEX + [f'Line text {index}']
        for index in range(len(LINE_LABELS))
    ]


DOCUMENT_TOKENS = [f'token{index}' for index in range(len(LINE_LABELS))]

CUT_OFF_ANSWER = '{"regions": [{"start": 1, "end": 2, "lab'


class CuttingOffClient:
    """Cuts off the answer for any window `cuts_off` picks; otherwise labels each
    line it was sent by `LINE_LABELS`."""
    def __init__(
        self,
        cuts_off: Callable[[Set[int]], bool],
        malformed: Callable[[Set[int]], bool] = lambda lines: False,
        **cut_off_extra
    ):
        self.cuts_off = cuts_off
        self.malformed = malformed
        self.cut_off_extra = cut_off_extra or {'finish_reason': 'length'}
        self.windows: List[List[int]] = []

    def validate_configuration(self) -> None:
        pass

    def get_completion(
        self, prompt: str, response_schema: Mapping[str, Any], attempt=FIRST_ATTEMPT
    ):
        assert response_schema['type'] == 'object'
        assert len(attempt) == 1
        numbered = [
            (int(window_line), int(document_line))
            for window_line, document_line in LINE_TEXT_PATTERN.findall(prompt)
        ]
        document_lines = [document_line for _, document_line in numbered]
        self.windows.append(document_lines)
        if self.malformed(set(document_lines)):
            return {
                'choices': [{'message': {'content': 'not json'}, 'finish_reason': 'stop'}],
                'provider': 'Cloudflare'
            }
        if self.cuts_off(set(document_lines)):
            return {
                'choices': [{'message': {'content': CUT_OFF_ANSWER}, **self.cut_off_extra}],
                'usage': {'completion_tokens': 100},
                'provider': 'Cloudflare'
            }
        return {
            'choices': [{'message': {'content': json.dumps({'regions': [
                {'start': window_line, 'end': window_line,
                 'label': LINE_LABELS[document_line]}
                for window_line, document_line in numbered
            ]})}, 'finish_reason': 'stop'}],
            'provider': 'Cloudflare'
        }


EXPECTED_LABELS = (
    ['B-<header>', 'I-<header>', 'I-<header>']
    + ['B-<body>', 'I-<body>', 'I-<body>', 'I-<body>']
    + ['B-<references>']
)


def get_cutting_off_model_impl(client: CuttingOffClient, window_overlap: int, **overrides):
    return LlmModelImpl(
        LlmEngineConfig.from_model_config({
            **SEGMENTATION_CONFIG, 'window_overlap': window_overlap, **overrides
        }),
        client=client
    )


def predict_document(model_impl: LlmModelImpl) -> List[str]:
    result = model_impl.predict_labels([DOCUMENT_TOKENS], [document_feature_rows()])
    return [label for _, label in result[0]]


class TestWindowWhoseAnswerIsCutOff:
    def test_should_join_the_regions_of_the_two_halves(self, caplog):
        client = CuttingOffClient(lambda lines: len(lines) > 6)
        model_impl = get_cutting_off_model_impl(client, window_overlap=2)
        with caplog.at_level('WARNING'):
            labels = predict_document(model_impl)
        assert labels == EXPECTED_LABELS
        assert client.windows == [list(range(8)), list(range(6)), list(range(2, 8))]
        assert 'lines 0..7 hit the output limit; asking again as 0..3 and 4..7' in caplog.text

    def test_should_halve_a_half_whose_answer_is_cut_off_again(self):
        client = CuttingOffClient(lambda lines: len(lines) > 4)
        model_impl = get_cutting_off_model_impl(client, window_overlap=1)
        assert predict_document(model_impl) == EXPECTED_LABELS
        assert [len(window) for window in client.windows] == [8, 5, 3, 4, 5, 4, 3]

    def test_should_not_halve_a_window_whose_halves_would_be_under_the_overlap(self):
        client = CuttingOffClient(lambda lines: True)
        model_impl = get_cutting_off_model_impl(client, window_overlap=5)
        with pytest.raises(LlmMalformedResponseError, match='no region before it to carry'):
            predict_document(model_impl)
        assert len(client.windows) == 1

    def test_should_carry_a_failed_piece_from_the_piece_before_it(self):
        client = CuttingOffClient(lambda lines: 7 in lines)
        model_impl = get_cutting_off_model_impl(client, window_overlap=1)
        assert predict_document(model_impl) == EXPECTED_LABELS[:7] + ['I-<body>']

    def test_should_fail_the_document_when_its_first_piece_fails(self):
        client = CuttingOffClient(lambda lines: 0 in lines)
        model_impl = get_cutting_off_model_impl(client, window_overlap=1)
        with pytest.raises(LlmMalformedResponseError, match='no region before it to carry'):
            predict_document(model_impl)

    def test_should_halve_an_answer_that_used_all_output_tokens(self):
        client = CuttingOffClient(lambda lines: len(lines) > 6, finish_reason='stop')
        model_impl = get_cutting_off_model_impl(
            client, window_overlap=2, max_output_tokens=100
        )
        assert predict_document(model_impl) == EXPECTED_LABELS
        assert len(client.windows) == 3

    def test_should_not_widen_a_window_whose_answer_is_cut_off(self):
        client = CuttingOffClient(lambda lines: True)
        model_impl = get_cutting_off_model_impl(
            client, window_overlap=1, window_lines=4, max_concurrent_requests=1
        )
        with pytest.raises(LlmMalformedResponseError):
            predict_document(model_impl)
        assert all(len(window) <= 5 for window in client.windows)

    def test_should_halve_a_window_whose_wider_answer_is_cut_off(self):
        client = CuttingOffClient(
            cuts_off=lambda lines: len(lines) == 6,
            malformed=lambda lines: len(lines) == 5
        )
        model_impl = get_cutting_off_model_impl(
            client, window_overlap=1, window_lines=4, max_concurrent_requests=1
        )
        assert predict_document(model_impl) == EXPECTED_LABELS
        assert [len(window) for window in client.windows] == [
            5, 5, 6, 3, 4, 5, 5, 6, 4, 3
        ]

    def test_should_name_the_provider_of_each_call(self, caplog):
        client = CuttingOffClient(lambda lines: False)
        model_impl = get_cutting_off_model_impl(client, window_overlap=1)
        with caplog.at_level('INFO'):
            predict_document(model_impl)
        assert "lines 0..7 answered (model='qwen/qwen3.5-9b' provider='Cloudflare'" in caplog.text
