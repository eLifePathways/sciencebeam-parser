import logging
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import List, NamedTuple, Optional, Tuple

from sciencebeam_parser.models.llm.cache import CachingLlmClient, get_response_cache
from sciencebeam_parser.models.llm.client import (
    FIRST_ATTEMPT,
    LlmClient,
    LlmCompletionClient,
    LlmRequestError,
    LlmTruncatedResponseError,
    get_response_content
)
from sciencebeam_parser.models.llm.config import LlmConfigError, LlmEngineConfig
from sciencebeam_parser.models.llm.decode import (
    count_unclaimed_lines,
    EVIDENCE_RESPONSE_SCHEMA,
    LINES_RESPONSE_SCHEMA,
    LlmInputTooLargeError,
    LlmMalformedResponseError,
    LlmResponseError,
    decode_evidence_response,
    decode_line_starts_response,
    clip_regions_to_core,
    decode_regions,
    get_line_numbers,
    get_line_windows,
    halve_window,
    LineWindow,
    widen_window,
    get_regions_response_schema,
    iter_labels_for_regions,
    merge_adjacent_regions,
    render_numbered_line_texts,
    render_numbered_lines
)
from sciencebeam_parser.models.llm.features import get_feature_column_index
from sciencebeam_parser.models.llm.prompt import get_prompt
from sciencebeam_parser.models.llm.tasks import (
    get_citation_labels,
    get_segmentation_region_names
)
from sciencebeam_parser.models.llm.telemetry import llm_span, set_response_attributes
from sciencebeam_parser.models.llm.usage import record_llm_usage
from sciencebeam_parser.models.llm.values import (
    decode_batched_values_response,
    get_batched_values_response_schema,
    render_numbered_references
)
from sciencebeam_parser.models.model_impl import ModelImpl
from sciencebeam_parser.utils.telemetry import get_trace_id


LOGGER = logging.getLogger(__name__)


class WindowAnswer(NamedTuple):
    window: LineWindow
    regions: Optional[List[Tuple[int, int, str]]]
    touching: int


LINE_STATUS_FEATURE_NAME = 'line_status'
WHOLE_LINE_TEXT_FEATURE_NAME = 'whole_line_text'

LINES_SHAPE = 'lines'
EVIDENCE_SHAPE = 'evidence'
VALUES_SHAPE = 'values'
REGIONS_SHAPE = 'regions'

LINE_BASED_SHAPES = (LINES_SHAPE, EVIDENCE_SHAPE)

SUPPORTED_RESPONSE_SHAPES = (LINES_SHAPE, EVIDENCE_SHAPE, VALUES_SHAPE, REGIONS_SHAPE)


def _get_content_or_none(response_json) -> Optional[str]:
    """The raw content even when it will fail to decode, so the trace shows it."""
    choices = response_json.get('choices') or []
    if not choices:
        return None
    return choices[0].get('message', {}).get('content')


class LlmModelImpl(ModelImpl):
    def __init__(
        self,
        config: LlmEngineConfig,
        client: Optional[LlmCompletionClient] = None,
        response_cache_dir: Optional[str] = None
    ):
        if config.response_shape not in SUPPORTED_RESPONSE_SHAPES:
            raise LlmConfigError(
                f'unsupported response_shape {config.response_shape!r};'
                f' supported: {list(SUPPORTED_RESPONSE_SHAPES)}'
            )
        self.config = config
        self.client = client if client is not None else LlmClient(config)
        if response_cache_dir:
            self.client = CachingLlmClient(
                config, self.client, get_response_cache(response_cache_dir)
            )
        if config.response_shape == VALUES_SHAPE:
            self.labels = get_citation_labels()
        elif config.response_shape == REGIONS_SHAPE:
            self.labels = get_segmentation_region_names()
        else:
            self.labels = []
        self.line_status_index = (
            get_feature_column_index(config.task, LINE_STATUS_FEATURE_NAME)
            if config.response_shape in LINE_BASED_SHAPES else -1
        )
        # Segmentation's rows are already lines, so the line text is a feature
        # column rather than something to rebuild from token rows.
        self.whole_line_text_index = (
            get_feature_column_index(config.task, WHOLE_LINE_TEXT_FEATURE_NAME)
            if config.response_shape == REGIONS_SHAPE else -1
        )

    def __repr__(self) -> str:
        return '%s(task=%r, model=%r, shape=%r, prompt=%r)' % (
            type(self).__name__, self.config.task, self.config.model,
            self.config.response_shape, self.config.prompt_version
        )

    def preload(self):
        self.client.validate_configuration()

    def predict_labels(
        self,
        texts: List[List[str]],
        features: List[List[List[str]]],
        output_format: Optional[str] = None
    ) -> List[List[Tuple[str, str]]]:
        if output_format:
            raise NotImplementedError(
                f'{type(self).__name__} does not support output_format={output_format!r}'
            )
        if self.config.response_shape == VALUES_SHAPE:
            return self._predict_labels_in_batches(texts)
        if self.config.response_shape == REGIONS_SHAPE:
            return [
                self._predict_regions_for_document(sequence_texts, sequence_features)
                for sequence_texts, sequence_features in zip(texts, features)
            ]
        return [
            self._predict_labels_for_sequence(sequence_texts, sequence_features)
            for sequence_texts, sequence_features in zip(texts, features)
        ]

    def _predict_labels_in_batches(
        self, texts: List[List[str]]
    ) -> List[List[Tuple[str, str]]]:
        # An empty reference has nothing to ask about, and sending one would put a
        # blank slot in the batch for the model to misnumber against.
        wanted = [index for index, tokens in enumerate(texts) if tokens]
        if len(wanted) != len(texts):
            LOGGER.info(
                'llm %s: skipping %d empty reference(s) of %d',
                self.config.task, len(texts) - len(wanted), len(texts)
            )
        if not wanted:
            return [[] for _ in texts]
        labelled_by_index = self._predict_labels_for_non_empty(
            [texts[index] for index in wanted]
        )
        results: List[List[Tuple[str, str]]] = [[] for _ in texts]
        for index, labelled in zip(wanted, labelled_by_index):
            results[index] = labelled
        return results

    def _predict_labels_for_non_empty(
        self, texts: List[List[str]]
    ) -> List[List[Tuple[str, str]]]:
        batch_size = max(1, self.config.max_references_per_request)
        batches = [
            texts[start:start + batch_size]
            for start in range(0, len(texts), batch_size)
        ]
        workers = max(1, min(self.config.max_concurrent_requests, len(batches)))
        if workers == 1 or len(batches) == 1:
            per_batch = [self._predict_labels_splitting_on_truncation(batch)
                         for batch in batches]
        else:
            # Batches are independent, so the wall-clock is the slowest batch
            # rather than their sum. Order is preserved by mapping rather than
            # completion order, and the first exception propagates.
            #
            # Each batch runs in a copy of the calling context, because a worker
            # thread starts with none. Two things ride in it: without the parent
            # span a batch's calls belong to no document, and the request's usage
            # accumulator is unbound rather than stale, so what a batch spends is
            # recorded nowhere. The copies are taken here rather than in the
            # worker, where there would be nothing left to copy, and one per
            # batch, since a context cannot be entered twice at once.
            with ThreadPoolExecutor(max_workers=workers) as pool:
                per_batch = list(pool.map(
                    lambda context, batch: context.run(
                        self._predict_labels_splitting_on_truncation, batch
                    ),
                    [copy_context() for _ in batches],
                    batches
                ))
        return [labelled for batch in per_batch for labelled in batch]

    def _predict_labels_splitting_on_truncation(
        self, token_lists: List[List[str]]
    ) -> List[List[Tuple[str, str]]]:
        """Halve a batch whose answer ran out of room, and ask about each half.

        A truncated answer is unusable — the engine cannot tell a field that was
        cut off from one that was never sent — so the alternative is losing the
        whole document. Halving costs at most one extra call per split and
        recovers a batch that was simply too long to answer in one response.

        A single reference that still truncates raises: its answer is already
        many times the size of its input, which is a generation that will not
        terminate rather than a batch to divide further.
        """
        try:
            return self._retrying_on_malformed(
                f'{len(token_lists)}-reference',
                lambda attempt: self._predict_labels_from_values(token_lists, attempt)
            )
        except LlmTruncatedResponseError:
            if len(token_lists) <= 1:
                raise
            middle = len(token_lists) // 2
            LOGGER.warning(
                'llm %s: answer for %d references hit the output limit;'
                ' asking again as %d and %d',
                self.config.task, len(token_lists), middle, len(token_lists) - middle
            )
            return (
                self._predict_labels_splitting_on_truncation(token_lists[:middle])
                + self._predict_labels_splitting_on_truncation(token_lists[middle:])
            )

    def _retrying_on_malformed(self, describe: str, issue):
        """Ask again when the response cannot be parsed.

        Generation is not bit-reproducible even at temperature 0, so a second
        request often parses where the first did not. Bounded, and confined to
        parse failures: a strictness setting that fires is a decision, and
        repeating the request would spend tokens on the same answer.

        `issue` is given the attempt number, which is what tells a repeat of the
        same request apart from the call before it.
        """
        attempts = max(0, self.config.max_malformed_response_retries) + 1
        for attempt in range(attempts):
            try:
                return issue(attempt)
            except LlmMalformedResponseError as exc:
                if attempt + 1 >= attempts:
                    raise
                LOGGER.warning(
                    'llm %s: %s response could not be parsed, asking again'
                    ' (attempt %d of %d): %s',
                    self.config.task, describe, attempt + 2, attempts, exc
                )
        raise AssertionError('unreachable')

    def _get_content(self, response_json, token_count: int) -> str:
        try:
            return get_response_content(response_json, self.config.max_output_tokens)
        except LlmTruncatedResponseError as exc:
            # Re-raised as its own class rather than the base one, so a caller can
            # tell a response that ran out of room from one that failed outright.
            raise LlmTruncatedResponseError(self._describe(exc, token_count)) from exc
        except LlmRequestError as exc:
            raise LlmRequestError(self._describe(exc, token_count)) from exc

    def _describe(self, exc: Exception, token_count: int) -> str:
        return (
            f'{exc} [task={self.config.task!r} model={self.config.model!r}'
            f' shape={self.config.response_shape!r}'
            f' prompt={self.config.prompt_version!r} tokens={token_count}]'
        )

    def _check_dropped_fields(self, dropped: int, reference_count: int) -> None:
        if not dropped:
            return
        message = (
            f'{dropped} field(s) across {reference_count} reference(s) could not be'
            ' located and were dropped; a region that is not a reference list is'
            ' the usual cause'
        )
        if self.config.dropped_field_raises:
            raise LlmResponseError(message)
        LOGGER.warning('llm %s: %s', self.config.task, message)

    def _check_unanswered_references(self, unanswered: int, reference_count: int) -> None:
        if not unanswered:
            return
        message = (
            f'{unanswered} of {reference_count} reference(s) in the batch are still'
            ' unanswered after asking again, and are left unlabelled'
        )
        if self.config.unanswered_reference_raises:
            raise LlmResponseError(message)
        LOGGER.warning('llm %s: %s', self.config.task, message)

    def _check_evidence(self, mismatches: int) -> None:
        if not mismatches:
            return
        message = (
            f'{mismatches} reference(s) quoted words that are not on the line they'
            ' named, or the line below it'
        )
        if self.config.evidence_mismatch_raises:
            raise LlmResponseError(message)
        LOGGER.warning('llm %s: %s', self.config.task, message)

    def _check_unclaimed_lines(self, unclaimed: int, line_count: int) -> None:
        """Lines no region claimed become `<other>` and leave the output.

        A few are what the shape is for: running heads, footers and page numbers
        are stepped over rather than named. A large share is a different thing —
        a model that stopped reading part way leaves the rest unclaimed, and that
        silently drops whole sections rather than mislabelling them.
        """
        if not unclaimed:
            return
        share = unclaimed / line_count
        if share < self.config.warn_unclaimed_line_share:
            LOGGER.info(
                'llm %s: %d of %d line(s) belong to no region',
                self.config.task, unclaimed, line_count
            )
            return
        LOGGER.warning(
            'llm %s: %d of %d line(s) (%.0f%%) belong to no region, which is more'
            ' than running heads and page numbers account for; the response may'
            ' stop short of the document',
            self.config.task, unclaimed, line_count, 100 * share
        )

    def _check_input_size(self, line_count: int, token_count: int) -> None:
        """A references region far larger than a reference list is a segmentation
        failure upstream, not something to extract from. Warn rather than raise by
        default: raising would fail exactly the documents where the CRF engine
        produces poor output, which flatters a comparison rather than informing it.

        A whole document is legitimately thousands of lines, so a shape that takes
        one says so rather than reading the size as a symptom.
        """
        if self.config.response_shape == REGIONS_SHAPE:
            suffix = '; a document this long may not label reliably in one call'
        else:
            suffix = (
                '; a references region this large is usually a mislabelled'
                ' segmentation region rather than a reference list, so check'
                ' whether the segmentation model labelled the right region'
            )
        if self.config.max_input_lines and line_count > self.config.max_input_lines:
            raise LlmInputTooLargeError(
                f'{line_count} lines ({token_count} tokens) exceeds'
                f' max_input_lines={self.config.max_input_lines}{suffix}'
            )
        if self.config.warn_input_lines and line_count > self.config.warn_input_lines:
            LOGGER.warning(
                'llm %s input is %d lines (%d tokens)%s',
                self.config.task, line_count, token_count, suffix
            )

    def _predict_regions_for_document(
        self,
        tokens: List[str],
        feature_rows: List[List[str]]
    ) -> List[Tuple[str, str]]:
        if not tokens:
            return []
        line_texts = self._get_line_texts(feature_rows)
        windows = get_line_windows(
            len(line_texts), self.config.window_lines, self.config.window_overlap
        )
        # The limit bounds one request rather than the document, since a request is
        # what the model has to answer. Without windowing the single window is the
        # document, so this is the same check it has always been; with it, a long
        # document is split rather than refused.
        self._check_input_size(
            max(window.context_end - window.context_start for window in windows),
            len(tokens)
        )
        if len(windows) > 1:
            LOGGER.info(
                'llm %s: %d lines over %d window(s) of %d',
                self.config.task, len(line_texts), len(windows),
                self.config.window_lines
            )
        regions, touching = self._predict_regions_over_windows(line_texts, windows)
        merged = merge_adjacent_regions(regions)
        labels = iter_labels_for_regions(merged, len(line_texts))
        unclaimed = count_unclaimed_lines(merged, len(line_texts))
        self._check_unclaimed_lines(unclaimed, len(line_texts))
        LOGGER.info(
            'llm labelled %d lines as %d region(s), %d line(s) unclaimed,'
            ' %d touching pair(s) (model=%r)',
            len(line_texts), len(merged), unclaimed, touching, self.config.model
        )
        return list(zip(tokens, labels))

    def _predict_regions_over_windows(
        self, line_texts: List[str], windows: List[LineWindow]
    ) -> Tuple[List[Tuple[int, int, str]], int]:
        def run(window: LineWindow) -> List[WindowAnswer]:
            return self._answers_for_window(line_texts, window)

        workers = max(1, min(self.config.max_concurrent_requests, len(windows)))
        if workers == 1 or len(windows) == 1:
            per_window = [run(window) for window in windows]
        else:
            # A window is independent of the others, so the wall-clock is the
            # slowest rather than their sum. Each runs in a copy of the calling
            # context, for the parent span and the usage accumulator, as the
            # citation batches do.
            with ThreadPoolExecutor(max_workers=workers) as pool:
                per_window = list(pool.map(
                    lambda context, window: context.run(run, window),
                    [copy_context() for _ in windows],
                    windows
                ))
        answers = [answer for window_answers in per_window for answer in window_answers]
        regions: List[Tuple[int, int, str]] = []
        touching = failed = 0
        for window, window_regions, window_touching in answers:
            if window_regions is None:
                if not regions:
                    # Carrying works because it continues a region already
                    # established. The first window has nothing before it, and
                    # `other` is the one label no field is read from, so filling
                    # it that way would return a document silently missing its
                    # opening -- title, authors and affiliations included --
                    # while still looking like an answer.
                    where = (
                        'the only window' if len(answers) == 1 else 'the first window'
                    )
                    raise LlmMalformedResponseError(
                        f'{where}, covering lines {window.core_start}'
                        f'..{window.core_end - 1}, failed and there is no region'
                        ' before it to carry'
                    )
                failed += 1
                regions.append((window.core_start, window.core_end - 1, regions[-1][2]))
                continue
            if len(answers) > 1:
                LOGGER.info(
                    'llm %s: window core %d..%d answered %d region(s): %s',
                    self.config.task, window.core_start, window.core_end,
                    len(window_regions),
                    ', '.join(
                        f'{start}-{end}:{name}'
                        for start, end, name in window_regions[:6]
                    )
                )
            regions.extend(window_regions)
            touching += window_touching
        if failed:
            LOGGER.warning(
                'llm %s: %d of %d window(s) failed and were carried',
                self.config.task, failed, len(answers)
            )
        return regions, touching

    def _answers_for_window(
        self, line_texts: List[str], window: LineWindow
    ) -> List[WindowAnswer]:
        """One answer per piece of the window, in order; a failed piece has no regions.

        One window must not cost the document. A core whose window fails is
        carried by whatever ran before it, which is what a document mostly does
        anyway -- regions are long and few. The count is reported rather than
        absorbed, because a run where this fires often is not measuring the model.
        """
        try:
            return [WindowAnswer(window, *self._retrying_on_malformed(
                f'{window.core_end - window.core_start}-line window',
                lambda attempt: self._regions_for_window(line_texts, window, (attempt,))
            ))]
        except LlmTruncatedResponseError as exc:
            return self._answers_for_halves(line_texts, window, exc)
        except LlmResponseError as exc:
            # Asking again with the same input is known to buy nothing --
            # a rejected response reproduces exactly. Asking with more
            # context either side does not: the answer is stable for a
            # given input and turns on a line of it, so a wider window is
            # a different question rather than the same one repeated.
            wider = widen_window(window, len(line_texts), self.config.window_overlap)
            if wider != window:
                try:
                    return [WindowAnswer(window, *self._retrying_on_malformed(
                        f'{window.core_end - window.core_start}-line window, wider',
                        lambda attempt: self._regions_for_window(
                            line_texts, wider, (attempt,)
                        )
                    ))]
                except LlmTruncatedResponseError as wider_exc:
                    return self._answers_for_halves(line_texts, window, wider_exc)
                except LlmResponseError:
                    pass
            return [self._failed_window_answer(window, exc)]

    def _answers_for_halves(
        self, line_texts: List[str], window: LineWindow, exc: LlmTruncatedResponseError
    ) -> List[WindowAnswer]:
        halves = halve_window(window, len(line_texts), self.config.window_overlap)
        if halves is None:
            return [self._failed_window_answer(window, exc)]
        first, second = halves
        LOGGER.warning(
            'llm %s: answer for lines %d..%d hit the output limit;'
            ' asking again as %d..%d and %d..%d',
            self.config.task, window.core_start, window.core_end - 1,
            first.core_start, first.core_end - 1,
            second.core_start, second.core_end - 1
        )
        return (
            self._answers_for_window(line_texts, first)
            + self._answers_for_window(line_texts, second)
        )

    def _failed_window_answer(self, window: LineWindow, exc: Exception) -> WindowAnswer:
        LOGGER.warning(
            'llm %s: window covering lines %d..%d failed (%s);'
            ' carrying the region before it',
            self.config.task, window.core_start, window.core_end,
            type(exc).__name__
        )
        return WindowAnswer(window, None, 0)

    def _regions_for_window(
        self,
        line_texts: List[str],
        window: LineWindow,
        attempt: Tuple[int, ...] = FIRST_ATTEMPT
    ) -> Tuple[List[Tuple[int, int, str]], int]:
        window_texts = line_texts[window.context_start:window.context_end]
        prompt = get_prompt(
            self.config.task,
            self.config.prompt_version,
            render_numbered_line_texts(window_texts, self.config.max_line_chars)
        )
        with llm_span(self.config, prompt, self.config.record_trace_content) as span:
            response_json = self.client.get_completion(
                prompt, get_regions_response_schema(self.labels), attempt
            )
            record_llm_usage(self.config.task, response_json)
            span.set_attribute('sciencebeam.input_lines', len(window_texts))
            set_response_attributes(
                span, response_json, _get_content_or_none(response_json),
                self.config.record_trace_content
            )
            LOGGER.info(
                'llm %s: lines %d..%d answered (model=%r provider=%r trace=%s)',
                self.config.task, window.core_start, window.core_end - 1,
                self.config.model, response_json.get('provider'),
                get_trace_id(span) or '-'
            )
            content = self._get_content(response_json, len(window_texts))
            regions, touching = decode_regions(
                content, len(window_texts), self.labels
            )
        return clip_regions_to_core(regions, window), touching

    def _get_line_texts(self, feature_rows: List[List[str]]) -> List[str]:
        return [row[self.whole_line_text_index] for row in feature_rows]

    def _predict_labels_for_sequence(
        self,
        tokens: List[str],
        feature_rows: List[List[str]]
    ) -> List[Tuple[str, str]]:
        if not tokens:
            # A references region can come back empty, and there is nothing to ask
            # about. Returning early also keeps max() below off an empty sequence.
            return []
        line_status_values = [row[self.line_status_index] for row in feature_rows]
        line_numbers = get_line_numbers(line_status_values)
        self._check_input_size(max(line_numbers) + 1, len(tokens))
        prompt = get_prompt(
            self.config.task,
            self.config.prompt_version,
            render_numbered_lines(tokens, line_numbers)
        )
        is_evidence = self.config.response_shape == EVIDENCE_SHAPE
        schema = EVIDENCE_RESPONSE_SCHEMA if is_evidence else LINES_RESPONSE_SCHEMA
        return self._retrying_on_malformed(
            f'{max(line_numbers) + 1}-line',
            lambda attempt: self._label_sequence_once(
                prompt, schema, tokens, line_numbers, line_status_values, is_evidence,
                (attempt,)
            )
        )

    def _label_sequence_once(
        self,
        prompt: str,
        schema,
        tokens: List[str],
        line_numbers: List[int],
        line_status_values: List[str],
        is_evidence: bool,
        attempt: Tuple[int, ...] = FIRST_ATTEMPT
    ) -> List[Tuple[str, str]]:
        with llm_span(self.config, prompt, self.config.record_trace_content) as span:
            response_json = self.client.get_completion(prompt, schema, attempt)
            record_llm_usage(self.config.task, response_json)
            span.set_attribute('sciencebeam.input_lines', max(line_numbers) + 1)
            span.set_attribute('sciencebeam.input_tokens', len(tokens))
            set_response_attributes(
                span, response_json, _get_content_or_none(response_json),
                self.config.record_trace_content
            )
            content = self._get_content(response_json, len(tokens))
            if is_evidence:
                labeled, mismatches = decode_evidence_response(
                    content, tokens, line_status_values
                )
                span.set_attribute('sciencebeam.evidence_mismatches', mismatches)
                self._check_evidence(mismatches)
            else:
                labeled = decode_line_starts_response(
                    content, tokens, line_status_values
                )
        LOGGER.info(
            'llm labelled %d tokens over %d lines'
            ' (model=%r provider=%r trace=%s)',
            len(tokens), max(line_numbers) + 1, self.config.model,
            response_json.get('provider'), get_trace_id(span) or '-'
        )
        return labeled

    def _predict_labels_from_values(
        self, token_lists: List[List[str]], malformed_attempt: int = 0
    ) -> List[List[Tuple[str, str]]]:
        """One call per batch, then a smaller call for whatever it left out.

        Skipped references are always at the end of the batch, so asking again
        for just those puts them at the start of a short batch instead. Retrying
        the missing ones, rather than shrinking every batch, keeps the batch size
        a throughput setting: a smaller batch means more batches, and it is the
        tail of each that goes missing.

        A batch of one that goes missing re-asks a request identical to the one
        before it, so each call here is numbered within the malformed attempt it
        belongs to.
        """
        labeled, missing = self._predict_labels_for_one_batch(
            token_lists, (malformed_attempt, 0)
        )
        for attempt in range(self.config.max_missing_reference_retries):
            if not missing:
                break
            LOGGER.info(
                'llm %s: asking again for %d reference(s) the batch left out'
                ' (attempt %d)',
                self.config.task, len(missing), attempt + 1
            )
            retried, still_missing_in_retry = self._predict_labels_for_one_batch(
                [token_lists[index] for index in missing],
                (malformed_attempt, attempt + 1)
            )
            recovered = [
                index for position, index in enumerate(missing)
                if position not in set(still_missing_in_retry)
            ]
            for position, index in enumerate(missing):
                labeled[index] = retried[position]
            missing = [missing[position] for position in still_missing_in_retry]
            if not recovered:
                # The model is not going to answer for these; another identical
                # request would only cost tokens.
                break
        self._check_unanswered_references(len(missing), len(token_lists))
        return labeled

    def _predict_labels_for_one_batch(
        self,
        token_lists: List[List[str]],
        attempt: Tuple[int, ...] = FIRST_ATTEMPT
    ) -> Tuple[List[List[Tuple[str, str]]], List[int]]:
        token_count = sum(len(tokens) for tokens in token_lists)
        prompt = get_prompt(
            self.config.task,
            self.config.prompt_version,
            render_numbered_references(token_lists)
        )
        with llm_span(self.config, prompt, self.config.record_trace_content) as span:
            response_json = self.client.get_completion(
                prompt, get_batched_values_response_schema(self.labels), attempt
            )
            record_llm_usage(self.config.task, response_json)
            span.set_attribute('sciencebeam.input_tokens', token_count)
            span.set_attribute('sciencebeam.batch_size', len(token_lists))
            set_response_attributes(
                span, response_json, _get_content_or_none(response_json),
                self.config.record_trace_content
            )
            content = self._get_content(response_json, token_count)
            labeled, dropped, missing = decode_batched_values_response(
                content, token_lists, self.labels
            )
            span.set_attribute('sciencebeam.dropped_fields', dropped)
            span.set_attribute('sciencebeam.unanswered_references', len(missing))
            self._check_dropped_fields(dropped, len(token_lists))
        LOGGER.info(
            'llm labelled %d references, %d tokens'
            ' (model=%r provider=%r trace=%s)',
            len(token_lists), token_count, self.config.model,
            response_json.get('provider'), get_trace_id(span) or '-'
        )
        return labeled, missing
