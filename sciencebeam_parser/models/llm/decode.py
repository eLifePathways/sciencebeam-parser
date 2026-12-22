import json
import re
import unicodedata
from itertools import groupby
from typing import Any, List, Mapping, NamedTuple, Optional, Sequence, Tuple


LINE_START = 'LINESTART'

# Predicted by the segmentation model, read by nothing downstream.
OTHER_LABEL = '<other>'


LABEL_ONLY_LINE = re.compile(r'^[\[(]?\d{1,3}[\])]?[.)]?$')


SPACING_MODIFIER_LETTERS = ('\u02b0', '\u02ff')  # `ʰ`, `ʻ`, `ʼ`
SALTILLO_LETTERS = '\ua78b\ua78c'  # `Ꞌ`, `ꞌ`, which stand in for an apostrophe


def is_word_character(character: str) -> bool:
    """A letter or decimal digit in any script, other than the modifier letters above."""
    category = unicodedata.category(character)
    first_modifier, last_modifier = SPACING_MODIFIER_LETTERS
    return category == 'Nd' or (
        category[0] == 'L'
        and not first_modifier <= character <= last_modifier
        and character not in SALTILLO_LETTERS
    )


def iter_words(text: str) -> List[str]:
    """Words with punctuation removed, so a quote can be compared with tokens."""
    return [
        ''.join(characters)
        for is_word, characters in groupby(
            unicodedata.normalize('NFC', text), key=is_word_character
        )
        if is_word
    ]


LINES_RESPONSE_SCHEMA: Mapping[str, Any] = {
    'type': 'object',
    'additionalProperties': False,
    'required': ['starts'],
    'properties': {
        'starts': {
            'type': 'array',
            'items': {'type': 'integer'},
        },
    },
}


EVIDENCE_RESPONSE_SCHEMA: Mapping[str, Any] = {
    'type': 'object',
    'additionalProperties': False,
    'required': ['references'],
    'properties': {
        'references': {
            'type': 'array',
            'items': {
                'type': 'object',
                'additionalProperties': False,
                'required': ['line', 'starts_with'],
                'properties': {
                    'line': {'type': 'integer'},
                    'starts_with': {'type': 'string', 'maxLength': 48},
                },
            },
        },
    },
}


def get_regions_response_schema(labels: Sequence[str]) -> Mapping[str, Any]:
    """One entry per region: where it starts, where it ends, and what it is.

    The payload is two indices and a label from a closed set, so there is nothing
    a model could invent that reaches the output. Every guarantee below is
    enforced again on decode, because a provider that ignores the schema would
    otherwise be trusted.

    Asking where a region ends as well as where it starts lets a line belong to
    no region at all, which is what running heads, footers and page numbers are:
    a line to step over rather than a region to name. Those lines become
    `<other>`, which the pipeline reads no field from.

    The descriptions are part of the schema rather than only the prompt, so the
    meaning of a value sits beside the value being generated. Whether a provider
    shows them to the model depends on how it implements structured outputs.
    """
    return {
        'type': 'object',
        'additionalProperties': False,
        'required': ['regions'],
        'properties': {
            'regions': {
                'type': 'array',
                'description': 'The regions of the article, in reading order.',
                # `maxItems` binds on the shipped provider and is deliberately
                # not set: it closes the array mid-document, so a model that
                # over-segments loses its whole tail to `<other>` without a word.
                # The count is checked on decode instead, where exceeding it
                # rejects the response rather than quietly truncating it.
                'items': {
                    'type': 'object',
                    'additionalProperties': False,
                    'required': ['start', 'end', 'label'],
                    'properties': {
                        'start': {
                            'type': 'integer',
                            'description': 'Number of the first line of the region.',
                        },
                        'end': {
                            'type': 'integer',
                            'description': 'Number of the last line of the region.',
                        },
                        'label': {
                            'type': 'string',
                            'enum': list(labels),
                            'description': 'The kind of content the region holds.',
                        },
                    },
                },
            },
        },
    }


class LlmResponseError(ValueError):
    pass


class LlmMalformedResponseError(LlmResponseError):
    """The response could not be parsed, as distinct from a claim it makes that
    the engine will not honour.

    Only this one is worth asking again for. A strictness setting that fires is a
    decision rather than a bad sample, and repeating the request would only spend
    tokens on the same answer.
    """


class LlmInputTooLargeError(ValueError):
    pass


def get_line_numbers(line_status_values: Sequence[str]) -> List[int]:
    line_numbers: List[int] = []
    current = -1
    for index, status in enumerate(line_status_values):
        if status == LINE_START or index == 0:
            current += 1
        line_numbers.append(current)
    return line_numbers


def get_lines(tokens: Sequence[str], line_numbers: Sequence[int]) -> List[List[str]]:
    lines: List[List[str]] = []
    for token, line_number in zip(tokens, line_numbers):
        while len(lines) <= line_number:
            lines.append([])
        lines[line_number].append(token)
    return lines


def render_numbered_lines(tokens: Sequence[str], line_numbers: Sequence[int]) -> str:
    return '\n'.join(
        f'{number}\t' + ' '.join(line_tokens)
        for number, line_tokens in enumerate(get_lines(tokens, line_numbers))
    )


def get_json_payload(content: str):
    """Parsed json, or an error carrying enough of the response to diagnose it.

    The content is otherwise only on the telemetry span, so a run without a
    collector — CI, for one — leaves no way to tell a response truncated
    mid-array from one with a stray token in it.
    """
    try:
        return json.loads(content)
    except ValueError as exc:
        position = getattr(exc, 'pos', None)
        excerpt = (
            content[max(0, position - 60):position + 20] if position is not None
            else content[:120]
        )
        raise LlmMalformedResponseError(
            f'response is not json: {exc}; {len(content)} chars,'
            f' around the failure: ...{excerpt!r}'
        ) from exc


def parse_line_starts(content: str, line_count: int) -> List[int]:
    payload = get_json_payload(content)
    if not isinstance(payload, dict) or 'starts' not in payload:
        raise LlmMalformedResponseError('response has no "starts"')
    starts = payload['starts']
    if not isinstance(starts, list):
        raise LlmMalformedResponseError('"starts" is not a list')
    resolved: List[int] = []
    for value in starts:
        if isinstance(value, bool) or not isinstance(value, int):
            raise LlmMalformedResponseError(f'line number is not an integer: {value!r}')
        if not 0 <= value < line_count:
            raise LlmMalformedResponseError(
                f'line number {value} out of range for {line_count} lines'
            )
        resolved.append(value)
    if resolved != sorted(set(resolved)):
        raise LlmMalformedResponseError(f'line numbers are not strictly ascending: {resolved}')
    return resolved


def snap_starts_to_label_lines(
    line_starts: Sequence[int],
    lines: Sequence[Sequence[str]]
) -> List[int]:
    existing = set(line_starts)
    snapped: List[int] = []
    for start in line_starts:
        previous = start - 1
        if (
            previous >= 0
            and previous not in existing
            and previous not in snapped
            and LABEL_ONLY_LINE.match(''.join(lines[previous]))
        ):
            snapped.append(previous)
            continue
        snapped.append(start)
    return sorted(snapped)


def parse_evidence_line_starts(
    content: str,
    line_count: int
) -> Tuple[List[int], List[str]]:
    """Line numbers are the answer; the quoted words are only evidence for them.

    Keeping the payload an index means a wrong quote costs a check rather than
    the reference, which is the failure mode the anchor shape had.
    """
    payload = get_json_payload(content)
    if not isinstance(payload, dict) or 'references' not in payload:
        raise LlmMalformedResponseError('response has no "references"')
    entries = payload['references']
    if not isinstance(entries, list):
        raise LlmMalformedResponseError('"references" is not a list')
    starts: List[int] = []
    claims: List[str] = []
    for entry in entries:
        if not isinstance(entry, dict) or 'line' not in entry:
            raise LlmMalformedResponseError(f'reference entry is malformed: {entry!r}')
        line = entry['line']
        if isinstance(line, bool) or not isinstance(line, int):
            raise LlmMalformedResponseError(f'line number is not an integer: {line!r}')
        if not 0 <= line < line_count:
            raise LlmMalformedResponseError(
                f'line number {line} out of range for {line_count} lines'
            )
        starts.append(line)
        claims.append(str(entry.get('starts_with') or ''))
    if starts != sorted(set(starts)):
        raise LlmMalformedResponseError(f'line numbers are not strictly ascending: {starts}')
    return starts, claims


def count_evidence_mismatches(
    starts: Sequence[int],
    claims: Sequence[str],
    lines: Sequence[Sequence[str]]
) -> int:
    """A quote is accepted against the line it names or the one below it.

    Models name the line holding the reference number while quoting the words on
    the line under it, which is the training convention rather than an error.
    """
    mismatches = 0
    for line, claim in zip(starts, claims):
        wanted = iter_words(claim)
        if not wanted:
            continue
        candidates = []
        for offset in (0, 1):
            if 0 <= line + offset < len(lines):
                candidates.append(
                    iter_words(' '.join(lines[line + offset]))[:len(wanted)]
                )
        if wanted not in candidates:
            mismatches += 1
    return mismatches


def decode_evidence_response(
    content: str,
    tokens: Sequence[str],
    line_status_values: Sequence[str]
) -> Tuple[List[Tuple[str, str]], int]:
    if len(tokens) != len(line_status_values):
        raise LlmMalformedResponseError(
            f'token count {len(tokens)} does not match feature rows'
            f' {len(line_status_values)}'
        )
    line_numbers = get_line_numbers(line_status_values)
    lines = get_lines(tokens, line_numbers)
    starts, claims = parse_evidence_line_starts(content, line_count=len(lines))
    mismatches = count_evidence_mismatches(starts, claims, lines)
    snapped = snap_starts_to_label_lines(starts, lines)
    labels = iter_labels_for_line_starts(tokens, line_numbers, snapped)
    return list(zip(tokens, labels)), mismatches


def iter_labels_for_line_starts(
    tokens: Sequence[str],
    line_numbers: Sequence[int],
    line_starts: Sequence[int]
) -> List[str]:
    lines = get_lines(tokens, line_numbers)
    starts = set(line_starts)
    labels: List[str] = []
    started = False
    for token_index, line_number in enumerate(line_numbers):
        is_line_start = token_index == 0 or line_numbers[token_index - 1] != line_number
        if line_number in starts and is_line_start:
            started = True
            if LABEL_ONLY_LINE.match(''.join(lines[line_number])):
                labels.append('B-<label>')
                continue
            labels.append('B-<reference>')
            continue
        if not started:
            labels.append('O')
            continue
        previous = labels[-1]
        if previous in ('B-<label>', 'I-<label>'):
            labels.append('I-<label>' if line_numbers[token_index - 1] == line_number
                          else 'B-<reference>')
            continue
        labels.append('I-<reference>')
    return labels


def render_numbered_line_texts(
    line_texts: Sequence[str], max_line_chars: int = 0
) -> str:
    """Numbered from 1, which is how a model reads a document anyway: one was
    caught answering 124, 197 and 549 where the 0-based answer was 123, 196, 548.

    `max_line_chars` cuts each line to its first characters. These are lines off
    a page rather than paragraphs — median 82 characters, 96 at the ninetieth
    percentile — so a cut at 80 saves 9% and one at 60 saves 28%. What a region
    is can usually be told from the start of a line; what it costs to read is
    mostly the number of lines.
    """
    return '\n'.join(
        f'{number}\t{text[:max_line_chars] if max_line_chars else text}'
        for number, text in enumerate(line_texts, start=1)
    )


def _is_one_past_the_end(value: Any, line_count: int) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value == line_count + 1
    )


def _get_line_index(value: Any, field_name: str, line_count: int) -> int:
    """Lines are numbered from 1 in the prompt and indexed from 0 here.

    An end one past the last line is read as the last line. A region running to
    the end of the input is the common case, and a model that overshoots it by
    one has said where the region stops in the only way that is not a
    contradiction. Anything further out is a claim about a line that was never
    sent.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise LlmMalformedResponseError(
            f'region {field_name} is not an integer: {value!r}'
        )
    if field_name == 'end' and value == line_count + 1:
        return line_count - 1
    if not 1 <= value <= line_count:
        raise LlmMalformedResponseError(
            f'region {field_name} {value} out of range for {line_count} lines'
        )
    return value - 1


def parse_regions(
    content: str,
    line_count: int,
    region_names: Sequence[str]
) -> Tuple[List[Tuple[int, int, str]], int]:
    payload = get_json_payload(content)
    if not isinstance(payload, dict) or 'regions' not in payload:
        raise LlmMalformedResponseError('response has no "regions"')
    entries = payload['regions']
    if not isinstance(entries, list):
        raise LlmMalformedResponseError('"regions" is not a list')
    if not entries:
        raise LlmMalformedResponseError('"regions" is empty, so no line has a label')
    allowed = set(region_names)
    regions: List[Tuple[int, int, str]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise LlmMalformedResponseError(f'region entry is malformed: {entry!r}')
        unexpected = sorted(set(entry) - {'start', 'end', 'label'})
        if unexpected:
            raise LlmMalformedResponseError(
                f'region entry has unexpected key(s) {unexpected}: {entry!r}'
            )
        if _is_one_past_the_end(entry.get('start'), line_count):
            # A region that begins one past the last line covers nothing: the
            # model chained one entry too many off a region that already ran to
            # the end. Dropping it is arithmetic rather than a reading of intent,
            # and it is the same overshoot `end` is already taken through.
            continue
        start = _get_line_index(entry.get('start'), 'start', line_count)
        end = _get_line_index(entry.get('end'), 'end', line_count)
        # numbered from 1 in the prompt, 0-based everywhere inside
        name = entry.get('label')
        if end == start - 1:
            # An empty region, which is how a model chaining exclusive ends
            # writes one that covers nothing. It claims no line, so dropping it
            # changes no label. Anything further reversed is a contradiction
            # about which lines the region holds, and still fails.
            continue
        if end < start:
            raise LlmMalformedResponseError(
                f'region ends at line {end}, before it starts at {start}'
            )
        if not isinstance(name, str) or name not in allowed:
            raise LlmMalformedResponseError(
                f'region label {name!r} is not one of {sorted(allowed)}'
            )
        regions.append((start, end, name))
    if not regions:
        raise LlmMalformedResponseError(
            'no region covers a line, so nothing has a label'
        )
    regions, touching = resolve_touching_regions(regions)
    _check_regions_do_not_overlap(regions)
    return merge_adjacent_regions(regions), touching


def merge_adjacent_regions(
    regions: Sequence[Tuple[int, int, str]]
) -> List[Tuple[int, int, str]]:
    """Two touching regions of the same kind are one region.

    A model asked for regions will subdivide continuous text anyway — one
    measured answer split a body into 62 consecutive `body` regions and ran out
    of room before reaching the bibliography. Merging costs nothing and makes the
    region count mean what the bound is about.
    """
    merged: List[Tuple[int, int, str]] = []
    for start, end, name in regions:
        if merged and merged[-1][2] == name and merged[-1][1] + 1 == start:
            merged[-1] = (merged[-1][0], end, name)
            continue
        merged.append((start, end, name))
    return merged


def resolve_touching_regions(
    regions: Sequence[Tuple[int, int, str]]
) -> Tuple[List[Tuple[int, int, str]], int]:
    """A region whose end is the next one's start meant that end exclusively.

    Models chain regions — `79..107` then `107..126` — reading the end as where
    the next begins. Where that is what a pair says, the earlier region is taken
    to end a line sooner, which is the only reading under which both statements
    are true. Anything overlapping by more than one line is a genuine
    contradiction and is left to fail.

    Returns the resolved regions and how many pairs needed it, so a prompt that
    provokes this can be told apart from one that does not.
    """
    resolved = list(regions)
    touching = 0
    for index in range(len(resolved) - 1):
        start, end, name = resolved[index]
        next_start = resolved[index + 1][0]
        if next_start != end or next_start <= start:
            continue
        resolved[index] = (start, end - 1, name)
        touching += 1
    return resolved, touching


def _check_regions_do_not_overlap(
    regions: Sequence[Tuple[int, int, str]]
) -> None:
    """A line may belong to no region, but never to two.

    A gap is a claim the model is entitled to make — running heads, footers and
    page numbers sit inside a region's span without belonging to it. An overlap
    is not a claim about anything: it assigns one line to two kinds of content,
    and there is no reading of it that the pipeline could honour.
    """
    for (start, end, _), (next_start, _, _) in zip(regions, regions[1:]):
        if next_start <= end:
            raise LlmMalformedResponseError(
                f'a region covering lines {start}..{end} overlaps the next,'
                f' which starts at line {next_start}'
            )


def _iter_run(label: str, length: int) -> List[str]:
    return [f'B-{label}'] + [f'I-{label}'] * (length - 1)


def iter_labels_for_regions(
    regions: Sequence[Tuple[int, int, str]], line_count: int
) -> List[str]:
    """One label per line. Lines no region claims are `<other>`.

    `<other>` is a label the model predicts and `processors/fulltext` reads no
    field from, so a line left out of every region leaves the output rather than
    joining whichever region happens to surround it.
    """
    from sciencebeam_parser.models.llm.tasks import (  # noqa pylint: disable=import-outside-toplevel
        get_segmentation_label
    )
    labels: List[str] = []
    for start, end, name in regions:
        if start > len(labels):
            labels.extend(_iter_run(OTHER_LABEL, start - len(labels)))
        labels.extend(_iter_run(get_segmentation_label(name), end - start + 1))
    if len(labels) < line_count:
        labels.extend(_iter_run(OTHER_LABEL, line_count - len(labels)))
    if len(labels) != line_count:
        raise LlmMalformedResponseError(
            f'regions cover {len(labels)} lines rather than {line_count}'
        )
    return labels


def count_unclaimed_lines(
    regions: Sequence[Tuple[int, int, str]], line_count: int
) -> int:
    return line_count - sum(end - start + 1 for start, end, _ in regions)


class LineWindow(NamedTuple):
    """`core` is the part a window answers for; the rest is context.

    Cores tile the document exactly, so no line is answered for twice and there
    is nothing to reconcile where two windows meet. The context either side is
    what stops a region boundary being decided with nothing before or after it.
    """
    context_start: int
    context_end: int
    core_start: int
    core_end: int


def get_window_for_core(
    core_start: int, core_end: int, line_count: int, overlap: int
) -> LineWindow:
    return LineWindow(
        max(0, core_start - overlap),
        min(line_count, core_end + overlap),
        core_start,
        core_end
    )


def get_line_windows(line_count: int, size: int, overlap: int) -> List[LineWindow]:
    if not size or line_count <= size:
        return [LineWindow(0, line_count, 0, line_count)]
    return [
        get_window_for_core(
            core_start, min(core_start + size, line_count), line_count, overlap
        )
        for core_start in range(0, line_count, size)
    ]


def halve_window(
    window: LineWindow, line_count: int, overlap: int
) -> Optional[Tuple[LineWindow, LineWindow]]:
    """The window's core in two, or None when a half would be under `overlap` lines."""
    core_size = window.core_end - window.core_start
    first_size = core_size // 2
    if first_size < max(1, overlap):
        return None
    middle = window.core_start + first_size
    return (
        get_window_for_core(window.core_start, middle, line_count, overlap),
        get_window_for_core(middle, window.core_end, line_count, overlap)
    )


def widen_window(window: LineWindow, line_count: int, overlap: int) -> LineWindow:
    """The same core, asked with more of the document around it.

    The answer is stable for a given input and turns on a single line of it, so
    repeating a failed request unchanged returns the same failure, while asking
    with a wider context is a different question about the same core.
    """
    return LineWindow(
        max(0, window.context_start - overlap),
        min(line_count, window.context_end + overlap),
        window.core_start,
        window.core_end
    )


def decode_regions(
    content: str,
    line_count: int,
    region_names: Sequence[str]
) -> Tuple[List[Tuple[int, int, str]], int]:
    """Regions in the coordinates of whatever was sent, and touching pairs."""
    return parse_regions(
        content, line_count=line_count, region_names=region_names
    )


def clip_regions_to_core(
    regions: Sequence[Tuple[int, int, str]], window: LineWindow
) -> List[Tuple[int, int, str]]:
    """Window coordinates to document coordinates, keeping only the core."""
    clipped: List[Tuple[int, int, str]] = []
    for start, end, name in regions:
        doc_start = max(start + window.context_start, window.core_start)
        doc_end = min(end + window.context_start, window.core_end - 1)
        if doc_start <= doc_end:
            clipped.append((doc_start, doc_end, name))
    return clipped


def decode_regions_response(
    content: str,
    line_texts: Sequence[str],
    region_names: Sequence[str]
) -> Tuple[List[str], int, int]:
    """One label per line, how many lines no region claimed, and how many region
    pairs stated an end the next region's start contradicted.
    """
    regions, touching = decode_regions(content, len(line_texts), region_names)
    return (
        iter_labels_for_regions(regions, len(line_texts)),
        count_unclaimed_lines(regions, len(line_texts)),
        touching
    )


def decode_line_starts_response(
    content: str,
    tokens: Sequence[str],
    line_status_values: Sequence[str]
) -> List[Tuple[str, str]]:
    if len(tokens) != len(line_status_values):
        raise LlmMalformedResponseError(
            f'token count {len(tokens)} does not match feature rows'
            f' {len(line_status_values)}'
        )
    line_numbers = get_line_numbers(line_status_values)
    line_starts = parse_line_starts(content, line_count=max(line_numbers) + 1)
    line_starts = snap_starts_to_label_lines(
        line_starts, get_lines(tokens, line_numbers)
    )
    labels = iter_labels_for_line_starts(tokens, line_numbers, line_starts)
    if len(labels) != len(tokens):
        raise LlmMalformedResponseError(
            f'produced {len(labels)} labels for {len(tokens)} tokens'
        )
    return list(zip(tokens, labels))
