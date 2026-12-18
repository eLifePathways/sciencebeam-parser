# pylint: disable=too-many-lines
import logging
import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from itertools import accumulate
from typing import (
    AbstractSet,
    Callable,
    FrozenSet,
    Generic,
    Iterable,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Sequence,
    TypeVar
)

from lxml import etree

from sciencebeam_parser.lookup import TextLookUp
from sciencebeam_parser.lookup.phrase_match import SequencePhraseMatch
from sciencebeam_parser.document.layout_document import (
    LayoutDocument,
    LayoutLine,
    LayoutLineMeta,
    LayoutToken
)
from sciencebeam_parser.external.pdfalto.parser import parse_alto_root


LOGGER = logging.getLogger(__name__)


YEAR_PATTERN = re.compile(r'[12]\d{3}')

# Mirrors GROBID's TextUtilities.emailPattern
_EMAIL_PATTERN = re.compile(
    r'\w+([.\-_,]\w+)?\s?([.\-_,]\w+)?\s?@\s?\w+(\s?[.\-]\s?\w+)+'
)

# Mirrors GROBID's TextUtilities.urlPattern1; header and citation parsers use span-based detection.
_HTTP_URL_PATTERN = re.compile(
    r'(?i)(https?|ftp)\s{0,2}:\s{0,2}//\s{0,2}[-A-Z0-9+&@#/%?=~_()|!:.;]*[-A-Z0-9+&@#/%=~_()]'
    r'|www\s{0,2}\.\s{0,2}[-A-Z0-9+&@#/%?=~_()|!:.;]*[-A-Z0-9+&@#/%=~_()]'
)
_DOI_PATTERN = re.compile(r'10\.\d{4,5}/\S+')


def _get_pattern_token_indices(
    tokens: List[LayoutToken], pattern: re.Pattern, required_substring: str = ''
) -> FrozenSet[int]:
    text_parts: List[str] = []
    char_start_by_token: List[int] = []
    pos = 0
    last = len(tokens) - 1
    for i, t in enumerate(tokens):
        char_start_by_token.append(pos)
        text_parts.append(t.text)
        pos += len(t.text)
        if i < last:
            text_parts.append(t.whitespace)
            pos += len(t.whitespace)
    full_text = ''.join(text_parts)
    if required_substring and required_substring not in full_text:
        return frozenset()
    matched: set = set()
    for m in pattern.finditer(full_text):
        for i, t in enumerate(tokens):
            t_start = char_start_by_token[i]
            if t_start < m.end() and t_start + len(t.text) > m.start():
                matched.add(i)
    return frozenset(matched)


def _get_email_token_indices(tokens: List[LayoutToken]) -> FrozenSet[int]:
    return _get_pattern_token_indices(tokens, _EMAIL_PATTERN, required_substring='@')


def _get_http_token_indices(tokens: List[LayoutToken]) -> FrozenSet[int]:
    return _get_pattern_token_indices(tokens, _HTTP_URL_PATTERN)


def _get_identifier_token_indices(tokens: List[LayoutToken]) -> FrozenSet[int]:
    return _get_pattern_token_indices(tokens, _DOI_PATTERN, required_substring='10.')


def _get_sentence_token_span(token: LayoutToken) -> int:
    """Positions the token takes: itself and its whitespace."""
    return 1 + (1 if token.whitespace else 0)


def _get_grobid_line_break_count(line_meta: LayoutLineMeta, next_line_meta: LayoutLineMeta) -> int:
    """GROBID's line breaks after a line: one, one more ending a block and one more a page.

    Only where the next line follows it in the document: GROBID joins the pieces of a
    section labelled apart with nothing of the text between them.
    """
    if (
        line_meta.document_line_index >= 0
        and next_line_meta.document_line_index != line_meta.document_line_index + 1
    ):
        return 1
    is_new_page = line_meta.page_meta.page_number != next_line_meta.page_meta.page_number
    is_new_block = is_new_page or line_meta.block_id != next_line_meta.block_id
    return 1 + (1 if is_new_block else 0) + (1 if is_new_page else 0)


def _get_grobid_token_span(token: LayoutToken) -> int:
    """Positions the token takes: itself and a space, unless it ends in "-"."""
    return 1 + (1 if token.whitespace and not token.text.endswith('-') else 0)


def _get_grobid_line_token_spans(
    line: LayoutLine,
    next_line: Optional[LayoutLine]
) -> List[int]:
    """Positions each token of the line takes, with the line breaks after its last."""
    token_spans = [_get_grobid_token_span(token) for token in line.tokens]
    if not token_spans or next_line is None or not next_line.tokens:
        return token_spans
    line_break_count = _get_grobid_line_break_count(
        line.tokens[-1].line_meta, next_line.tokens[0].line_meta
    )
    return [*token_spans[:-1], token_spans[-1] + line_break_count]


def get_grobid_citation_token_spans(lines: Sequence[LayoutLine]) -> List[int]:
    """Positions each token takes in GROBID's citation input, as its PDF reader writes it."""
    next_lines: List[Optional[LayoutLine]] = [*lines[1:], None]
    return [
        span
        for line, next_line in zip(lines, next_lines)
        for span in _get_grobid_line_token_spans(line, next_line)
    ]


def _get_phrase_match_token_indices(
    phrase_match: Optional[SequencePhraseMatch],
    token_texts: List[str]
) -> AbstractSet[int]:
    if phrase_match is None:
        return frozenset()
    return phrase_match.match_token_indices(token_texts)


def _get_citation_phrase_match_token_indices(
    phrase_match: Optional[SequencePhraseMatch],
    token_texts: List[str]
) -> AbstractSet[int]:
    if phrase_match is None:
        return frozenset()
    return phrase_match.match_token_indices_as_grobid_citation_features(token_texts)


MONTH_NAMES = frozenset({
    'january', 'february', 'march', 'april', 'may', 'june',
    'july', 'august', 'september', 'october', 'november', 'december',
    'jan', 'feb', 'mar', 'apr', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'})


class AppFeaturesContext(NamedTuple):
    country_lookup: Optional[TextLookUp] = None
    first_name_lookup: Optional[TextLookUp] = None
    last_name_lookup: Optional[TextLookUp] = None
    common_name_lookup: Optional[TextLookUp] = None
    location_name_phrase_match: Optional[SequencePhraseMatch] = None
    journal_name_phrase_match: Optional[SequencePhraseMatch] = None
    conference_name_phrase_match: Optional[SequencePhraseMatch] = None
    publisher_name_phrase_match: Optional[SequencePhraseMatch] = None
    collaboration_name_phrase_match: Optional[SequencePhraseMatch] = None


DEFAULT_APP_FEATURES_CONTEXT = AppFeaturesContext()


class CalloutTypes:
    UNKNOWN = 'UNKNOWN'
    NUMBER = 'NUMBER'
    AUTHOR = 'AUTHOR'


class ReferenceCallouts(NamedTuple):
    """What a document's references say its callouts look like."""
    known_texts: FrozenSet[str] = frozenset()
    callout_type: str = CalloutTypes.UNKNOWN


NO_REFERENCE_CALLOUTS = ReferenceCallouts()


class DocumentFeaturesContext(NamedTuple):
    app_features_context: AppFeaturesContext = DEFAULT_APP_FEATURES_CONTEXT
    reference_callouts: ReferenceCallouts = NO_REFERENCE_CALLOUTS


DEFAULT_DOCUMENT_FEATURES_CONTEXT = DocumentFeaturesContext()


class NewDocumentMarker:
    pass


NEW_DOCUMENT_MARKER = NewDocumentMarker()


T_ModelFeatures = TypeVar('T_ModelFeatures')


@dataclass
class FeatureDef(Generic[T_ModelFeatures]):
    name: str
    extract: Callable[[T_ModelFeatures], str]


class LabeledLayoutToken(NamedTuple):
    label: str
    layout_token: LayoutToken


@dataclass
class LayoutModelData:
    data_line: str
    layout_line: Optional[LayoutLine] = field(repr=False, default=None)
    layout_token: Optional[LayoutToken] = field(repr=False, default=None)

    @property
    def label_token_text(self):
        return self.data_line.split(' ', maxsplit=1)[0]


@dataclass
class LabeledLayoutModelData(LayoutModelData):
    label: Optional[str] = None

    @staticmethod
    def from_model_data(
        model_data: LayoutModelData,
        label: Optional[str] = None
    ) -> 'LabeledLayoutModelData':
        return LabeledLayoutModelData(
            data_line=model_data.data_line,
            layout_line=model_data.layout_line,
            layout_token=model_data.layout_token,
            label=label
        )


class ModelDataGenerator(ABC):
    @property
    def feature_names(self) -> List[str]:
        return []

    def iter_data_lines_for_xml_root(
        self,
        root: etree.ElementBase
    ) -> Iterable[str]:
        return self.iter_data_lines_for_layout_document(
            parse_alto_root(root)
        )

    @abstractmethod
    def iter_model_data_for_layout_document(
        self,
        layout_document: LayoutDocument
    ) -> Iterator[LayoutModelData]:
        pass

    def iter_data_lines_for_layout_document(  # pylint: disable=too-many-locals
        self,
        layout_document: LayoutDocument
    ) -> Iterable[str]:
        return (
            model_data.data_line
            for model_data in self.iter_model_data_for_layout_document(
                layout_document
            )
        )

    def iter_data_lines_for_layout_documents(  # pylint: disable=too-many-locals
        self,
        layout_documents: Iterable[LayoutDocument]
    ) -> Iterable[str]:
        for index, layout_document in enumerate(layout_documents):
            LOGGER.debug('generating data lines for document: index=%d', index)
            if index > 0:
                LOGGER.debug('adding document separator')
                yield from ['\n']
            yield from (
                model_data.data_line
                for model_data in self.iter_model_data_for_layout_document(
                    layout_document
                )
            )


def feature_linear_scaling_int(pos: float, total: float, bin_count: int) -> int:
    """
    Given an numeric value between 0 and total, discretized into nbBins following a linear scale
    Adapted from:
    grobid-core/src/main/java/org/grobid/core/features/FeatureFactory.java
    """
    if pos >= total:
        return bin_count
    if pos <= 0:
        return 0
    return math.floor((pos / total) * bin_count)


def get_token_font_status(previous_token: Optional[LayoutToken], current_token: LayoutToken):
    if not previous_token:
        return 'NEWFONT'
    return (
        'SAMEFONT' if current_token.font.font_family == previous_token.font.font_family
        else 'NEWFONT'
    )


def get_token_font_size_feature(
    previous_token: Optional[LayoutToken],
    current_token: LayoutToken
):
    if not previous_token:
        return 'HIGHERFONT'
    previous_font_size = previous_token.font.font_size
    current_font_size = current_token.font.font_size
    if not previous_font_size or not current_font_size:
        return 'HIGHERFONT'
    # GROBID truncates font sizes to int before comparison ((int) token.getFontSize()),
    # absorbing sub-point float noise from pdfalto.
    prev_int = int(previous_font_size)
    curr_int = int(current_font_size)
    if prev_int < curr_int:
        return 'HIGHERFONT'
    if prev_int > curr_int:
        return 'LOWERFONT'
    return 'SAMEFONTSIZE'


def get_digit_feature(text: str) -> str:
    if text.isdigit():
        return 'ALLDIGIT'
    for c in text:
        if c.isdigit():
            return 'CONTAINSDIGITS'
    return 'NODIGIT'


def get_capitalisation_feature(text: str) -> str:
    if text and all(not c.islower() for c in text):
        return 'ALLCAP'
    if text and text[0].isupper():
        return 'INITCAP'
    return 'NOCAPS'


class PunctuationProfileValues:
    OPENBRACKET = 'OPENBRACKET'
    ENDBRACKET = 'ENDBRACKET'
    DOT = 'DOT'
    COMMA = 'COMMA'
    HYPHEN = 'HYPHEN'
    QUOTE = 'QUOTE'
    PUNCT = 'PUNCT'
    NOPUNCT = 'NOPUNCT'


PUNCTUATION_PROFILE_MAP = {
    '(': PunctuationProfileValues.OPENBRACKET,
    '[': PunctuationProfileValues.OPENBRACKET,
    ')': PunctuationProfileValues.ENDBRACKET,
    ']': PunctuationProfileValues.ENDBRACKET,
    '.': PunctuationProfileValues.DOT,
    ',': PunctuationProfileValues.COMMA,
    '-': PunctuationProfileValues.HYPHEN,
    '–': PunctuationProfileValues.HYPHEN,
    '"': PunctuationProfileValues.QUOTE,
    '\'': PunctuationProfileValues.QUOTE,
    '`': PunctuationProfileValues.QUOTE,
    '’': PunctuationProfileValues.QUOTE
}


IS_PUNCT_PATTERN = r"^[\,\:;\?\.]+$"


PUNCTUATION_PROFILE_CHARACTERS = (
    "(（[ •*,:;?.!/)）-−–‐«»„\"“”‘’'`$#@]*\u2666\u2665\u2663\u2660\u00A0"
)


def get_line_status_with_lineend_for_single_token(token_index: int, token_count: int) -> str:
    return (
        'LINEEND' if token_index == token_count - 1
        else (
            'LINESTART' if token_index == 0
            else 'LINEIN'
        )
    )


def get_line_status_with_linestart_for_single_token(
    token_index: int, token_count: int
) -> str:
    return (
        'LINESTART' if token_index == 0
        else (
            'LINEEND' if token_index == token_count - 1
            else 'LINEIN'
        )
    )


def get_block_status_with_blockend_for_single_token(
    line_index: int,
    line_count: int,
    line_status: str
) -> str:
    return (
        'BLOCKEND'
        if line_index == line_count - 1 and line_status == 'LINEEND'
        else (
            'BLOCKSTART'
            if line_index == 0 and line_status == 'LINESTART'
            else 'BLOCKIN'
        )
    )


def get_block_status_with_blockstart_for_single_token(
    line_index: int,
    line_count: int,
    line_status: str
) -> str:
    return (
        'BLOCKSTART'
        if line_index == 0 and line_status == 'LINESTART'
        else (
            'BLOCKEND'
            if line_index == line_count - 1 and line_status == 'LINEEND'
            else 'BLOCKIN'
        )
    )


def get_grobid_reference_segmenter_block_status(
    line_index: int,
    line_count: int,
    token_index: int,
    token_count: int
) -> str:
    """As GROBID's ReferenceSegmenterParser: a block's last token ends it, alone on its line too."""
    if line_index == 0 and token_index == 0:
        return 'BLOCKSTART'
    if line_index == line_count - 1 and token_index == token_count - 1:
        return 'BLOCKEND'
    return 'BLOCKIN'


# Which conventions a model's features were trained with: sciencebeam's own, or
# those of GROBID's Java feature code, for a model GROBID trained.
FEATURE_FLAVOUR_SCIENCEBEAM = 'sciencebeam'
FEATURE_FLAVOUR_GROBID = 'grobid'
FEATURE_FLAVOURS = (FEATURE_FLAVOUR_SCIENCEBEAM, FEATURE_FLAVOUR_GROBID)
DEFAULT_FEATURE_FLAVOUR = FEATURE_FLAVOUR_GROBID


def validate_feature_flavour(feature_flavour: str) -> str:
    if feature_flavour not in FEATURE_FLAVOURS:
        raise ValueError(
            f'unknown feature_flavour: {feature_flavour!r}, expected one of {FEATURE_FLAVOURS}'
        )
    return feature_flavour


def _is_grobid_header_block_start(line_index: int, token_index: int) -> bool:
    return line_index == 0 and token_index == 0


def _is_grobid_header_block_end(
    line_index: int, line_count: int, token_index: int, token_count: int
) -> bool:
    return line_index == line_count - 1 and token_index == token_count - 1


def get_grobid_header_line_status(
    line_index: int, line_count: int, token_index: int, token_count: int
) -> str:
    # GROBID HeaderParser: a block's last token takes LINEEND, even when it is also
    # its first; any other line of a single token keeps LINESTART.
    if _is_grobid_header_block_end(line_index, line_count, token_index, token_count):
        return 'LINEEND'
    if _is_grobid_header_block_start(line_index, token_index):
        return 'LINESTART'
    if token_index == 0:
        return 'LINESTART'
    if token_index == token_count - 1:
        return 'LINEEND'
    return 'LINEIN'


def get_grobid_header_block_status(
    line_index: int, line_count: int, token_index: int, token_count: int
) -> str:
    if _is_grobid_header_block_end(line_index, line_count, token_index, token_count):
        return 'BLOCKEND'
    if _is_grobid_header_block_start(line_index, token_index):
        return 'BLOCKSTART'
    return 'BLOCKIN'


class RelativeFontSizeFeature:
    def __init__(self, layout_tokens: Iterable[LayoutToken]):
        font_sizes = [
            layout_token.font.font_size
            for layout_token in layout_tokens
            if layout_token.font.font_size
        ]
        LOGGER.debug('font_sizes (%d): %r', len(font_sizes), font_sizes)
        self.largest_font_size = max(font_sizes) if font_sizes else 0.0
        self.smallest_font_size = min(font_sizes) if font_sizes else 0.0
        self.mean_font_size = sum(font_sizes) / len(font_sizes) if font_sizes else 0.0
        LOGGER.debug('relative font size: %r', self)

    def __repr__(self) -> str:
        return (
            '%s(largest_font_size=%f, smallest_font_size=%f, mean_font_size=%f)'
        ) % (
            type(self).__name__,
            self.largest_font_size,
            self.smallest_font_size,
            self.mean_font_size
        )

    def is_largest_font_size(self, layout_token: LayoutToken):
        return layout_token.font.font_size == self.largest_font_size

    def is_smallest_font_size(self, layout_token: LayoutToken):
        return layout_token.font.font_size == self.smallest_font_size

    def is_larger_than_average_font_size(self, layout_token: LayoutToken):
        if not layout_token.font.font_size:
            return False
        return layout_token.font.font_size > self.mean_font_size


class LineIndentationStatusFeature:
    def __init__(
        self,
        persist_across_blocks: bool = False,
        compare_across_blocks: bool = False
    ):
        self._persist_across_blocks = persist_across_blocks
        self._compare_across_blocks = compare_across_blocks
        self._line_start_x: Optional[float] = None
        self._is_new_line = True
        self._is_indented = False
        self._skip_next_line_start_update = True
        # For compare_across_blocks: skip the very first LINESTART update so that
        # token 2 compares against token 2's predecessor (token 2), not token 1.
        # This matches GROBID's previousFeatures=null double-skip behaviour.
        self._first_linestart_skipped = False

    def on_new_block(self):
        if self._compare_across_blocks:
            # GROBID ReferenceSegmenterParser behaviour: no block-level reset; every new line
            # (including the first line of a new block) compares against the previous line.
            pass
        elif self._persist_across_blocks:
            # GROBID HeaderParser behaviour: lineStartX persists across blocks.
            # previousFeatures=null at the block boundary suppresses the update for the
            # first line of the new block, so line 2 compares against the previous block's
            # last lineStartX rather than against line 1 of the new block.
            self._skip_next_line_start_update = True
        else:
            self._line_start_x = None

    def on_new_line(self):
        self._is_new_line = True

    def get_is_indented_and_update(self, layout_token: LayoutToken):
        if self._is_new_line and layout_token.coordinates and layout_token.text:
            if self._compare_across_blocks and not self._first_linestart_skipped:
                # Match GROBID: the first-ever LINESTART token does not set lineStartX
                # (previousFeatures=null), so token 2 also skips comparison (NaN check).
                # Only from token 3 onward does comparison happen normally.
                self._first_linestart_skipped = True
            elif self._persist_across_blocks and self._skip_next_line_start_update:
                self._skip_next_line_start_update = False
            else:
                previous_line_start_x = self._line_start_x
                self._line_start_x = layout_token.coordinates.x
                character_width = layout_token.coordinates.width / len(layout_token.text)
                if previous_line_start_x is not None:
                    if self._line_start_x - previous_line_start_x > character_width:
                        self._is_indented = True
                    if previous_line_start_x - self._line_start_x > character_width:
                        self._is_indented = False
        self._is_new_line = False
        return self._is_indented


def get_punctuation_type_feature(text: str) -> str:
    result = PUNCTUATION_PROFILE_MAP.get(text)
    if not result and re.match(IS_PUNCT_PATTERN, text):
        return PunctuationProfileValues.PUNCT
    if not result:
        return PunctuationProfileValues.NOPUNCT
    return result


def get_raw_punctuation_profile_feature(text: str) -> str:
    if not text:
        return ''
    return ''.join((
        c
        for c in text
        if not c.isspace() and c in PUNCTUATION_PROFILE_CHARACTERS
    ))


def get_punctuation_profile_feature_for_raw_punctuation_profile_feature(
    raw_punctuation_profile: str
) -> str:
    if not raw_punctuation_profile:
        return 'no'
    return raw_punctuation_profile


def get_punctuation_profile_length_for_raw_punctuation_profile_feature(
    raw_punctuation_profile: str,
    max_length: Optional[int] = None
) -> str:
    if max_length:
        return str(min(10, len(raw_punctuation_profile)))
    return str(len(raw_punctuation_profile))


def get_char_shape_feature(ch: str) -> str:
    if ch.isdigit():
        return 'd'
    if ch.isalpha():
        if ch.isupper():
            return 'X'
        return 'x'
    return ch


def get_word_shape_feature(text: str) -> str:
    shape = [
        get_char_shape_feature(ch)
        for ch in text
    ]
    prefix = shape[:1]
    middle = shape[1:-2]
    suffix = shape[1:][-2:]
    middle_without_consequitive_duplicates = middle[:1].copy()
    for ch in middle[1:]:
        if ch != middle_without_consequitive_duplicates[-1]:
            middle_without_consequitive_duplicates.append(ch)
    return ''.join(prefix + middle_without_consequitive_duplicates + suffix)


def get_str_bool_feature_value(value: Optional[bool]) -> str:
    return '1' if value else '0'


class CommonLayoutTokenFeatures(ABC):  # pylint: disable=too-many-public-methods
    def __init__(self, layout_token: LayoutToken) -> None:
        self.layout_token = layout_token
        self.token_text = layout_token.text or ''

    def get_lower_token_text(self) -> str:
        return self.token_text.lower()

    def get_prefix(self, n: int) -> str:
        return self.token_text[:n]

    def get_suffix(self, n: int) -> str:
        return self.token_text[-n:]

    def get_str_is_bold(self) -> str:
        return get_str_bool_feature_value(self.layout_token.font.is_bold)

    def get_str_is_italic(self) -> str:
        return get_str_bool_feature_value(self.layout_token.font.is_italics)

    def get_str_is_superscript(self) -> str:
        return get_str_bool_feature_value(self.layout_token.font.is_superscript)

    def get_str_is_single_char(self) -> str:
        return get_str_bool_feature_value(len(self.token_text) == 1)

    def get_digit_status_using_containsdigits(self) -> str:
        return get_digit_feature(self.token_text)

    def get_digit_status_using_containdigit(self) -> str:
        digit_status = get_digit_feature(self.token_text)
        if digit_status == 'CONTAINSDIGITS':
            digit_status = 'CONTAINDIGIT'
        return digit_status

    def get_capitalisation_status_using_allcap(self) -> str:
        if self.get_digit_status_using_containsdigits() == 'ALLDIGIT':
            return 'NOCAPS'
        return get_capitalisation_feature(self.token_text)

    def get_capitalisation_status_using_allcaps(self) -> str:
        capitalisation_status = self.get_capitalisation_status_using_allcap()
        if capitalisation_status == 'ALLCAP':
            return 'ALLCAPS'
        return capitalisation_status

    def get_punctuation_type_feature(self) -> str:
        return get_punctuation_type_feature(self.token_text)

    def get_word_shape_feature(self) -> str:
        return get_word_shape_feature(self.token_text)

    def get_dummy_str_is_proper_name(self) -> str:
        return '0'

    def get_dummy_str_is_common_name(self) -> str:
        return '0'

    def get_dummy_str_is_first_name(self) -> str:
        return '0'

    def get_dummy_str_is_last_name(self) -> str:
        return '0'

    def get_dummy_str_is_known_title(self) -> str:
        return '0'

    def get_dummy_str_is_known_suffix(self) -> str:
        return '0'

    def get_dummy_str_is_location_name(self) -> str:
        return '0'

    def get_dummy_str_is_year(self) -> str:
        return '0'

    def get_dummy_str_is_month(self) -> str:
        return '0'

    def get_dummy_label(self) -> str:
        return '0'


_LINESCALE = 10
_NBBINS_POSITION = 12


class ContextAwareLayoutTokenFeatures(  # pylint: disable=too-many-public-methods
    CommonLayoutTokenFeatures
):
    def __init__(  # pylint: disable=too-many-locals
        self,
        layout_token: LayoutToken,
        *,
        layout_line: LayoutLine,
        document_features_context: DocumentFeaturesContext,
        previous_layout_token: Optional[LayoutToken] = None,
        token_index: int = 0,
        token_count: int = 0,
        sentence_token_index: int = 0,
        sentence_token_count: int = 0,
        line_index: int = 0,
        line_count: int = 0,
        concatenated_line_tokens_text: str = '',
        max_concatenated_line_tokens_length: int = 0,
        line_token_position: int = 0,
        relative_font_size_feature: Optional[RelativeFontSizeFeature] = None,
        line_indentation_status_feature: Optional[LineIndentationStatusFeature] = None,
        grobid_nn: int = 0,
        grobid_line_length: int = 0,
        max_grobid_line_length: int = 0,
        is_location_name: bool = False,
        is_journal_name: bool = False,
        is_conference_name: bool = False,
        is_publisher_name: bool = False,
        is_collaboration_name: bool = False,
        is_email: bool = False,
        is_http: bool = False,
        is_identifier: bool = False,
        document_char_index: int = 0,
        document_char_count: int = 0,
        page_token_y: float = 0.0,
        page_height: float = 0.0
    ) -> None:
        super().__init__(layout_token)
        self.layout_line = layout_line
        self.previous_layout_token = previous_layout_token
        self.document_features_context = document_features_context
        self.token_index = token_index
        self.token_count = token_count
        self.sentence_token_index = sentence_token_index
        self.sentence_token_count = sentence_token_count
        self.line_index = line_index
        self.line_count = line_count
        self.concatenated_line_tokens_text = concatenated_line_tokens_text
        self.max_concatenated_line_tokens_length = max_concatenated_line_tokens_length
        self.line_token_position = line_token_position
        self.relative_font_size_feature = relative_font_size_feature
        self.line_indentation_status_feature = line_indentation_status_feature
        self.grobid_nn = grobid_nn
        self.grobid_line_length = grobid_line_length
        self.max_grobid_line_length = max_grobid_line_length
        self.is_location_name = is_location_name
        self.is_journal_name = is_journal_name
        self.is_conference_name = is_conference_name
        self.is_publisher_name = is_publisher_name
        self.is_collaboration_name = is_collaboration_name
        self.is_email = is_email
        self.is_http = is_http
        self.is_identifier = is_identifier
        self.document_char_index = document_char_index
        self.document_char_count = document_char_count
        self.page_token_y = page_token_y
        self.page_height = page_height

    def get_layout_model_data(self, features: List[str]) -> LayoutModelData:
        return LayoutModelData(
            layout_line=self.layout_line,
            layout_token=self.layout_token,
            data_line=' '.join(features)
        )

    def get_line_status_with_lineend_for_single_token(self) -> str:
        return get_line_status_with_lineend_for_single_token(
            token_index=self.token_index, token_count=self.token_count
        )

    def get_line_status_with_linestart_for_single_token(self) -> str:
        return get_line_status_with_linestart_for_single_token(
            token_index=self.token_index, token_count=self.token_count
        )

    def get_block_status_with_blockend_for_single_token(self) -> str:
        return get_block_status_with_blockend_for_single_token(
            line_index=self.line_index,
            line_count=self.line_count,
            line_status=self.get_line_status_with_lineend_for_single_token()
        )

    def get_block_status_with_blockstart_for_single_token(self) -> str:
        return get_block_status_with_blockstart_for_single_token(
            line_index=self.line_index,
            line_count=self.line_count,
            line_status=self.get_line_status_with_linestart_for_single_token()
        )

    def get_grobid_reference_segmenter_block_status(self) -> str:
        return get_grobid_reference_segmenter_block_status(
            line_index=self.line_index,
            line_count=self.line_count,
            token_index=self.token_index,
            token_count=self.token_count
        )

    def get_grobid_header_line_status(self) -> str:
        return get_grobid_header_line_status(
            line_index=self.line_index,
            line_count=self.line_count,
            token_index=self.token_index,
            token_count=self.token_count
        )

    def get_grobid_header_block_status(self) -> str:
        return get_grobid_header_block_status(
            line_index=self.line_index,
            line_count=self.line_count,
            token_index=self.token_index,
            token_count=self.token_count
        )

    def get_dummy_page_status(self) -> str:
        return 'PAGEIN'

    def get_str_is_location_name(self) -> str:
        return '1' if self.is_location_name else '0'

    def get_str_is_known_journal_title(self) -> str:
        return '1' if self.is_journal_name else '0'

    def get_str_is_known_conference_title(self) -> str:
        return '1' if self.is_conference_name else '0'

    def get_str_is_known_publisher(self) -> str:
        return '1' if self.is_publisher_name else '0'

    def get_str_is_known_collaboration(self) -> str:
        return '1' if self.is_collaboration_name else '0'

    def get_str_is_email(self) -> str:
        return '1' if self.is_email else '0'

    def get_is_indented_and_update(self) -> bool:
        assert self.line_indentation_status_feature
        return self.line_indentation_status_feature.get_is_indented_and_update(
            self.layout_token
        )

    def get_alignment_status(self) -> str:
        indented = self.get_is_indented_and_update()
        return 'LINEINDENT' if indented else 'ALIGNEDLEFT'

    def get_token_font_status(self) -> str:
        return get_token_font_status(self.previous_layout_token, self.layout_token)

    def get_token_font_size_feature(self) -> str:
        return get_token_font_size_feature(self.previous_layout_token, self.layout_token)

    def get_str_is_largest_font_size(self) -> str:
        assert self.relative_font_size_feature
        return get_str_bool_feature_value(
            self.relative_font_size_feature.is_largest_font_size(
                self.layout_token
            )
        )

    def get_dummy_str_is_smallest_font_size(self) -> str:
        return '0'

    def get_str_is_smallest_font_size(self) -> str:
        assert self.relative_font_size_feature
        return get_str_bool_feature_value(
            self.relative_font_size_feature.is_smallest_font_size(
                self.layout_token
            )
        )

    def get_dummy_str_is_larger_than_average_font_size(self, value: str = '0') -> str:
        return value

    def get_str_is_larger_than_average_font_size(self) -> str:
        assert self.relative_font_size_feature
        return get_str_bool_feature_value(
            self.relative_font_size_feature.is_larger_than_average_font_size(
                self.layout_token
            )
        )

    def get_raw_line_punctuation_profile(self) -> str:
        return get_raw_punctuation_profile_feature(self.concatenated_line_tokens_text)

    def get_line_punctuation_profile(self) -> str:
        return get_punctuation_profile_feature_for_raw_punctuation_profile_feature(
            self.get_raw_line_punctuation_profile()
        )

    def get_line_punctuation_profile_length_feature(self) -> str:
        return get_punctuation_profile_length_for_raw_punctuation_profile_feature(
            self.get_raw_line_punctuation_profile()
        )

    def get_truncated_line_punctuation_profile_length_feature(self) -> str:
        raw = self.get_raw_line_punctuation_profile()
        if not raw:
            return 'no'
        return str(min(10, len(raw)))

    def get_str_line_token_relative_position(self) -> str:
        return str(feature_linear_scaling_int(
            self.line_token_position,
            len(self.concatenated_line_tokens_text),
            _LINESCALE
        ))

    def get_str_line_relative_length(self) -> str:
        return str(feature_linear_scaling_int(
            len(self.concatenated_line_tokens_text),
            self.max_concatenated_line_tokens_length,
            _LINESCALE
        ))

    def get_str_grobid_line_token_relative_position(self) -> str:
        # Matches GROBID's nn / currentLineLength formula:
        # nn = cumulative length including current token, spaces double-counted;
        # currentLineLength = full line length including whitespace and newline.
        return str(feature_linear_scaling_int(
            self.grobid_nn,
            self.grobid_line_length,
            _LINESCALE
        ))

    def get_str_grobid_line_relative_length(self) -> str:
        return str(feature_linear_scaling_int(
            self.grobid_line_length,
            self.max_grobid_line_length,
            _LINESCALE
        ))

    def get_sentence_line_status(self) -> str:
        """LINESTART and LINEEND for the first and last token of the whole sequence."""
        if self.sentence_token_index == 0:
            return 'LINESTART'
        if self.sentence_token_index == self.sentence_token_count - 1:
            return 'LINEEND'
        return 'LINEIN'

    def get_str_sentence_token_relative_position(self) -> str:
        return str(feature_linear_scaling_int(
            self.sentence_token_index,
            self.sentence_token_count,
            12
        ))

    def _get_str_lookup(self, lookup: Optional[TextLookUp]) -> str:
        if not lookup:
            return get_str_bool_feature_value(False)
        return get_str_bool_feature_value(
            lookup.contains(self.token_text)
        )

    def get_str_is_country(self) -> str:
        return self._get_str_lookup(
            self.document_features_context.app_features_context.country_lookup
        )

    def get_str_is_first_name(self) -> str:
        return self._get_str_lookup(
            self.document_features_context.app_features_context.first_name_lookup
        )

    def get_str_is_last_name(self) -> str:
        return self._get_str_lookup(
            self.document_features_context.app_features_context.last_name_lookup
        )

    def get_str_is_proper_name(self) -> str:
        ctx = self.document_features_context.app_features_context
        if ctx.first_name_lookup and ctx.first_name_lookup.contains(self.token_text):
            return '1'
        return self._get_str_lookup(ctx.last_name_lookup)

    def get_str_is_common_name(self) -> str:
        lookup = self.document_features_context.app_features_context.common_name_lookup
        if not lookup:
            return get_str_bool_feature_value(False)
        return get_str_bool_feature_value(
            lookup.contains(self.token_text.rstrip('.,;:'))
        )

    def get_str_is_year(self) -> str:
        return get_str_bool_feature_value(bool(YEAR_PATTERN.search(self.token_text)))

    def get_str_is_month(self) -> str:
        return get_str_bool_feature_value(self.token_text.lower() in MONTH_NAMES)

    def get_str_is_first_name_for_uppercase_lookup(self) -> str:
        # GROBID's first-name list is all-uppercase; exact (case-sensitive) matching means
        # only tokens that are themselves all-uppercase will hit an entry.
        if not self.token_text.isupper():
            return '0'
        return self._get_str_lookup(
            self.document_features_context.app_features_context.first_name_lookup
        )

    def get_str_is_http(self) -> str:
        return '1' if self.is_http else '0'

    def get_str_is_known_identifier(self) -> str:
        return '1' if self.is_identifier else '0'

    def get_str_contains_http(self) -> str:
        """Whether the token contains "http", as GROBID's FeatureFactory.http pattern finds it."""
        return get_str_bool_feature_value('http' in self.token_text)

    def get_str_is_http_token_based(self) -> str:
        return get_str_bool_feature_value(
            self.token_text.lower().startswith('http')
        )

    def get_str_relative_document_position(self) -> str:
        return str(feature_linear_scaling_int(
            self.document_char_index,
            self.document_char_count,
            _NBBINS_POSITION
        ))

    def get_str_relative_page_position(self) -> str:
        # Matches GROBID's relativePagePosition: linearScaling(token.getY(), page.getHeight(), 12)
        if self.page_height <= 0:
            return '0'
        return str(min(_NBBINS_POSITION, feature_linear_scaling_int(
            self.page_token_y,
            self.page_height,
            _NBBINS_POSITION
        )))

    def get_dummy_str_is_bitmap_around(self) -> str:
        return '0'

    def get_dummy_str_is_vector_around(self) -> str:
        return '0'

    def get_callout_type(self) -> str:
        return self.document_features_context.reference_callouts.callout_type

    def get_str_is_callout_known(self) -> str:
        known_texts = self.document_features_context.reference_callouts.known_texts
        return '1' if self.token_text in known_texts else '0'


class ContextAwareLayoutTokenModelDataGenerator(ModelDataGenerator):
    def __init__(
        self,
        document_features_context: DocumentFeaturesContext,
        persist_indentation_reference_across_blocks: bool = False,
        compare_indentation_across_blocks: bool = False,
        grobid_citation_features: bool = False
    ):
        self.document_features_context = document_features_context
        self._grobid_citation_features = grobid_citation_features
        self._persist_indentation_reference_across_blocks = (
            persist_indentation_reference_across_blocks
        )
        self._compare_indentation_across_blocks = compare_indentation_across_blocks
        self._feature_defs: List[FeatureDef[ContextAwareLayoutTokenFeatures]] = []

    @property
    def feature_names(self) -> List[str]:
        return [fd.name for fd in self._feature_defs]

    def iter_model_data_for_context_layout_token_features(
        self,
        token_features: ContextAwareLayoutTokenFeatures
    ) -> Iterable[LayoutModelData]:
        yield token_features.get_layout_model_data(
            [fd.extract(token_features) for fd in self._feature_defs]
        )

    def iter_model_data_for_layout_document(  # pylint: disable=too-many-locals
        self,
        layout_document: LayoutDocument
    ) -> Iterator[LayoutModelData]:
        relative_font_size_feature = RelativeFontSizeFeature(
            layout_document.iter_all_tokens()
        )
        line_indentation_status_feature = LineIndentationStatusFeature(
            persist_across_blocks=self._persist_indentation_reference_across_blocks,
            compare_across_blocks=self._compare_indentation_across_blocks
        )
        previous_layout_token: Optional[LayoutToken] = None
        concatenated_line_tokens_length_by_line_id = {
            id(line): sum((len(token.text) for token in line.tokens))
            for block in layout_document.iter_all_blocks()
            for line in block.lines
        }
        if not concatenated_line_tokens_length_by_line_id:
            LOGGER.debug('empty layout document')
            return
        max_concatenated_line_tokens_length = max(
            concatenated_line_tokens_length_by_line_id.values()
        )
        # GROBID-compatible line lengths: include whitespace and a newline (nn / currentLineLength).
        grobid_line_length_by_line_id = {
            id(line): (
                sum(len(t.text) + (1 if t.whitespace else 0) for t in line.tokens) + 1
            )
            for block in layout_document.iter_all_blocks()
            for line in block.lines
        }
        max_grobid_line_length = max(grobid_line_length_by_line_id.values())
        all_tokens = list(layout_document.iter_all_tokens())
        count_line_breaks = self._grobid_citation_features
        sentence_token_spans = (
            get_grobid_citation_token_spans(list(layout_document.iter_all_lines()))
            if count_line_breaks
            else [
                _get_sentence_token_span(token)
                for line in layout_document.iter_all_lines()
                for token in line.tokens
            ]
        )
        sentence_token_indices = list(accumulate(sentence_token_spans, initial=0))
        sentence_token_count = (
            sum(sentence_token_spans[:-1]) + 1 if count_line_breaks
            else sum(sentence_token_spans)
        )
        app_features_context = self.document_features_context.app_features_context
        all_token_texts = [t.text for t in all_tokens]
        location_name_indices = _get_phrase_match_token_indices(
            app_features_context.location_name_phrase_match, all_token_texts
        )
        citation_phrase_matches = (
            [
                app_features_context.journal_name_phrase_match,
                app_features_context.conference_name_phrase_match,
                app_features_context.publisher_name_phrase_match,
                app_features_context.collaboration_name_phrase_match,
            ]
            if self._grobid_citation_features
            else [None, None, None, None]
        )
        (
            journal_name_indices,
            conference_name_indices,
            publisher_name_indices,
            collaboration_name_indices
        ) = [
            _get_citation_phrase_match_token_indices(phrase_match, all_token_texts)
            for phrase_match in citation_phrase_matches
        ]
        email_token_indices = _get_email_token_indices(all_tokens)
        http_token_indices = _get_http_token_indices(all_tokens)
        identifier_token_indices = _get_identifier_token_indices(all_tokens)
        document_char_count = sum(len(t.text) for t in all_tokens)
        document_char_index = 0
        document_token_index = 0
        for page in layout_document.pages:
            page_height = (
                page.meta.coordinates.height
                if page.meta.coordinates else 0.0
            )
            for block in page.blocks:
                line_indentation_status_feature.on_new_block()
                block_lines = block.lines
                line_count = len(block_lines)
                for line_index, line in enumerate(block_lines):
                    line_indentation_status_feature.on_new_line()
                    line_tokens = line.tokens
                    token_count = len(line_tokens)
                    concatenated_line_tokens_text = ''.join([
                        token.text for token in line_tokens
                    ])
                    line_token_position = 0
                    grobid_nn = 0
                    grobid_line_length = grobid_line_length_by_line_id[id(line)]
                    for token_index, token in enumerate(line_tokens):
                        # GROBID's nn includes current token length before feature is emitted.
                        grobid_nn += len(token.text)
                        page_token_y = (
                            token.coordinates.y
                            if token.coordinates else 0.0
                        )
                        yield from self.iter_model_data_for_context_layout_token_features(
                            ContextAwareLayoutTokenFeatures(
                                token,
                                layout_line=line,
                                previous_layout_token=previous_layout_token,
                                document_features_context=self.document_features_context,
                                token_index=token_index,
                                token_count=token_count,
                                sentence_token_index=(
                                    sentence_token_indices[document_token_index]
                                ),
                                sentence_token_count=sentence_token_count,
                                line_index=line_index,
                                line_count=line_count,
                                concatenated_line_tokens_text=concatenated_line_tokens_text,
                                max_concatenated_line_tokens_length=(
                                    max_concatenated_line_tokens_length
                                ),
                                line_token_position=line_token_position,
                                relative_font_size_feature=relative_font_size_feature,
                                line_indentation_status_feature=line_indentation_status_feature,
                                grobid_nn=grobid_nn,
                                grobid_line_length=grobid_line_length,
                                max_grobid_line_length=max_grobid_line_length,
                                is_location_name=(document_token_index in location_name_indices),
                                is_journal_name=(document_token_index in journal_name_indices),
                                is_conference_name=(
                                    document_token_index in conference_name_indices
                                ),
                                is_publisher_name=(
                                    document_token_index in publisher_name_indices
                                ),
                                is_collaboration_name=(
                                    document_token_index in collaboration_name_indices
                                ),
                                is_email=(document_token_index in email_token_indices),
                                is_http=(document_token_index in http_token_indices),
                                is_identifier=(document_token_index in identifier_token_indices),
                                document_char_index=document_char_index,
                                document_char_count=document_char_count,
                                page_token_y=page_token_y,
                                page_height=page_height
                            )
                        )
                        previous_layout_token = token
                        line_token_position += len(token.text)
                        # GROBID double-counts each space: space token contributes len(' ')+1 = 2.
                        if token.whitespace:
                            grobid_nn += 2 * len(token.whitespace)
                        document_char_index += len(token.text)
                        document_token_index += 1
