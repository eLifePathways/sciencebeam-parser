import re
from dataclasses import dataclass
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple

from sciencebeam_parser.document.layout_document import (
    LayoutBlock,
    LayoutToken,
    join_layout_tokens,
    retokenize_layout_token
)
from sciencebeam_parser.document.semantic_document import (
    SemanticCitation,
    SemanticContentWrapper,
    SemanticMixedContentWrapper,
    SemanticReferenceCitation,
    SemanticTextContentWrapper
)
from sciencebeam_parser.processors.ref_matching import (
    ContentIdMatcher,
    PartialContentIdMatcher,
    SimpleContentIdMatcher,
    YEAR_PATTERN,
    get_capitalised_words,
    get_years
)
from sciencebeam_parser.utils.tokenizer import get_tokenized_tokens


OPENING_BRACKETS = {'(', '['}
CLOSING_BRACKETS = {')', ']'}
TRAILING_PUNCTUATION = {'.', ',', ';', ':'}
DASHES = {'-', '\u2010', '\u2011', '\u2012', '\u2013', '\u2014', '\u2212'}
CONJUNCTIONS = {'and', '&', 'e', 'y', 'et', 'und'}
NUMBER_SEPARATORS = {
    ',', ';', '.', *DASHES, *CONJUNCTIONS, *OPENING_BRACKETS, *CLOSING_BRACKETS
}
NAME_JOINERS = {',', 'et', 'al', *CONJUNCTIONS}
AUTHOR_YEAR_JOINERS = {',', ';', *CONJUNCTIONS}
PAGE_MARKERS = {'p', 'pp', ':'}
DASH_REGEX = re.compile('(' + '|'.join(map(re.escape, sorted(DASHES))) + ')')
NUMBER_REGEX = re.compile(r'\d{1,4}[a-z]?$')
YEAR_REGEX = re.compile(r'(?:1[5-9]\d\d|20\d\d)[a-z]?$')
YEAR_LETTER_REGEX = re.compile(r'[a-z]$')


@dataclass
class CitationContext:
    """The names and year a citation gives to a year or year letter after it."""
    names: List[str]
    year: str = ''


@dataclass
class CitationPart:
    tokens: List[LayoutToken]
    is_citation: bool
    is_number: bool = False

    @property
    def text(self) -> str:
        return join_layout_tokens(self.tokens)


def _is_number(token: LayoutToken) -> bool:
    return bool(NUMBER_REGEX.match(token.text))


def _is_year(token: LayoutToken) -> bool:
    return bool(YEAR_REGEX.match(token.text))


def _is_year_at(tokens: Sequence[LayoutToken], index: int) -> bool:
    """Whether the token is a year, rather than a page in a range or after `p.`."""
    if not _is_year(tokens[index]):
        return False
    neighbours = [*tokens[max(0, index - 1):index], *tokens[index + 1:index + 2]]
    if any(token.text in DASHES for token in neighbours):
        return False
    previous = [token.text for token in tokens[max(0, index - 2):index] if token.text != '.']
    return not previous or previous[-1] not in PAGE_MARKERS


def _is_year_letter_at(tokens: Sequence[LayoutToken], index: int) -> bool:
    """Whether the token is a lone letter standing for a year, as the `b` of `2010a, b`."""
    return (
        index >= 2
        and bool(YEAR_LETTER_REGEX.match(tokens[index].text))
        and (tokens[index - 1].text == ',' or tokens[index - 1].text in CONJUNCTIONS)
        and (_is_year_at(tokens, index - 2) or _is_year_letter_at(tokens, index - 2))
        and (index + 1 == len(tokens) or not tokens[index + 1].text.isalpha())
    )


def _count_years(tokens: Sequence[LayoutToken]) -> int:
    return sum(1 for index in range(len(tokens)) if _is_year_at(tokens, index))


def _count_works(tokens: Sequence[LayoutToken]) -> int:
    return sum(
        1 for index in range(len(tokens))
        if _is_year_at(tokens, index) or _is_year_letter_at(tokens, index)
    )


def _is_numbers_only(tokens: Sequence[LayoutToken]) -> bool:
    return any(_is_number(token) for token in tokens) and all(
        _is_number(token) or token.text in NUMBER_SEPARATORS for token in tokens
    )


def _iter_number_parts(tokens: Sequence[LayoutToken]) -> Iterable[CitationPart]:
    for token in tokens:
        if _is_number(token):
            yield CitationPart([token], is_citation=True, is_number=True)
        else:
            yield CitationPart([token], is_citation=False)


def _is_author_year_separator(tokens: Sequence[LayoutToken], index: int) -> bool:
    text = tokens[index].text
    after_year = index > 0 and (
        _is_year_at(tokens, index - 1) or _is_year_letter_at(tokens, index - 1)
    )
    return text == ';' or (after_year and (text == ',' or text in CONJUNCTIONS))


def _is_locator_of_previous_citation(
    part: CitationPart, previous_parts: Sequence[CitationPart]
) -> bool:
    """Whether the part gives the pages or table of the citation before it."""
    if not part.is_citation or len(previous_parts) < 2 or not previous_parts[-2].is_citation:
        return False
    return not _count_years(part.tokens) and not YEAR_LETTER_REGEX.match(part.text)


def _iter_author_year_parts(tokens: Sequence[LayoutToken]) -> Iterable[CitationPart]:
    """Split at separators, keeping a part without a year, such as the pages in
    `Quill 2011, 12-14` or `Quill 2011, Table 2`, in the citation before it. A `;`
    before the citation's year joins its authors, as in ABNT's `QUILL; ODUYA, 2011`.
    A lone letter, as the `b` of `Quill 2010a, b`, stays a citation."""
    parts: List[CitationPart] = []
    citation_tokens: List[LayoutToken] = []
    citation_has_year = False
    for index, token in enumerate(tokens):
        joins_authors = token.text == ';' and not citation_has_year
        if _is_author_year_separator(tokens, index) and not joins_authors:
            parts.append(CitationPart(citation_tokens, is_citation=True))
            parts.append(CitationPart([token], is_citation=False))
            citation_tokens = []
            citation_has_year = citation_has_year and token.text != ';'
            continue
        citation_tokens.append(token)
        citation_has_year = (
            citation_has_year or _is_year_at(tokens, index) or _is_year_letter_at(tokens, index)
        )
    parts.append(CitationPart(citation_tokens, is_citation=True))
    merged: List[CitationPart] = []
    for part in parts:
        if _is_locator_of_previous_citation(part, merged):
            separator = merged.pop()
            merged[-1] = CitationPart(
                merged[-1].tokens + separator.tokens + part.tokens, is_citation=True
            )
            continue
        merged.append(part)
    return merged


def _merged_text_parts(parts: Iterable[CitationPart]) -> List[CitationPart]:
    merged: List[CitationPart] = []
    for part in parts:
        if not part.tokens:
            continue
        if merged and not part.is_citation and not merged[-1].is_citation:
            merged[-1] = CitationPart(merged[-1].tokens + part.tokens, is_citation=False)
            continue
        merged.append(part)
    return merged


def _get_tokenized_tokens_at_every_dash(text: str) -> List[str]:
    return [
        piece
        for token in get_tokenized_tokens(text, keep_whitespace=True)
        for piece in DASH_REGEX.split(token)
        if piece
    ]


def split_citation_tokens(tokens: Sequence[LayoutToken]) -> List[CitationPart]:
    """The callout's citations, with enclosing brackets and separators as text."""
    tokens = [
        retokenized
        for token in tokens
        for retokenized in retokenize_layout_token(
            token, tokenize_fn=_get_tokenized_tokens_at_every_dash
        )
    ]
    start = 0
    end = len(tokens)
    while start < end and tokens[start].text in OPENING_BRACKETS:
        start += 1
    bracket_end = end
    while bracket_end > start and tokens[bracket_end - 1].text in TRAILING_PUNCTUATION:
        bracket_end -= 1
    if bracket_end > start and tokens[bracket_end - 1].text in CLOSING_BRACKETS:
        end = bracket_end
    while end > start and tokens[end - 1].text in CLOSING_BRACKETS:
        end -= 1
    inner = tokens[start:end]
    if not inner:
        return [CitationPart(list(tokens), is_citation=True)]
    if _count_works(inner) >= 2:
        inner_parts: Iterable[CitationPart] = _iter_author_year_parts(inner)
    elif _is_numbers_only(inner):
        inner_parts = _iter_number_parts(inner)
    else:
        inner_parts = [CitationPart(inner, is_citation=True)]
    return _merged_text_parts([
        CitationPart(tokens[:start], is_citation=False),
        *inner_parts,
        CitationPart(tokens[end:], is_citation=False)
    ])


def _is_name_token(tokens: Sequence[str], index: int) -> bool:
    token = tokens[index]
    if token == '.':
        # The full stop of `et al.` or of an initial, not one ending a sentence.
        return index > 0 and (tokens[index - 1] == 'al' or len(tokens[index - 1]) == 1)
    is_initial = len(token) == 1 and token.isupper()
    return token in NAME_JOINERS or is_initial or bool(get_capitalised_words(token))


def get_names_before(text: str) -> List[str]:
    """The capitalised words of the names set right before a callout, such as `Quill`
    and `Oduya` in `as Quill and Oduya (`, and none where the text before it is no name."""
    tokens = get_tokenized_tokens(re.sub(r"['\u2019]s$", '', text.rstrip(' ([\u00a0')))
    start = len(tokens)
    while start > 0 and _is_name_token(tokens, start - 1):
        start -= 1
    return [token for token in tokens[start:] if get_capitalised_words(token)]


def _get_text_without_pages(tokens: Sequence[LayoutToken]) -> str:
    return join_layout_tokens([
        token
        for index, token in enumerate(tokens)
        if not _is_number(token) or _is_year_at(tokens, index)
    ])


class ReferenceCitationLinker:
    def __init__(
        self,
        label_by_content_id: Mapping[str, str],
        raw_text_by_content_id: Mapping[str, str]
    ):
        self.label_matcher: ContentIdMatcher = SimpleContentIdMatcher(label_by_content_id)
        self.text_matcher: ContentIdMatcher = PartialContentIdMatcher(raw_text_by_content_id)

    def _get_id_for_year_with_name(self, year_text: str, names: Sequence[str]) -> Optional[str]:
        if not names:
            return None
        return self.text_matcher.get_id_by_text(' '.join([*names, year_text]))

    def _get_range_ids(self, parts: Sequence[CitationPart]) -> List[str]:
        """Every reference a range such as `5-8` cites, where both its ends name one."""
        if len(parts) != 3 or not (parts[0].is_number and parts[2].is_number):
            return []
        dash = parts[1].text.strip()
        if parts[1].is_citation or not dash or any(char not in DASHES for char in dash):
            return []
        first, last = parts[0].text, parts[2].text
        if not (first.isdigit() and last.isdigit() and int(first) < int(last)):
            return []
        if not (self.label_matcher.get_id_by_text(first)
                and self.label_matcher.get_id_by_text(last)):
            return []
        content_ids = (
            self.label_matcher.get_id_by_text(str(number))
            for number in range(int(first), int(last) + 1)
        )
        return [content_id for content_id in content_ids if content_id]

    def get_citations(
        self,
        citation: SemanticReferenceCitation,
        context: CitationContext
    ) -> Tuple[List[SemanticContentWrapper], CitationContext]:
        """The callout as its citations, each linked where its evidence names one
        reference, and the text between them, with the context for a callout after it."""
        parts = split_citation_tokens(list(citation.merged_block.iter_all_tokens()))
        names, year = context.names, context.year
        result: List[SemanticContentWrapper] = []
        index = 0
        while index < len(parts):
            range_parts = parts[index:index + 3]
            range_ids = self._get_range_ids(range_parts)
            if range_ids:
                result.append(SemanticReferenceCitation(
                    layout_block=LayoutBlock.for_tokens([
                        token for range_part in range_parts for token in range_part.tokens
                    ]),
                    target_content_ids=range_ids
                ))
                index += 3
                continue
            part = parts[index]
            index += 1
            block = LayoutBlock.for_tokens(part.tokens)
            if not part.is_citation:
                result.append(SemanticTextContentWrapper(content=block))
                continue
            text = part.text
            content_id = self.label_matcher.get_id_by_text(text)
            if part.is_number:
                if not content_id and YEAR_REGEX.match(text):
                    content_id = self._get_id_for_year_with_name(text, names)
            elif not content_id and year and YEAR_LETTER_REGEX.match(text):
                content_id = self._get_id_for_year_with_name(year[:4] + text, names)
            elif not content_id:
                text = _get_text_without_pages(part.tokens)
                own_names = get_capitalised_words(re.split(YEAR_PATTERN, text)[0])
                if get_years(text) and not own_names:
                    content_id = self._get_id_for_year_with_name(text, names)
                else:
                    content_id = self.text_matcher.get_id_by_text(text)
                names = own_names or names
                year = (get_years(text) or [year])[-1]
            result.append(SemanticReferenceCitation(
                layout_block=block,
                target_content_ids=[content_id] if content_id else []
            ))
        return result, CitationContext(names, year)


def _continues_a_callout(content_list: Sequence[SemanticContentWrapper]) -> bool:
    """Whether only separators lie between the next callout and a citation before it."""
    if content_list and isinstance(content_list[-1], SemanticReferenceCitation):
        return True
    return (
        len(content_list) >= 2
        and isinstance(content_list[-2], SemanticReferenceCitation)
        and all(
            token in AUTHOR_YEAR_JOINERS
            for token in get_tokenized_tokens(content_list[-1].get_text())
        )
    )


def _preceding_text(content_list: Sequence[SemanticContentWrapper]) -> str:
    if not content_list or isinstance(content_list[-1], SemanticCitation):
        return ''
    return content_list[-1].get_text()


def link_reference_citations(
    parent: SemanticMixedContentWrapper,
    linker: ReferenceCitationLinker
):
    """Replaces each reference callout below the parent by its linked citations."""
    content_list: List[SemanticContentWrapper] = []
    context = CitationContext([])
    for content in parent.mixed_content:
        if isinstance(content, SemanticReferenceCitation):
            if not _continues_a_callout(content_list):
                context = CitationContext(get_names_before(_preceding_text(content_list)))
            citations, context = linker.get_citations(content, context)
            content_list.extend(citations)
            continue
        if isinstance(content, SemanticMixedContentWrapper):
            link_reference_citations(content, linker)
        content_list.append(content)
    parent.mixed_content = content_list
