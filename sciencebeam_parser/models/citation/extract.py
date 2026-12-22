import logging
import re
from typing import Callable, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from sciencebeam_parser.utils.labels import OTHER_LABELS
from sciencebeam_parser.utils.misc import iter_ids
from sciencebeam_parser.utils.text import remove_whitespace
from sciencebeam_parser.document.semantic_document import (
    NonWhitespaceSpan,
    SemanticBookTitle,
    SemanticContentWrapper,
    SemanticDate,
    SemanticExternalIdentifier,
    SemanticExternalIdentifierTypes,
    SemanticExternalUrl,
    SemanticInvalidReference,
    SemanticIssue,
    SemanticJournal,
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
    SemanticVolume,
    T_SemanticContentFactory
)
from sciencebeam_parser.document.layout_document import LayoutBlock, LayoutLink, LayoutToken
from sciencebeam_parser.models.citation.doi import find_printed_doi_span
from sciencebeam_parser.models.citation.links import set_reference_doi_from_links
from sciencebeam_parser.models.citation.labels import IDENTIFIER_LABEL, NOTE_CITATION_LABELS
from sciencebeam_parser.models.extract import SimpleModelSemanticExtractor


LOGGER = logging.getLogger(__name__)


# copied and adapted from:
# https://github.com/kermitt2/grobid/blob/0.6.2/grobid-core/src/main/java/org/grobid/core/utilities/TextUtilities.java#L66
PMID_PATTERN = (
    r"(?:(?:(?:Pub(?:\s)?Med(?:\s)?)?PMID)|(?:Pub(?:\s)?Med(?:\s)?(?:ID)?))"
    r"(?:\s)?(?:\:)?(?:\s)*(\d{1,8})"
)

PMCID_PATTERN = r"(?:PMC)(\d{1,})"

# copied and adapted from:
# https://github.com/kermitt2/grobid/blob/0.6.2/grobid-core/src/main/java/org/grobid/core/utilities/TextUtilities.java#L62-L63
ARXIV_PATTERN = (
    r"(?:arXiv\s?(?:\.org)?\s?\:\s?(\d{4}\s?\.\s?\d{4,5}(?:v\d+)?))"
    r"|(?:arXiv\s?(?:\.org)?\s?\:\s?([ a-zA-Z\-\.]*\s?/\s?\d{7}(?:v\d+)?))"
)

# https://en.wikipedia.org/wiki/Publisher_Item_Identifier
PII_PATTERN = r'\b([S,B]\W*(?:[0-9xX]\W*){15,}[0-9xX])'

FURTHER_IDENTIFIER_START_PATTERN = re.compile(
    r'(?:PMID|PMCID|PubMed|doi\b|10\.\d{4,9}/)', flags=re.IGNORECASE
)

PUBMED_IDENTIFIER_TYPES = {
    SemanticExternalIdentifierTypes.PMID,
    SemanticExternalIdentifierTypes.PMCID
}


SIMPLE_SEMANTIC_CONTENT_CLASS_BY_TAG: Mapping[str, T_SemanticContentFactory] = {
    '<author>': SemanticRawAuthors,
    '<editor>': SemanticRawEditors,
    '<title>': SemanticTitle,
    '<journal>': SemanticJournal,
    '<booktitle>': SemanticBookTitle,
    '<volume>': SemanticVolume,
    '<issue>': SemanticIssue,
    '<publisher>': SemanticPublisher,
    '<location>': SemanticLocation
}


def _is_doi(semantic_content: SemanticContentWrapper) -> bool:
    return (
        isinstance(semantic_content, SemanticExternalIdentifier)
        and semantic_content.external_identifier_type == SemanticExternalIdentifierTypes.DOI
    )


def _is_collaboration(semantic_content: SemanticContentWrapper) -> bool:
    return (
        isinstance(semantic_content, SemanticNote)
        and semantic_content.note_type == '<collaboration>'
    )


IS_REFERENCE_FIELD_BY_NAME: Mapping[str, Callable[[SemanticContentWrapper], bool]] = {
    'title': lambda c: isinstance(c, SemanticTitle),
    'journal': lambda c: isinstance(c, SemanticJournal),
    'book_title': lambda c: isinstance(c, SemanticBookTitle),
    'authors': lambda c: isinstance(c, SemanticRawAuthors),
    'editors': lambda c: isinstance(c, SemanticRawEditors),
    'collaboration': _is_collaboration,
    'doi': _is_doi,
    'identifier': lambda c: isinstance(c, SemanticExternalIdentifier),
    'url': lambda c: isinstance(c, SemanticExternalUrl)
}


class FragmentLinkDoi:
    """Where the DOI of a link goes when it is all that would keep a reference."""

    PREVIOUS_REFERENCE = 'previous_reference'
    OWN_REFERENCE = 'own_reference'


FRAGMENT_LINK_DOI_VALUES = (FragmentLinkDoi.PREVIOUS_REFERENCE, FragmentLinkDoi.OWN_REFERENCE)

DEFAULT_FRAGMENT_LINK_DOI = FragmentLinkDoi.PREVIOUS_REFERENCE


class ReferenceTitlesMode:
    """Which of a reference's titles it keeps as titles."""

    ALL = 'all'
    LONGEST = 'longest'


REFERENCE_TITLES_MODES = (ReferenceTitlesMode.ALL, ReferenceTitlesMode.LONGEST)

DEFAULT_REFERENCE_TITLES_MODE = ReferenceTitlesMode.ALL


class ReferenceDoisMode:
    """Which of a reference's DOIs it keeps as DOIs."""

    ALL = 'all'
    FIRST = 'first'


REFERENCE_DOIS_MODES = (ReferenceDoisMode.ALL, ReferenceDoisMode.FIRST)

DEFAULT_REFERENCE_DOIS_MODE = ReferenceDoisMode.ALL


DEFAULT_REFERENCE_KEPT_BY_ANY_OF: Sequence[str] = (
    'title', 'journal', 'book_title', 'authors', 'editors', 'identifier', 'url'
)


def validate_reference_field_names(field_names: Sequence[str]) -> Sequence[str]:
    unknown = [name for name in field_names if name not in IS_REFERENCE_FIELD_BY_NAME]
    if unknown:
        raise ValueError(
            f'unknown reference fields: {unknown!r},'
            f' expected any of {list(IS_REFERENCE_FIELD_BY_NAME)}'
        )
    return field_names


PAGE_RANGE_SEPARATOR_PATTERN = re.compile(r'[-\u00ad\u2010-\u2015\u2212]+')

# a range whose dash has no character in the PDF's text layer
_PAGE_RANGE_WITHOUT_A_DASH_PATTERN = re.compile(r'\s*([^\W_]*\d+)\s+([^\W_]*\d+)\s*')


# the run of letters and digits nearest the dash, leaving out a "pp." or a full stop,
# and a lowercase "p" or "pp" set against the number ("p123"); an uppercase "P" is part of
# the page number ("P06007")
_GLUED_PAGE_LABEL = r'(?:\bp{1,2}(?=\d))?'
_FROM_PAGE_PATTERN = re.compile(_GLUED_PAGE_LABEL + r'([^\W_]+)$')
_TO_PAGE_PATTERN = re.compile(r'^' + _GLUED_PAGE_LABEL + r'([^\W_]+)')


def _split_page_range(page_range_text: str) -> List[str]:
    page_parts = PAGE_RANGE_SEPARATOR_PATTERN.split(page_range_text)
    if len(page_parts) == 1:
        without_a_dash = _PAGE_RANGE_WITHOUT_A_DASH_PATTERN.fullmatch(page_range_text)
        if without_a_dash:
            return list(without_a_dash.groups())
    return page_parts


def parse_page_range(layout_block: LayoutBlock) -> SemanticPageRange:
    page_range_text = layout_block.text
    page_parts = _split_page_range(page_range_text)
    if len(page_parts) == 2:
        from_page_match = _FROM_PAGE_PATTERN.search(page_parts[0].strip())
        to_page_match = _TO_PAGE_PATTERN.search(page_parts[1].strip())
        from_page = from_page_match.group(1) if from_page_match else page_parts[0].strip()
        to_page = to_page_match.group(1) if to_page_match else page_parts[1].strip()
        if to_page and len(to_page) < len(from_page):
            to_page = from_page[:-(len(to_page))] + to_page
        from_text = remove_whitespace(page_parts[0])
        to_text = remove_whitespace(page_parts[1])
        to_start = len(remove_whitespace(page_range_text)) - len(to_text)
        from_match = _FROM_PAGE_PATTERN.search(from_text)
        to_match = _TO_PAGE_PATTERN.search(to_text)
        return SemanticPageRange(
            layout_block=layout_block,
            from_page=from_page,
            to_page=to_page,
            from_page_span=NonWhitespaceSpan(*from_match.span(1)) if from_match else None,
            to_page_span=(
                NonWhitespaceSpan(to_start + to_match.start(1), to_start + to_match.end(1))
                if to_match else None
            )
        )
    return SemanticPageRange(layout_block=layout_block)


def parse_web(layout_block: LayoutBlock) -> Union[SemanticExternalUrl, SemanticExternalIdentifier]:
    value = remove_whitespace(layout_block.text)
    doi_span = find_printed_doi_span(layout_block.text)
    if doi_span:
        return SemanticExternalIdentifier(
            layout_block=layout_block,
            value=value[doi_span.start:doi_span.end],
            external_identifier_type=SemanticExternalIdentifierTypes.DOI,
            value_span=doi_span
        )
    return SemanticExternalUrl(
        layout_block=layout_block,
        value=value
    )


def _detect_external_identifier(
    text: str
) -> Tuple[Optional[str], str, NonWhitespaceSpan]:
    """Return the identifier's type, its value, and where the value lies in the text."""
    value = remove_whitespace(text)
    doi_span = find_printed_doi_span(text)
    if doi_span:
        return (
            SemanticExternalIdentifierTypes.DOI,
            value[doi_span.start:doi_span.end],
            doi_span
        )
    m = re.search(PMCID_PATTERN, value)
    if m:
        return (
            SemanticExternalIdentifierTypes.PMCID, 'PMC' + m.group(1), NonWhitespaceSpan(*m.span())
        )
    m = re.search(ARXIV_PATTERN, value)
    if m:
        group = 1 if m.group(1) else 2
        return (
            SemanticExternalIdentifierTypes.ARXIV, m.group(group), NonWhitespaceSpan(*m.span(group))
        )
    m = re.match(PMID_PATTERN, value, flags=re.IGNORECASE)
    if m:
        return SemanticExternalIdentifierTypes.PMID, m.group(1), NonWhitespaceSpan(*m.span(1))
    m = re.search(PII_PATTERN, value)
    if m:
        return SemanticExternalIdentifierTypes.PII, m.group(1), NonWhitespaceSpan(*m.span(1))
    return None, value, NonWhitespaceSpan(0, len(value))


def _get_external_identifier_type(tokens: Sequence[LayoutToken]) -> Optional[str]:
    return _detect_external_identifier(LayoutBlock.for_tokens(list(tokens)).text)[0]


def _has_digit(tokens: Sequence[LayoutToken]) -> bool:
    return any(character.isdigit() for token in tokens for character in token.text)


def split_further_pubmed_identifiers(layout_block: LayoutBlock) -> List[LayoutBlock]:
    """The block, split before each identifier set after a space where one side is a PMID or
    PMCID and the other side is not the same type, such as a PMID after a DOI.
    A label before an identifier, such as 'PubMed' in 'PubMed PMID: 1234', stays with it."""
    tokens = list(layout_block.iter_all_tokens())
    blocks: List[LayoutBlock] = []
    start = 0
    for index in range(1, len(tokens)):
        if not tokens[index - 1].whitespace:
            continue
        if not FURTHER_IDENTIFIER_START_PATTERN.match(
            remove_whitespace(LayoutBlock.for_tokens(tokens[index:]).text)
        ):
            continue
        left_type = _get_external_identifier_type(tokens[start:index])
        if left_type is None and not _has_digit(tokens[start:index]):
            continue
        identifier_types = {left_type, _get_external_identifier_type(tokens[index:])}
        if len(identifier_types) == 2 and identifier_types & PUBMED_IDENTIFIER_TYPES:
            blocks.append(LayoutBlock.for_tokens(tokens[start:index]))
            start = index
    blocks.append(LayoutBlock.for_tokens(tokens[start:]))
    return blocks


def split_identifier_entities(
    entity_tokens: Sequence[Tuple[str, LayoutBlock]]
) -> List[Tuple[str, LayoutBlock]]:
    """A URL or identifier entity holding a further PubMed identifier, or one before a DOI,
    becomes one entity each, the further ones labelled as identifiers."""
    split: List[Tuple[str, LayoutBlock]] = []
    for name, layout_block in entity_tokens:
        if name not in (IDENTIFIER_LABEL, '<web>'):
            split.append((name, layout_block))
            continue
        first_block, *further_blocks = split_further_pubmed_identifiers(layout_block)
        split.append((name, first_block))
        split.extend((IDENTIFIER_LABEL, further_block) for further_block in further_blocks)
    return split


PUBMED_LABEL_TOKENS = {'pmid', 'pmcid', 'pubmed'}

PUBMED_LABEL_SEPARATOR_TOKENS = {':', '#', 'id'}

PUBMED_IDENTIFIER_VALUE_TOKEN_PATTERN = re.compile(r'(?:PMC)?\d{5,8}', flags=re.IGNORECASE)


def _get_end_of_split_pmcid_value(tokens: Sequence[LayoutToken], index: int) -> int:
    """The index of the digits after a 'PMC' token, which tokenising splits off."""
    if (
        tokens[index].text.lower() == 'pmc'
        and not tokens[index].whitespace
        and index + 1 < len(tokens)
        and tokens[index + 1].text.isdigit()
    ):
        return index + 1
    return index


def _find_labelled_pubmed_identifier(
    tokens: Sequence[LayoutToken],
    excluded_types: Set[str]
) -> Optional[Tuple[int, int]]:
    """Where a labelled PMID or PMCID is set in the tokens, as a token range."""
    for start, token in enumerate(tokens):
        if token.text.lower() not in PUBMED_LABEL_TOKENS:
            continue
        for end in range(start + 1, min(start + 5, len(tokens))):
            value_end = _get_end_of_split_pmcid_value(tokens, end) + 1
            if PUBMED_IDENTIFIER_VALUE_TOKEN_PATTERN.fullmatch(
                LayoutBlock.for_tokens(list(tokens[end:value_end])).text
            ):
                identifier_type = _get_external_identifier_type(tokens[start:value_end])
                if (
                    identifier_type in PUBMED_IDENTIFIER_TYPES
                    and identifier_type not in excluded_types
                ):
                    return start, value_end
                break
            if tokens[end].text.lower() not in PUBMED_LABEL_SEPARATOR_TOKENS:
                break
    return None


def _iter_unlabelled_note_with_pubmed_identifiers(
    note: SemanticNote,
    excluded_types: Set[str]
) -> Iterable[SemanticContentWrapper]:
    tokens = list(note.iter_tokens())
    while True:
        found = _find_labelled_pubmed_identifier(tokens, excluded_types)
        if found is None:
            break
        start, end = found
        if start:
            yield SemanticNote(
                layout_block=LayoutBlock.for_tokens(tokens[:start]), note_type=note.note_type
            )
        identifier = parse_pubnum(LayoutBlock.for_tokens(tokens[start:end]))
        assert identifier.external_identifier_type
        excluded_types.add(identifier.external_identifier_type)
        yield identifier
        tokens = tokens[end:]
    if tokens:
        yield SemanticNote(layout_block=LayoutBlock.for_tokens(tokens), note_type=note.note_type)


def add_pubmed_identifiers_from_unlabelled_text(ref: SemanticReference) -> None:
    """Turn a labelled PMID or PMCID left in the unlabelled text into an identifier,
    where the reference has none of that type."""
    excluded_types = {
        semantic_content.external_identifier_type
        for semantic_content in ref.mixed_content
        if isinstance(semantic_content, SemanticExternalIdentifier)
        and semantic_content.external_identifier_type
    }
    mixed_content: List[SemanticContentWrapper] = []
    for semantic_content in ref.mixed_content:
        if (
            isinstance(semantic_content, SemanticNote)
            and semantic_content.note_type in OTHER_LABELS
        ):
            mixed_content.extend(
                _iter_unlabelled_note_with_pubmed_identifiers(semantic_content, excluded_types)
            )
        else:
            mixed_content.append(semantic_content)
    ref.mixed_content = mixed_content


def get_detected_external_identifier_type_and_value_for_text(
    text: str
) -> Tuple[Optional[str], str]:
    external_identifier_type, value, _ = _detect_external_identifier(text)
    return external_identifier_type, value


def get_detected_external_identifier_type_for_text(text: str) -> Optional[str]:
    external_identifier_type, _ = get_detected_external_identifier_type_and_value_for_text(
        text
    )
    return external_identifier_type


def parse_pubnum(layout_block: LayoutBlock) -> SemanticExternalIdentifier:
    external_identifier_type, value, value_span = _detect_external_identifier(
        layout_block.text
    )
    return SemanticExternalIdentifier(
        layout_block=layout_block,
        value=value,
        external_identifier_type=external_identifier_type,
        value_span=value_span
    )


def parse_date(layout_block: LayoutBlock) -> SemanticDate:
    value = remove_whitespace(layout_block.text)
    m = re.search(r'(\d{4})', value)
    if not m:
        return SemanticDate(layout_block=layout_block)
    return SemanticDate(
        layout_block=layout_block,
        year=int(m.group(1)),
        year_span=NonWhitespaceSpan(*m.span(1))
    )


def has_doi(ref: SemanticReference) -> bool:
    return any(_is_doi(semantic_content) for semantic_content in ref)


def is_reference_kept_by_a_doi(kept_by_any_of: Sequence[str]) -> bool:
    return any(name in ('doi', 'identifier') for name in kept_by_any_of)


def validate_fragment_link_doi(fragment_link_doi: str, kept_by_any_of: Sequence[str]) -> None:
    if fragment_link_doi not in FRAGMENT_LINK_DOI_VALUES:
        raise ValueError(
            f'unknown fragment_link_doi: {fragment_link_doi!r},'
            f' expected one of {list(FRAGMENT_LINK_DOI_VALUES)}'
        )
    if (
        fragment_link_doi == FragmentLinkDoi.OWN_REFERENCE
        and not is_reference_kept_by_a_doi(kept_by_any_of)
    ):
        raise ValueError(
            'fragment_link_doi: own_reference needs doi or identifier in references.kept_by_any_of'
        )


def _as_note(semantic_content: SemanticContentWrapper, note_type: str) -> SemanticNote:
    return SemanticNote(
        layout_block=LayoutBlock.merge_blocks(list(semantic_content.iter_blocks())),
        note_type=note_type
    )


def keep_the_longest_title(ref: SemanticReference) -> None:
    """Keep the longest title, the first of equals, and turn the others into notes."""
    titles = list(ref.iter_by_type(SemanticTitle))
    if len(titles) < 2:
        return
    longest = max(titles, key=lambda title: len(title.get_text()))
    ref.mixed_content = [
        _as_note(c, 'title') if isinstance(c, SemanticTitle) and c is not longest else c
        for c in ref.mixed_content
    ]


def keep_the_first_doi(ref: SemanticReference) -> None:
    """Keep the first DOI and turn the others into notes."""
    dois = [c for c in ref.mixed_content if _is_doi(c)]
    ref.mixed_content = [
        _as_note(c, 'doi') if _is_doi(c) and c is not dois[0] else c
        for c in ref.mixed_content
    ]


def is_reference_valid(
    ref: SemanticReference,
    kept_by_any_of: Sequence[str] = DEFAULT_REFERENCE_KEPT_BY_ANY_OF
) -> bool:
    is_field_list = [IS_REFERENCE_FIELD_BY_NAME[name] for name in kept_by_any_of]
    return any(
        is_field(semantic_content)
        for semantic_content in ref
        for is_field in is_field_list
    )


def get_invalid_reference(ref: SemanticReference) -> SemanticInvalidReference:
    return SemanticInvalidReference(
        mixed_content=[
            semantic_content
            for semantic_content in ref
            if not isinstance(semantic_content, SemanticRawReferenceText)
        ]
    )


def join_page_ranges_split_at_the_dash(
    entity_tokens: Sequence[Tuple[str, LayoutBlock]]
) -> List[Tuple[str, LayoutBlock]]:
    """The entities, with two page spans and only a dash between them joined into one range."""
    joined: List[Tuple[str, LayoutBlock]] = []
    index = 0
    while index < len(entity_tokens):
        window = entity_tokens[index:index + 3]
        if (
            len(window) == 3
            and window[0][0] == '<pages>'
            and window[1][0] != '<pages>'
            and PAGE_RANGE_SEPARATOR_PATTERN.fullmatch(remove_whitespace(window[1][1].text))
            and window[2][0] == '<pages>'
        ):
            joined.append(('<pages>', LayoutBlock.merge_blocks(block for _, block in window)))
            index += 3
            continue
        joined.append(entity_tokens[index])
        index += 1
    return joined


class CitationSemanticExtractor(SimpleModelSemanticExtractor):
    def __init__(self):
        super().__init__(
            semantic_content_class_by_tag=SIMPLE_SEMANTIC_CONTENT_CLASS_BY_TAG,
            expected_note_tags=NOTE_CITATION_LABELS
        )

    def get_semantic_content_for_entity_name(  # pylint: disable=too-many-return-statements
        self,
        name: str,
        layout_block: LayoutBlock
    ) -> SemanticContentWrapper:
        if name == '<pages>':
            return parse_page_range(layout_block)
        if name == '<web>':
            return parse_web(layout_block)
        if name == IDENTIFIER_LABEL:
            return parse_pubnum(layout_block)
        if name == '<date>':
            return parse_date(layout_block)
        return super().get_semantic_content_for_entity_name(name, layout_block)

    def iter_semantic_content_for_entity_blocks(  # pylint: disable=arguments-differ
        self,
        entity_tokens: Iterable[Tuple[str, LayoutBlock]],
        semantic_raw_reference: Optional[SemanticRawReference] = None,
        reference_kept_by_any_of: Sequence[str] = DEFAULT_REFERENCE_KEPT_BY_ANY_OF,
        links: Sequence[LayoutLink] = (),
        fragment_link_doi: str = DEFAULT_FRAGMENT_LINK_DOI,
        select_titles: str = DEFAULT_REFERENCE_TITLES_MODE,
        select_dois: str = DEFAULT_REFERENCE_DOIS_MODE,
        **kwargs
    ) -> Iterable[SemanticContentWrapper]:
        entity_tokens = split_identifier_entities(
            join_page_ranges_split_at_the_dash(list(entity_tokens))
        )
        LOGGER.debug('entity_tokens: %s', entity_tokens)
        ids_iterator = iter(iter_ids('b'))

        def _new_reference() -> SemanticReference:
            new_ref = SemanticReference()
            if semantic_raw_reference is not None:
                new_ref.content_id = semantic_raw_reference.content_id
                for semantic_content in semantic_raw_reference:
                    new_ref.add_content(semantic_content)
            if not new_ref.content_id:
                new_ref.content_id = next(ids_iterator, '?')
            return new_ref

        ref: Optional[SemanticReference] = (
            _new_reference() if semantic_raw_reference is not None else None
        )
        for name, layout_block in entity_tokens:
            if ref is None:
                ref = _new_reference()
            semantic_content = self.get_semantic_content_for_entity_name(
                name, layout_block=layout_block
            )
            ref.add_content(semantic_content)
        if ref is not None:
            add_pubmed_identifiers_from_unlabelled_text(ref)
        if ref is not None and semantic_raw_reference is not None and (
            is_reference_valid(ref, reference_kept_by_any_of)
            or (
                fragment_link_doi == FragmentLinkDoi.OWN_REFERENCE
                and is_reference_kept_by_a_doi(reference_kept_by_any_of)
            )
        ):
            set_reference_doi_from_links(ref, list(semantic_raw_reference.iter_tokens()), links)
        if ref is not None and select_titles == ReferenceTitlesMode.LONGEST:
            keep_the_longest_title(ref)
        if ref is not None and select_dois == ReferenceDoisMode.FIRST:
            keep_the_first_doi(ref)
        if ref is not None and not is_reference_valid(ref, reference_kept_by_any_of):
            yield get_invalid_reference(ref)
        elif ref is not None:
            yield ref
