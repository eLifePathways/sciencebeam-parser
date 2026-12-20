"""The raw reference note, with each part the parser found in it marked as a typed `seg`."""
from dataclasses import dataclass, field
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple, Type, Union

from lxml import etree

from sciencebeam_parser.document.layout_document import LayoutBlock, LayoutToken
from sciencebeam_parser.document.semantic_document import (
    NonWhitespaceSpan,
    SemanticAuthor,
    SemanticAuthorList,
    SemanticBookTitle,
    SemanticContentWrapper,
    SemanticDate,
    SemanticEditor,
    SemanticEditorList,
    SemanticExternalIdentifier,
    SemanticExternalIdentifierTypes,
    SemanticExternalUrl,
    SemanticGivenName,
    SemanticIssue,
    SemanticJournal,
    SemanticLabel,
    SemanticMiddleName,
    SemanticName,
    SemanticNameList,
    SemanticNameSuffix,
    SemanticNameTitle,
    SemanticPageRange,
    SemanticRawAuthors,
    SemanticRawEditors,
    SemanticRawReferenceText,
    SemanticReference,
    SemanticSurname,
    SemanticTitle,
    SemanticVolume
)
from sciencebeam_parser.document.tei.common import (
    TEI_E,
    get_default_attributes_for_layout_block,
    get_element_for_styles,
    get_required_styles
)
from sciencebeam_parser.utils.text import (
    is_reference_leading_character_to_remove,
    remove_whitespace
)


SEG_TYPE_BY_CONTENT_TYPE: Mapping[Type[SemanticContentWrapper], str] = {
    SemanticAuthorList: 'authors',
    SemanticEditorList: 'editors',
    SemanticRawAuthors: 'authors',
    SemanticRawEditors: 'editors',
    SemanticAuthor: 'name',
    SemanticEditor: 'name',
    SemanticSurname: 'surname',
    SemanticGivenName: 'given-name',
    SemanticMiddleName: 'middle-name',
    SemanticNameTitle: 'name-title',
    SemanticNameSuffix: 'name-suffix',
    SemanticTitle: 'title',
    SemanticJournal: 'journal',
    SemanticBookTitle: 'book-title',
    SemanticDate: 'date',
    SemanticVolume: 'volume',
    SemanticIssue: 'issue',
    SemanticPageRange: 'pages',
    SemanticExternalUrl: 'url'
}

SEG_TYPE_BY_EXTERNAL_IDENTIFIER_TYPE: Mapping[str, str] = {
    SemanticExternalIdentifierTypes.DOI: 'doi',
    SemanticExternalIdentifierTypes.PMID: 'pmid',
    SemanticExternalIdentifierTypes.PMCID: 'pmcid'
}


@dataclass
class _Part:
    seg_type: str
    start: int
    end: int
    children: List['_Part'] = field(default_factory=list)


def _get_non_whitespace_text(semantic_content: SemanticContentWrapper) -> str:
    return ''.join(remove_whitespace(token.text) for token in semantic_content.iter_tokens())


def _get_leading_punctuation_length(tokens: Sequence[LayoutToken]) -> int:
    length = 0
    for token in tokens:
        if not is_reference_leading_character_to_remove(token.text):
            break
        length += 1
    return length


class _Walk:
    """Places each part where the one before it ended, in the text from start to end."""

    def __init__(self, text: str, start: int, end: int, skippable_start: int = 0):
        self.text = text
        self.cursor = start
        self.end = end
        self.skippable_start = skippable_start

    def place(self, part_text: str) -> Optional[int]:
        for start in (self.cursor, self.skippable_start):
            if (
                part_text
                and start + len(part_text) <= self.end
                and self.text.startswith(part_text, start)
            ):
                self.cursor = start + len(part_text)
                self.skippable_start = 0
                return start
            if self.cursor != 0:
                break
        return None


def _iter_value_parts(
    semantic_content: SemanticContentWrapper,
    start: int
) -> Iterable[_Part]:
    spans: List[Tuple[str, Optional[NonWhitespaceSpan]]] = []
    if isinstance(semantic_content, SemanticDate):
        spans = [('year', semantic_content.year_span)]
    elif isinstance(semantic_content, SemanticPageRange):
        spans = [
            ('from', semantic_content.from_page_span),
            ('to', semantic_content.to_page_span)
        ]
    elif isinstance(semantic_content, SemanticExternalIdentifier):
        seg_type = SEG_TYPE_BY_EXTERNAL_IDENTIFIER_TYPE.get(
            semantic_content.external_identifier_type or ''
        )
        if seg_type:
            spans = [(seg_type, semantic_content.value_span)]
    for seg_type, span in spans:
        if span is not None:
            yield _Part(seg_type, start + span.start, start + span.end)


def _iter_parts(
    semantic_contents: Iterable[SemanticContentWrapper],
    walk: _Walk
) -> Iterable[_Part]:
    for semantic_content in semantic_contents:
        if isinstance(semantic_content, (SemanticRawReferenceText, SemanticLabel)):
            continue
        start = walk.place(_get_non_whitespace_text(semantic_content))
        if start is None:
            continue
        end = walk.cursor
        if isinstance(semantic_content, (SemanticNameList, SemanticName)):
            children = list(_iter_parts(semantic_content, _Walk(walk.text, start, end)))
            if isinstance(semantic_content, SemanticName) and children:
                start, end = children[0].start, children[-1].end
        else:
            children = list(_iter_value_parts(semantic_content, start))
        seg_type = SEG_TYPE_BY_CONTENT_TYPE.get(type(semantic_content))
        if seg_type is None or (isinstance(semantic_content, SemanticName) and not children):
            yield from children
            continue
        yield _Part(seg_type, start, end, children)


@dataclass
class _Character:
    text: str
    styles: Tuple[str, ...]
    is_whitespace: bool


def _get_characters(tokens: Sequence[LayoutToken]) -> List[_Character]:
    """The note's characters as the TEI writes them: a token's trailing whitespace takes its
    styles only where the next token has the same styles, and the last token's is dropped."""
    characters: List[_Character] = []
    for index, token in enumerate(tokens):
        styles = tuple(get_required_styles(token))
        characters.extend(_Character(c, styles, c.isspace()) for c in token.text)
        if index + 1 == len(tokens):
            break
        next_styles = tuple(get_required_styles(tokens[index + 1]))
        whitespace_styles = styles if next_styles == styles else ()
        characters.extend(_Character(c, whitespace_styles, True) for c in token.whitespace)
    return characters


def _iter_styled_runs(
    characters: Sequence[_Character]
) -> Iterable[Union[str, etree.ElementBase]]:
    run: List[_Character] = []
    for character in characters:
        if run and character.styles != run[0].styles:
            yield get_element_for_styles(list(run[0].styles), ''.join(c.text for c in run))
            run = []
        run.append(character)
    if run:
        yield get_element_for_styles(list(run[0].styles), ''.join(c.text for c in run))


def _iter_rendered(
    characters: Sequence[_Character],
    positions: Sequence[int],
    start: int,
    end: int,
    parts: Sequence[_Part]
) -> Iterable[Union[str, etree.ElementBase]]:
    position = start
    for part in parts:
        part_start = positions[part.start]
        part_end = positions[part.end - 1] + 1
        yield from _iter_styled_runs(characters[position:part_start])
        yield TEI_E(
            'seg',
            {'type': part.seg_type},
            *_iter_rendered(characters, positions, part_start, part_end, part.children)
        )
        position = part_end
    yield from _iter_styled_runs(characters[position:end])


def _get_shifted(part: _Part, offset: int) -> Optional[_Part]:
    """The part moved by offset, cut to start at 0, or None where it ends before 0."""
    end = part.end + offset
    if end <= 0:
        return None
    return _Part(part.seg_type, max(0, part.start + offset), end, [
        shifted for shifted in (_get_shifted(child, offset) for child in part.children)
        if shifted is not None
    ])


def get_tei_raw_reference_note_element(
    semantic_ref: SemanticReference,
    raw_reference_block: LayoutBlock
) -> etree.ElementBase:
    """The reference's raw text as a note, its parts marked where the parser found them."""
    tokens = list(raw_reference_block.iter_all_tokens())
    characters = _get_characters(tokens)
    positions = [index for index, c in enumerate(characters) if not c.is_whitespace]
    text = ''.join(characters[index].text for index in positions)
    label_text = ''.join(
        _get_non_whitespace_text(semantic_content)
        for semantic_content in semantic_ref
        if isinstance(semantic_content, SemanticLabel)
    )
    walk = _Walk(
        label_text + text, 0, len(label_text) + len(text),
        skippable_start=len(label_text) + _get_leading_punctuation_length(tokens)
    )
    parts = [
        shifted for shifted in (
            _get_shifted(part, -len(label_text)) for part in _iter_parts(semantic_ref, walk)
        )
        if shifted is not None
    ]
    return TEI_E(
        'note',
        {'type': 'raw_reference', **get_default_attributes_for_layout_block(raw_reference_block)},
        *_iter_rendered(characters, positions, 0, len(characters), parts)
    )
