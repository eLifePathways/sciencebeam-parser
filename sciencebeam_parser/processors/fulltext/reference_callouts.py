import re
from typing import Iterable, Optional

from sciencebeam_parser.document.semantic_document import (
    SemanticAuthor,
    SemanticLabel,
    SemanticReference,
    SemanticSurname
)
from sciencebeam_parser.models.data import CalloutTypes, ReferenceCallouts


# Grobid's ReferenceMarkerMatcher patterns; Java's \d and \s are ASCII only
NUMBERED_CITATION_PATTERN = re.compile(
    r'[\(\[]?\s*(?:\d+[-−–]\d+,|\d+,[ ]*)*[ ]*(?:\d+[-–]\d+|\d+)\s*[\)\]]?',
    re.ASCII
)
AUTHOR_NAME_PATTERN = re.compile(r'[A-Z][^\W\d_]+')
YEAR_PATTERN = re.compile(r'[12][0-9]{3}[a-d]?')

LABEL_LEADING_CHARS = '([{<,. \n'
LABEL_TRAILING_CHARS = ')}]>,.: \n'


def get_label_for_matching(label: str) -> str:
    return label.lstrip(LABEL_LEADING_CHARS).rstrip(LABEL_TRAILING_CHARS)


def is_numbered_label(label: str) -> bool:
    text = label.strip()
    return bool(
        NUMBERED_CITATION_PATTERN.fullmatch(text)
        or (NUMBERED_CITATION_PATTERN.search(text) and AUTHOR_NAME_PATTERN.search(text))
    )


def is_author_label(label: str) -> bool:
    text = label.strip()
    return bool(YEAR_PATTERN.search(text) and AUTHOR_NAME_PATTERN.search(text))


def get_first_author_surname(reference: SemanticReference) -> Optional[str]:
    first_author = next(iter(reference.iter_by_type_recursively(SemanticAuthor)), None)
    if first_author is None:
        return None
    return ' '.join(
        surname.value or surname.get_text()
        for surname in first_author.iter_by_type(SemanticSurname)
    ) or None


def get_reference_callouts(references: Iterable[SemanticReference]) -> ReferenceCallouts:
    """The callout type and known callout texts Grobid derives from the references."""
    references = list(references)
    labels = [
        get_label_for_matching(label_text)
        for label_text in (
            reference.get_text_by_type(SemanticLabel) for reference in references
        )
        if label_text
    ]
    surnames = [get_first_author_surname(reference) for reference in references]
    majority = len(references) // 2
    callout_type = CalloutTypes.UNKNOWN
    if sum(is_numbered_label(label) for label in labels) > majority:
        callout_type = CalloutTypes.NUMBER
    elif sum(
        is_author_label(label) for label in labels if not is_numbered_label(label)
    ) > majority:
        callout_type = CalloutTypes.AUTHOR
    return ReferenceCallouts(
        known_texts=frozenset(
            text.strip() for text in [*labels, *surnames] if text and text.strip()
        ),
        callout_type=callout_type
    )
