"""Counting the cardinality of generated training data at each stage.

The reference of record is what `JatsFieldExtractor` emits, and every count is
taken per document so that a corpus total cannot hide a document that lost its
references.
"""
import logging
import re
from typing import (
    AbstractSet, Dict, FrozenSet, Iterable, Iterator, List, Mapping, Optional, Sequence,
    Set, Tuple
)

from lxml import etree

from sciencebeam_parser.models.data import LabeledLayoutToken, LayoutModelData
from sciencebeam_parser.training.jats.annotated_document import JatsAnnotatedLayoutDocument
from sciencebeam_parser.training.jats.field_vocab import (
    CITATION_LABEL_BY_SUB_FIELD,
    JatsFieldNames,
    JatsSubFieldNames
)


LOGGER = logging.getLogger(__name__)


# The element a model writes once per entity, by model name.  Counting elements
# only means something for a model whose labels mark repeated entities.
ENTITY_ELEMENT_NAME_BY_MODEL: Mapping[str, str] = {
    'reference-segmenter': 'bibl',
    'citation': 'bibl',
}

# Models whose labels mark regions rather than repeated entities: an element
# count says nothing about them, and they are listed rather than left out so
# that a model with no entry is a missing decision rather than a silent pass.
MODELS_WITHOUT_ENTITY_COUNT: FrozenSet[str] = frozenset({
    'segmentation',
    'header',
    'affiliation-address',
    'name-header',
    'name-citation',
    'fulltext',
    'figure',
    'table',
})


# The label whose starts count one entity once the TEI is parsed back to labels,
# by model.  This is the stage the training data ends up at, and the only one the
# delft conversion can see.
ENTITY_LABEL_BY_MODEL: Mapping[str, str] = {
    'reference-segmenter': '<reference>',
}

# Models whose entities are one training sequence each, so that the entity count
# cannot change at the parse and what can is which labels are marked.
MODELS_COUNTED_BY_LABEL: FrozenSet[str] = frozenset({'citation'})


def get_canonical_model_name(model_name: str) -> str:
    """One spelling for a model, since the two CLIs disagree on it.

    `generate_data` names models as its generators do, hyphenated, and
    `generate_delft_data` takes the underscored name the model registry uses.
    A lookup that missed on the spelling would report no counts at all.
    """
    return model_name.replace('_', '-')


def is_model_counted_by_label(model_name: str) -> bool:
    return get_canonical_model_name(model_name) in MODELS_COUNTED_BY_LABEL


def get_local_name(element: etree._Element) -> str:
    tag = element.tag
    if not isinstance(tag, str):
        return ''
    return tag.split('}', 1)[1] if tag.startswith('{') else tag


def count_entity_elements(model_name: str, tei_root: etree._Element) -> Optional[int]:
    """Return the number of entity elements the TEI holds, or None if the model has no count."""
    canonical_model_name = get_canonical_model_name(model_name)
    element_name = ENTITY_ELEMENT_NAME_BY_MODEL.get(canonical_model_name)
    if element_name is None:
        if canonical_model_name not in MODELS_WITHOUT_ENTITY_COUNT:
            LOGGER.warning(
                'no cardinality check defined for model %r, and it is not declared as having none',
                model_name
            )
        return None
    return sum(
        1 for element in tei_root.iter() if get_local_name(element) == element_name
    )


def get_labels_for_model_data_list(
    model_data_list: Sequence[LayoutModelData]
) -> FrozenSet[str]:
    """Return the labels marked in one entity's model data, without the B- prefix.

    Unlabeled model data carries no label attribute at all, which reads here as
    an entity that marks nothing.
    """
    labels = (
        getattr(model_data, 'label', None)
        for model_data in model_data_list
    )
    return frozenset(
        label[2:] if label.startswith('B-') else label
        for label in labels
        if label
    )


def count_citation_labels(
    reference_sub_field_names: Iterable[FrozenSet[str]],
    model_data_list_list: Sequence[Sequence[LayoutModelData]],
) -> Dict[str, Dict[str, int]]:
    """Count, per citation label, references whose JATS carries it and references marking it.

    Presence per reference rather than occurrences, since the label conventions
    differ: `<author>` covers a whole author list where a reference can set two
    `<pages>` values apart.  The two sides are counted independently -- a reference
    legitimately does not print everything its JATS carries, so what the record
    holds is a rate to compare across regenerations, not a per-reference
    requirement.
    """
    counts: Dict[str, Dict[str, int]] = {}

    def _entry(label: str) -> Dict[str, int]:
        return counts.setdefault(label, {'jats': 0, 'marked': 0})

    for sub_field_names in reference_sub_field_names:
        for label in {
            CITATION_LABEL_BY_SUB_FIELD[sub_field_name]
            for sub_field_name in sub_field_names
            if sub_field_name in CITATION_LABEL_BY_SUB_FIELD
        }:
            _entry(label)['jats'] += 1
    for model_data_list in model_data_list_list:
        for label in get_labels_for_model_data_list(model_data_list):
            _entry(label)['marked'] += 1
    return counts


# The first page stands for the range: a last page is often set shortened.
CITATION_NUMBER_SUB_FIELDS: Sequence[str] = (
    JatsSubFieldNames.REFERENCE_VOLUME,
    JatsSubFieldNames.REFERENCE_ISSUE,
    JatsSubFieldNames.REFERENCE_FPAGE,
    JatsSubFieldNames.REFERENCE_YEAR,
)

BIBLIOGRAPHIC_NUMBER_LABELS: FrozenSet[str] = frozenset({'<volume>', '<issue>', '<pages>'})

_DASH_RE = re.compile('[\u2010-\u2015\u2212]')
_NUMBER_VALUE_RE = re.compile(r'\d+(?:-\d+)?')


def _get_base_label(model_data: LayoutModelData) -> Optional[str]:
    label = getattr(model_data, 'label', None)
    if not label or label == 'O':
        return None
    return label[2:] if label[:2] in ('B-', 'I-') else label


def _get_token_text(model_data: LayoutModelData) -> str:
    token = model_data.layout_token
    return _DASH_RE.sub('-', token.text) if token is not None else ''


def get_number_value_tokens(text: str) -> Optional[Tuple[str, ...]]:
    """The tokens a number or number range is set as, or None for any other value."""
    value = _DASH_RE.sub('-', ''.join(text.split()))
    if not _NUMBER_VALUE_RE.fullmatch(value):
        return None
    return tuple(re.findall(r'\d+|-', value))


def _iter_occurrence_starts(
    token_texts: Sequence[str],
    value_tokens: Tuple[str, ...]
) -> Iterator[int]:
    for start in range(len(token_texts) - len(value_tokens) + 1):
        if tuple(token_texts[start:start + len(value_tokens)]) == value_tokens:
            yield start


def _get_reference_instance(
    model_data_list: Sequence[LayoutModelData],
    annotated: JatsAnnotatedLayoutDocument
) -> Optional[int]:
    for model_data in model_data_list:
        token = model_data.layout_token
        if token is None or annotated.get_token_field(token) != JatsFieldNames.REFERENCE:
            continue
        instance_id = annotated.get_token_instance(token)
        if instance_id:
            return instance_id
    return None


def count_citation_numbers(
    reference_sub_field_texts: Sequence[Mapping[str, str]],
    annotated: JatsAnnotatedLayoutDocument,
    model_data_list_list: Sequence[Sequence[LayoutModelData]],
) -> Dict[str, Dict[str, int]]:
    """Per number label, references that set the JATS value, and those marking none of it.

    A reference's instance is numbered per JATS reference, matched or not, which
    is what pairs a training sequence with the values it should carry.
    """
    counts: Dict[str, Dict[str, int]] = {}
    for model_data_list in model_data_list_list:
        instance_id = _get_reference_instance(model_data_list, annotated)
        if not instance_id or instance_id > len(reference_sub_field_texts):
            continue
        text_by_sub_field = reference_sub_field_texts[instance_id - 1]
        token_texts = [_get_token_text(model_data) for model_data in model_data_list]
        for sub_field_name in CITATION_NUMBER_SUB_FIELDS:
            value_tokens = get_number_value_tokens(text_by_sub_field.get(sub_field_name, ''))
            if value_tokens is None:
                continue
            starts = list(_iter_occurrence_starts(token_texts, value_tokens))
            if not starts:
                continue
            label = CITATION_LABEL_BY_SUB_FIELD[sub_field_name]
            entry = counts.setdefault(label, {'set': 0, 'unmarked': 0})
            entry['set'] += 1
            if not any(
                _get_base_label(model_data_list[start]) == label for start in starts
            ):
                entry['unmarked'] += 1
    return counts


def has_numbers_apart(model_data_list: Sequence[LayoutModelData]) -> bool:
    """Whether an unlabelled number sits between the reference's volume, issue and pages."""
    labels: List[Optional[str]] = [
        _get_base_label(model_data) for model_data in model_data_list
    ]
    positions = [
        index for index, label in enumerate(labels)
        if label in BIBLIOGRAPHIC_NUMBER_LABELS
    ]
    if not positions:
        return False
    return any(
        labels[index] is None and _get_token_text(model_data_list[index]).isdigit()
        for index in range(positions[0], positions[-1])
    )


def count_references_with_numbers_apart(
    model_data_list_list: Sequence[Sequence[LayoutModelData]]
) -> int:
    return sum(
        1 for model_data_list in model_data_list_list
        if has_numbers_apart(model_data_list)
    )


def _get_located_instances_by_field(
    annotated: JatsAnnotatedLayoutDocument
) -> Dict[str, Set[int]]:
    instances_by_field: Dict[str, Set[int]] = {}
    for field_name, _, instance_id in annotated.token_label_by_id.values():
        instances_by_field.setdefault(field_name, set()).add(instance_id)
    return instances_by_field


def count_placed_values(instance_ids: AbstractSet[int]) -> int:
    """How many of a field's declared values these placements account for.

    The aligner numbers an instance per value it matches, and leaves 0 on a
    token it reached through a sub-field, since the numbers are assigned per
    parent match. A byline matched name by name is therefore one value placed
    and not none -- and where the merged value also matched somewhere, the two
    are the same declared value rather than two of them.
    """
    numbered = {instance_id for instance_id in instance_ids if instance_id}
    if numbered:
        return len(numbered)
    return 1 if instance_ids else 0


def count_field_instances(
    declared_count_by_field: Mapping[str, int],
    annotated: JatsAnnotatedLayoutDocument,
    model_data_list_list: Sequence[Sequence[LayoutModelData]],
    labelled_fields: AbstractSet[str],
) -> Dict[str, Dict[str, int]]:
    """Per JATS field, the values declared, located anywhere, and marked in the region.

    A model whose data is cut from a region has three places to lose a value
    rather than two, and the middle count is what separates them: a value the
    page never printed was never located, and a value the region was cut away
    from was located and not marked.

    The three share the instance number the aligner assigns per value it places,
    so they are monotone -- an element count is not, because the TEI writer opens
    a new element wherever another label interleaves.

    A value the aligner reached only through a sub-field carries no number of its
    own, since the numbers are assigned per parent match. It still counts: what
    `located` answers is whether the field was placed at all.

    A field outside `labelled_fields` carries no `marked` count at all rather
    than a zero, since the model is not being taught it and a zero would read as
    a loss.
    """
    located_instances_by_field = _get_located_instances_by_field(annotated)
    marked_instances_by_field: Dict[str, set] = {}
    for model_data_list in model_data_list_list:
        for model_data in model_data_list:
            label = getattr(model_data, 'label', None)
            if not label or label == 'O':
                continue
            token = model_data.layout_token
            if token is None:
                continue
            field_name = annotated.get_token_field(token)
            if not field_name:
                continue
            marked_instances_by_field.setdefault(field_name, set()).add(
                annotated.get_token_instance(token)
            )
    counts: Dict[str, Dict[str, int]] = {}
    for field_name, declared in declared_count_by_field.items():
        entry = {
            'declared': declared,
            'located': count_placed_values(located_instances_by_field.get(field_name, set())),
        }
        if field_name in labelled_fields:
            entry['marked'] = count_placed_values(
                marked_instances_by_field.get(field_name, set())
            )
        counts[field_name] = entry
    return counts


def count_segmentation_lines(
    model_data_list_list: Sequence[Sequence[LayoutModelData]],
    annotated: JatsAnnotatedLayoutDocument,
) -> Dict[str, Dict[str, int]]:
    """Per region label, the lines the gold assigns it and the lines JATS grounded.

    `<body>` is the aligner's sink: a line it did not match is labelled `<body>`
    rather than left alone, so an ungrounded `<body>` line means the JATS had no
    opinion about it and a model trained on it is being taught the default.

    The two counts are kept apart per label instead of reduced to one share,
    because the line count of a region is the other thing worth comparing across
    regenerations, and because only `<body>` has a sink to read into the
    difference.
    """
    counts: Dict[str, Dict[str, int]] = {}
    for model_data_list in model_data_list_list:
        for model_data in model_data_list:
            label = getattr(model_data, 'label', None)
            if not label:
                continue
            if label.startswith('B-') or label.startswith('I-'):
                label = label[2:]
            entry = counts.setdefault(label, {'lines': 0, 'grounded': 0})
            entry['lines'] += 1
            layout_line = model_data.layout_line
            if layout_line is not None and any(
                annotated.get_token_field(token) for token in layout_line.tokens
            ):
                entry['grounded'] += 1
    return counts


def _iter_labels(
    labeled_layout_tokens: Iterable[LabeledLayoutToken]
) -> Iterator[str]:
    for labeled_layout_token in labeled_layout_tokens:
        if labeled_layout_token.label:
            yield labeled_layout_token.label


def count_entity_starts(
    model_name: str,
    labeled_layout_tokens_list: Sequence[Sequence[LabeledLayoutToken]]
) -> Optional[int]:
    """Entities the training data ends up with, or None for a model counted by label.

    Fewer of these than the TEI holds elements is a boundary lost between
    siblings; the elements are what generation recorded.
    """
    entity_label = ENTITY_LABEL_BY_MODEL.get(get_canonical_model_name(model_name))
    if entity_label is None:
        return None
    return sum(
        1
        for labeled_layout_tokens in labeled_layout_tokens_list
        for label in _iter_labels(labeled_layout_tokens)
        if label == 'B-' + entity_label
    )


def count_label_starts_per_sequence(
    labeled_layout_tokens_list: Sequence[Sequence[LabeledLayoutToken]]
) -> Dict[str, int]:
    """Per label, the number of sequences that mark it.

    Presence per sequence, so it is comparable with what generation recorded as
    marked for the citation model, where one sequence is one reference.
    """
    counts: Dict[str, int] = {}
    for labeled_layout_tokens in labeled_layout_tokens_list:
        for label in {
            label[2:]
            for label in _iter_labels(labeled_layout_tokens)
            if label.startswith('B-')
        }:
            counts[label] = counts.get(label, 0) + 1
    return counts
