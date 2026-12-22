"""What speaks against a citation training sequence, judged against its JATS reference."""
import re
from dataclasses import dataclass
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from sciencebeam_parser.models.data import LayoutModelData
from sciencebeam_parser.training.jats.annotated_document import JatsAnnotatedLayoutDocument
from sciencebeam_parser.training.jats.field_vocab import (
    CITATION_LABEL_BY_SUB_FIELD,
    JatsFieldNames,
    JatsSubFieldNames
)
from sciencebeam_parser.training.quality.counting import has_numbers_apart


MAX_UNLABELLED_SHARE = 0.3

# Labelled as the JATS gives them, or the reference is not trusted.
CHECKED_LABEL_SUB_FIELDS: Sequence[str] = (
    JatsSubFieldNames.REFERENCE_YEAR,
    JatsSubFieldNames.REFERENCE_VOLUME,
    JatsSubFieldNames.REFERENCE_ISSUE,
    JatsSubFieldNames.REFERENCE_FPAGE,
)

# Which label these take follows conventions the JATS does not share, such as a
# DOI inside a link, so they count only where no label holds them.
CHECKED_TEXT_SUB_FIELDS: Sequence[str] = (
    JatsSubFieldNames.REFERENCE_DOI,
    JatsSubFieldNames.REFERENCE_ARTICLE_TITLE,
    JatsSubFieldNames.REFERENCE_SOURCE,
    JatsSubFieldNames.REFERENCE_BOOK_TITLE,
)

_NAME_BY_SUB_FIELD: Mapping[str, str] = {
    JatsSubFieldNames.REFERENCE_YEAR: 'year',
    JatsSubFieldNames.REFERENCE_VOLUME: 'volume',
    JatsSubFieldNames.REFERENCE_ISSUE: 'issue',
    JatsSubFieldNames.REFERENCE_FPAGE: 'first page',
    JatsSubFieldNames.REFERENCE_DOI: 'DOI',
    JatsSubFieldNames.REFERENCE_ARTICLE_TITLE: 'title',
    JatsSubFieldNames.REFERENCE_SOURCE: 'source',
    JatsSubFieldNames.REFERENCE_BOOK_TITLE: 'title',
}

_DASH_RE = re.compile('[\u2010-\u2015\u2212]')
_SUBDIGIT_RE = re.compile(r'\d+|\D+')


@dataclass(frozen=True)
class ReferenceConfidence:
    issues: Tuple[str, ...]
    unlabelled_share: float

    @property
    def is_high(self) -> bool:
        return not self.issues

    def to_json_dict(self) -> Dict[str, object]:
        return {'issues': list(self.issues), 'unlabelled_share': self.unlabelled_share}


def _get_base_label(model_data: LayoutModelData) -> Optional[str]:
    label = getattr(model_data, 'label', None)
    if not label or label == 'O':
        return None
    return label[2:] if label[:2] in ('B-', 'I-') else label


def _get_key(text: str) -> str:
    return _DASH_RE.sub('-', ''.join(text.split())).casefold()


def iter_occurrences(token_keys: Sequence[str], value: str) -> Iterator[range]:
    """The token ranges whose text, without whitespace, is the value.

    A token splits where letters meet digits, so `2020` is found in `2020Jul`.
    """
    value_key = _get_key(value)
    if not value_key:
        return
    pieces = [
        (piece, token_index)
        for token_index, token_key in enumerate(token_keys)
        for piece in _SUBDIGIT_RE.findall(token_key)
    ]
    for start, (start_piece, start_token_index) in enumerate(pieces):
        if not value_key.startswith(start_piece):
            continue
        text = ''
        for piece, token_index in pieces[start:]:
            text += piece
            if text == value_key:
                yield range(start_token_index, token_index + 1)
            if not value_key.startswith(text):
                break


def get_unlabelled_share(
    model_data_list: Sequence[LayoutModelData],
    link_texts: Sequence[str] = ()
) -> float:
    """The share of letters and digits no label holds, the link texts left out."""
    labels = [_get_base_label(model_data) for model_data in model_data_list]
    token_keys = [_get_token_key(model_data) for model_data in model_data_list]
    link_indices: Set[int] = {
        index
        for link_text in link_texts
        for occurrence in iter_occurrences(token_keys, link_text)
        if all(labels[index] is None for index in occurrence)
        for index in occurrence
    }
    total = unlabelled = 0
    for index, (key, label) in enumerate(zip(token_keys, labels)):
        if index in link_indices:
            continue
        count = sum(1 for char in key if char.isalnum())
        total += count
        if label is None:
            unlabelled += count
    return round(unlabelled / total, 3) if total else 0.0


def _get_token_key(model_data: LayoutModelData) -> str:
    token = model_data.layout_token
    return _get_key(token.text) if token is not None else ''


def _get_reference_instances(
    model_data_list: Sequence[LayoutModelData],
    annotated: JatsAnnotatedLayoutDocument
) -> List[int]:
    instances: List[int] = []
    for model_data in model_data_list:
        token = model_data.layout_token
        if token is None or annotated.get_token_field(token) != JatsFieldNames.REFERENCE:
            continue
        instance_id = annotated.get_token_instance(token)
        if instance_id and instance_id not in instances:
            instances.append(instance_id)
    return instances


def _get_value_issues(
    model_data_list: Sequence[LayoutModelData],
    text_by_sub_field: Mapping[str, str],
    surnames: Sequence[str],
) -> List[str]:
    labels = [_get_base_label(model_data) for model_data in model_data_list]
    token_keys = [_get_token_key(model_data) for model_data in model_data_list]
    issues: List[str] = []
    for sub_field_name in CHECKED_LABEL_SUB_FIELDS:
        value = text_by_sub_field.get(sub_field_name)
        occurrences = list(iter_occurrences(token_keys, value)) if value else []
        label = CITATION_LABEL_BY_SUB_FIELD[sub_field_name]
        if occurrences and not any(
            all(labels[index] == label for index in occurrence)
            for occurrence in occurrences
        ):
            issues.append(f'{_NAME_BY_SUB_FIELD[sub_field_name]} {value!r} not labelled')
    text_values = [('name', surname) for surname in surnames] + [
        (_NAME_BY_SUB_FIELD[sub_field_name], text_by_sub_field[sub_field_name])
        for sub_field_name in CHECKED_TEXT_SUB_FIELDS
        if text_by_sub_field.get(sub_field_name)
    ]
    for name, value in text_values:
        occurrences = list(iter_occurrences(token_keys, value))
        if (
            any(all(labels[index] is None for index in occurrence) for occurrence in occurrences)
            and not any(
                all(labels[index] is not None for index in occurrence)
                for occurrence in occurrences
            )
        ):
            issue = f'{name} {value!r} not labelled'
            if issue not in issues:
                issues.append(issue)
    return issues


def get_reference_confidences(  # pylint: disable=too-many-arguments
    model_data_list_list: Sequence[Sequence[LayoutModelData]],
    annotated: JatsAnnotatedLayoutDocument,
    reference_sub_field_texts: Sequence[Mapping[str, str]],
    reference_surnames: Sequence[Sequence[str]],
    link_texts: Sequence[str] = (),
) -> List[ReferenceConfidence]:
    """Per training sequence, what speaks against it and how much of its text no label holds."""
    instances_list = [
        _get_reference_instances(model_data_list, annotated)
        for model_data_list in model_data_list_list
    ]
    sequence_count_by_instance: Dict[int, int] = {}
    for instances in instances_list:
        for instance_id in instances:
            sequence_count_by_instance[instance_id] = (
                sequence_count_by_instance.get(instance_id, 0) + 1
            )
    confidences: List[ReferenceConfidence] = []
    for model_data_list, instances in zip(model_data_list_list, instances_list):
        issues: List[str] = []
        known = [
            instance_id for instance_id in instances
            if instance_id <= len(reference_sub_field_texts)
        ]
        if not known:
            issues.append('no JATS reference')
        elif len(known) > 1:
            issues.append('holds more than one JATS reference')
        elif sequence_count_by_instance[known[0]] > 1:
            issues.append('shares its JATS reference with another reference')
        if has_numbers_apart(model_data_list):
            issues.append('a number sits unlabelled between volume, issue and pages')
        unlabelled_share = get_unlabelled_share(model_data_list, link_texts)
        if unlabelled_share > MAX_UNLABELLED_SHARE:
            issues.append(f'{unlabelled_share:.0%} of its text unlabelled')
        if len(known) == 1:
            issues.extend(_get_value_issues(
                model_data_list,
                reference_sub_field_texts[known[0] - 1],
                reference_surnames[known[0] - 1] if known[0] <= len(reference_surnames) else (),
            ))
        confidences.append(ReferenceConfidence(tuple(issues), unlabelled_share))
    return confidences
