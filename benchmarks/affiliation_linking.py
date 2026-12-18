"""Whether each affiliation is linked to the author it belongs to.

Authors are paired one to one on their full name, word order, case and accents aside, and
only where the names share a word. A
predicted affiliation is taken as an attempt at the gold affiliation of the document it is
most like, and a link is right where that gold affiliation is linked to the gold author
paired with the predicted one. How well the text was extracted is `affiliation_text`'s
business, not this field's.

Only an author whose gold link is explicit is scored: an `xref` to the affiliation, or an
`aff` nested in the `contrib`. A gold that encodes the link by position alone says nothing
a parser could be held to.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from io import BytesIO
from typing import Dict, List, Optional, Sequence, Set

import numpy as np
from lxml import etree
from scipy.optimize import linear_sum_assignment

from sciencebeam_judge.parsing.xml import parse_ignore_namespace
from sciencebeam_judge.parsing.xpath.jats_xpath_functions import (
    fn_jats_authors,
    fn_jats_full_name,
)
from sciencebeam_judge.parsing.xpath.tei_xpath_functions import (
    fn_tei_authors,
    fn_tei_full_name,
)
from sciencebeam_judge.utils.xml import get_normalized_text_content

from sciencebeam_parser.training.jats.text_normalizer import normalize_for_alignment

from benchmarks.affiliation_xpath import jats_aff_raw_text, tei_aff_raw_text
from benchmarks.token_set_scoring import TOKEN_SET_EDIT_SIM_SCORING_METHOD

AFFILIATION_LINKED_FIELD = "affiliation_linked"
# Not one of the judge's scoring types: the field is not a value or a list of them.
LINKED_SCORING_TYPE = "linked"
LINKED_SCORING_METHOD = "exact"

# Low enough to take an affiliation the gold rebuilt from a database, translated or cut
# down to its institution; high enough to leave out text that is no affiliation at all.
LINK_SIMILARITY_THRESHOLD = 0.3

TEI_ROOT_TAG = "TEI"

_token_set_similarity = TOKEN_SET_EDIT_SIM_SCORING_METHOD.wrap_with_preprocessing(
    TOKEN_SET_EDIT_SIM_SCORING_METHOD.scoring_fn
)


def _comparable(text: str) -> str:
    """Case, accents and ligatures ignored, as a PDF spells them apart from the deposit."""
    return normalize_for_alignment(text)


def _affiliation_similarity(gold: str, predicted: str) -> float:
    return _token_set_similarity(_comparable(gold), _comparable(predicted))


@dataclass
class AuthorAffiliations:
    """`name` is empty for a collaboration and for an entry that is not an author."""
    name: str
    affiliations: List[str] = field(default_factory=list)


def _first(values: Sequence[str]) -> str:
    return (values[0] if values else "") or ""


def _jats_affiliation_nodes(
    contrib: etree.ElementBase,
    aff_by_id: Dict[str, etree.ElementBase],
) -> List[etree.ElementBase]:
    rids = [
        rid
        for value in contrib.xpath('xref[@ref-type="aff"]/@rid')
        for rid in value.split()
    ]
    if not rids:
        return contrib.xpath(".//aff")
    return [aff_by_id[rid] for rid in dict.fromkeys(rids) if rid in aff_by_id]


def _jats_authors(root: etree.ElementBase) -> List[AuthorAffiliations]:
    aff_by_id = {aff.get("id"): aff for aff in root.xpath("front//aff[@id]")}
    return [
        AuthorAffiliations(
            name=_first(fn_jats_full_name(None, [contrib])),
            affiliations=[
                text
                for text in (
                    jats_aff_raw_text(aff) for aff in _jats_affiliation_nodes(contrib, aff_by_id)
                )
                if text
            ],
        )
        for contrib in fn_jats_authors(None, [root])
    ]


def _jats_front_affiliations(root: etree.ElementBase) -> List[str]:
    return [jats_aff_raw_text(aff) for aff in root.xpath("front//aff")]


def _tei_affiliation_text(affiliation: etree.ElementBase) -> str:
    """The raw string where the parser was asked for it, otherwise its parsed fields."""
    return tei_aff_raw_text(affiliation) or " ".join(
        get_normalized_text_content(node) for node in affiliation.xpath("orgName | address/*")
    )


def _tei_authors(root: etree.ElementBase) -> List[AuthorAffiliations]:
    return [
        AuthorAffiliations(
            name=_first(fn_tei_full_name(None, [author])),
            affiliations=[
                text
                for text in (
                    _tei_affiliation_text(affiliation)
                    for affiliation in author.xpath("affiliation")
                    # GROBID writes a collaboration as the affiliation of its members.
                    if not affiliation.xpath('orgName[@type="collaboration"]')
                )
                if text
            ],
        )
        for author in fn_tei_authors(None, [root])
    ]


def _parse(xml: bytes) -> etree.ElementBase:
    return parse_ignore_namespace(BytesIO(xml))


def _is_tei(root: etree.ElementBase) -> bool:
    return root.tag == TEI_ROOT_TAG


def extract_author_affiliations(xml: bytes) -> List[AuthorAffiliations]:
    """The authors `author_full_names` takes, from TEI or JATS, each with its affiliations."""
    root = _parse(xml)
    return _tei_authors(root) if _is_tei(root) else _jats_authors(root)


def extract_affiliations(xml: bytes) -> List[str]:
    """Every affiliation of the document, linked to an author or not."""
    root = _parse(xml)
    if _is_tei(root):
        texts = [text for author in _tei_authors(root) for text in author.affiliations]
    else:
        texts = [
            text for author in _jats_authors(root) for text in author.affiliations
        ] + _jats_front_affiliations(root)
    return [text for text in dict.fromkeys(texts) if text]


def _words_and_numbers(text: str) -> List[str]:
    return re.findall(r"[^\W_]+", _comparable(text))


def _words(text: str) -> Set[str]:
    return set(re.findall(r"[^\W\d_]+", _comparable(text)))


def _numbers(text: str) -> Set[str]:
    return set(re.findall(r"\d+", text))


def _name_similarity(gold: str, predicted: str) -> float:
    if not _words(gold) & _words(predicted):
        return 0.0
    return _token_set_similarity(_comparable(gold), _comparable(predicted))


def pair_authors(gold_names: Sequence[str], predicted_names: Sequence[str]) -> Dict[int, int]:
    """Each gold author's predicted partner, maximising the total name similarity."""
    if not gold_names or not predicted_names:
        return {}
    similarities = np.array(
        [[_name_similarity(gold, predicted) for predicted in predicted_names]
         for gold in gold_names],
        dtype=float,
    )
    rows, cols = linear_sum_assignment(similarities, maximize=True)
    return {
        int(row): int(col) for row, col in zip(rows, cols) if similarities[row, col] > 0
    }


def _is_like(gold: str, predicted: str) -> bool:
    return _affiliation_similarity(gold, predicted) >= LINK_SIMILARITY_THRESHOLD


def attempted_affiliation(
    predicted: str,
    gold_affiliations: Sequence[str],
    own_gold_affiliations: Sequence[str] = (),
) -> Optional[str]:
    """The gold affiliation a predicted one is an attempt at, if any: one with the same
    words and numbers, the author's own first; else the author's own most like it of those
    holding all its words and numbers; else the one of the document it is most like, the
    author's own where it ties."""
    tokens = _words_and_numbers(predicted)
    same = [
        gold for gold in [*own_gold_affiliations, *gold_affiliations]
        if tokens and _words_and_numbers(gold) == tokens
    ]
    if same:
        return min(
            same, key=lambda gold: (gold not in own_gold_affiliations, gold != predicted)
        )
    within_own = [
        gold for gold in sorted(own_gold_affiliations)
        if _words(predicted) <= _words(gold)
        and _numbers(predicted) <= _numbers(gold)
        and _is_like(gold, predicted)
    ]
    if within_own:
        return max(within_own, key=lambda gold: _affiliation_similarity(gold, predicted))
    return max(
        (gold for gold in gold_affiliations if _is_like(gold, predicted)),
        key=lambda gold: (
            _affiliation_similarity(gold, predicted), gold in own_gold_affiliations
        ),
        default=None,
    )


def count_right_links(
    gold: Sequence[str],
    predicted: Sequence[str],
    gold_affiliations: Sequence[str],
) -> int:
    """How many of one author's gold affiliations one of its predicted affiliations is an
    attempt at, each predicted affiliation matching one gold affiliation at most."""
    attempted: Counter[str] = Counter(
        attempt
        for attempt in (
            attempted_affiliation(text, gold_affiliations, gold) for text in predicted
        )
        if attempt is not None
    )
    return (Counter(gold) & attempted).total()


def count_links(
    gold_authors: Sequence[AuthorAffiliations],
    predicted_authors: Sequence[AuthorAffiliations],
    gold_affiliations: Optional[Sequence[str]] = None,
) -> Dict[str, int]:
    """Right, wrong and missed links of one document. A document whose gold links no
    author explicitly has nothing to score, in either direction."""
    gold = [author for author in gold_authors if author.name]
    predicted = [author for author in predicted_authors if author.name]
    counts = {"expected_count": 0, "predicted_count": 0, "true_positive": 0}
    if not any(author.affiliations for author in gold):
        return counts
    if gold_affiliations is None:
        gold_affiliations = list(dict.fromkeys(
            text for author in gold for text in author.affiliations
        ))
    pairing = pair_authors(
        [author.name for author in gold], [author.name for author in predicted]
    )
    for gold_index, gold_author in enumerate(gold):
        if not gold_author.affiliations:
            continue
        partner = pairing.get(gold_index)
        predicted_affiliations = (
            predicted[partner].affiliations if partner is not None else []
        )
        counts["expected_count"] += len(gold_author.affiliations)
        counts["predicted_count"] += len(predicted_affiliations)
        counts["true_positive"] += count_right_links(
            gold_author.affiliations, predicted_affiliations, gold_affiliations
        )
    paired = set(pairing.values())
    counts["predicted_count"] += sum(
        len(author.affiliations)
        for index, author in enumerate(predicted)
        if index not in paired
    )
    return counts


def score_linked_affiliations(gold_xml: bytes, predicted_xml: bytes) -> List[dict]:
    """One document's score, shaped like the judge's own field scores."""
    counts = count_links(
        extract_author_affiliations(gold_xml),
        extract_author_affiliations(predicted_xml),
        extract_affiliations(gold_xml),
    )
    true_positive = counts["true_positive"]
    return [{
        "field_name": AFFILIATION_LINKED_FIELD,
        "scoring_type": LINKED_SCORING_TYPE,
        "scoring_method": LINKED_SCORING_METHOD,
        "match_score": {
            "expected_count": counts["expected_count"],
            "predicted_count": counts["predicted_count"],
            "expected_something": counts["expected_count"] > 0,
            "actual_something": counts["predicted_count"] > 0,
            "true_positive": true_positive,
            "false_positive": counts["predicted_count"] - true_positive,
            "false_negative": counts["expected_count"] - true_positive,
            "true_negative": 0,
        },
    }]
