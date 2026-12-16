"""Whether each citation in the body links to the reference it cites.

A link is a citation and the gold reference it names. A predicted reference stands for
the gold reference it is paired with by text, one to one, so the field scores the link
and not how the reference was extracted. Links are compared as a multiset per document:
neither the citation's text nor the order of the citations is compared.
"""
from __future__ import annotations

from collections import Counter
from io import BytesIO
from typing import Dict, Hashable, List, Sequence, Tuple

from lxml import etree

from sciencebeam_judge.parsing.xml import parse_ignore_namespace

from benchmarks.affiliation_linking import LINKED_SCORING_TYPE, TEI_ROOT_TAG
from benchmarks.paired_scoring import pair_one_to_one
from benchmarks.reference_xpath import jats_ref_raw_text, tei_ref_raw_text

CITATION_LINKED_FIELD = "citation_linked"

XML_ID = "{http://www.w3.org/XML/1998/namespace}id"

# The reference texts of a document, and the index of the reference each link names.
T_DocumentLinks = Tuple[List[str], List[int]]


def _linked_indices(
    citations: Sequence[etree.ElementBase],
    attribute: str,
    index_by_id: Dict[str, int],
) -> List[int]:
    return [
        index_by_id[identifier.lstrip("#")]
        for citation in citations
        for identifier in (citation.get(attribute) or "").split()
        if identifier.lstrip("#") in index_by_id
    ]


def _jats_links(root: etree.ElementBase) -> T_DocumentLinks:
    refs = root.xpath("back//ref")
    index_by_id = {ref.get("id"): index for index, ref in enumerate(refs) if ref.get("id")}
    return (
        [jats_ref_raw_text(ref) for ref in refs],
        _linked_indices(
            root.xpath('(body | floats-group)//xref[@ref-type="bibr"]'), "rid", index_by_id
        ),
    )


def _tei_links(root: etree.ElementBase) -> T_DocumentLinks:
    refs = root.xpath("text/back//biblStruct")
    index_by_id = {
        ref.get(XML_ID): index for index, ref in enumerate(refs) if ref.get(XML_ID)
    }
    return (
        [tei_ref_raw_text(ref) for ref in refs],
        _linked_indices(
            root.xpath('text/body//ref[@type="bibr"]'), "target", index_by_id
        ),
    )


def extract_citation_links(xml: bytes) -> T_DocumentLinks:
    """The document's reference texts and its body citation links, from TEI or JATS."""
    root = parse_ignore_namespace(BytesIO(xml))
    if root.tag == TEI_ROOT_TAG:  # pylint: disable=no-member
        return _tei_links(root)
    return _jats_links(root)


def count_citation_links(
    gold: T_DocumentLinks,
    predicted: T_DocumentLinks,
) -> Dict[str, int]:
    """True positives, false positives and false negatives over one document's links.
    A document whose gold links nothing counts nothing."""
    gold_texts, gold_links = gold
    predicted_texts, predicted_links = predicted
    if not gold_links:
        return {"true_positive": 0, "false_positive": 0, "false_negative": 0}
    pairing = pair_one_to_one(gold_texts, predicted_texts) if predicted_links else {}
    gold_by_predicted = {
        predicted_index: gold_index for gold_index, predicted_index in pairing.items()
    }
    gold_counts = Counter(gold_links)
    predicted_counts: Counter[Hashable] = Counter(
        gold_by_predicted.get(index, ("unpaired", index)) for index in predicted_links
    )
    matched = sum(min(count, predicted_counts[key]) for key, count in gold_counts.items())
    return {
        "true_positive": matched,
        "false_positive": len(predicted_links) - matched,
        "false_negative": len(gold_links) - matched,
    }


def score_citation_links(
    gold_xml: bytes,
    predicted_xml: bytes,
    measures: Sequence[str],
) -> List[dict]:
    """One document's score per method, shaped like the judge's own field scores."""
    gold = extract_citation_links(gold_xml)
    predicted = extract_citation_links(predicted_xml)
    counts = count_citation_links(gold, predicted)
    match_score = {
        **counts,
        "true_negative": 0,
        "expected_something": bool(gold[1]),
        "actual_something": bool(predicted[1]),
        "expected_count": len(gold[1]),
        "predicted_count": len(predicted[1]),
    }
    return [
        {
            "field_name": CITATION_LINKED_FIELD,
            "scoring_type": LINKED_SCORING_TYPE,
            "scoring_method": method,
            "match_score": match_score,
        }
        for method in measures
    ]
