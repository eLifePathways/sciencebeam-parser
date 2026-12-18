"""Whether each citation in the body links to the reference it cites.

A link is a citation and the gold reference it names. A predicted reference stands for
the gold reference it is paired with by text, one to one, so the field scores the link
and not how the reference was extracted. Links are compared as a multiset per document:
neither the citation's text nor the order of the citations is compared. A link to a
reference inside a range the gold links by its endpoints, such as `4` in `3-5`, is
neither right nor wrong.
"""
from __future__ import annotations

from collections import Counter
from io import BytesIO
import re
from typing import Dict, Hashable, List, NamedTuple, Sequence

from lxml import etree

from sciencebeam_judge.parsing.xml import parse_ignore_namespace

from benchmarks.affiliation_linking import LINKED_SCORING_TYPE, TEI_ROOT_TAG
from benchmarks.paired_scoring import pair_one_to_one
from benchmarks.reference_xpath import jats_ref_raw_text, tei_ref_raw_text

CITATION_LINK_COUNTS_FIELD = "citation_link_counts"

XML_ID = "{http://www.w3.org/XML/1998/namespace}id"

DASH_PATTERN = re.compile(r"\s*[-\u2010-\u2015\u2212]\s*")


class DocumentLinks(NamedTuple):
    """A document's reference texts, the index of the reference each link names, and
    the indices of the references inside a range the document links by its endpoints."""
    texts: List[str]
    links: List[int]
    range_interior: List[int]


def _texts_between(
    root: etree.ElementBase, citations: Sequence[etree.ElementBase]
) -> List[str]:
    """The text between each citation and the next, in document order."""
    citation_set = set(citations)
    texts: List[str] = []
    text = ""
    inside = 0
    for event, element in etree.iterwalk(root, events=("start", "end")):
        if element in citation_set:
            if event == "start":
                if inside == 0:
                    texts.append(text)
                inside += 1
            else:
                inside -= 1
                text = element.tail or ""
            continue
        if inside:
            continue
        text += (element.text or "") if event == "start" else (element.tail or "")
    return texts[1:]


def _range_interior(
    root: etree.ElementBase,
    citations: Sequence[etree.ElementBase],
    attribute: str,
    index_by_id: Dict[str, int],
) -> List[int]:
    interior: List[int] = []
    pairs = zip(citations, citations[1:], _texts_between(root, citations))
    for first, last, between in pairs:
        if not DASH_PATTERN.fullmatch(between):
            continue
        start = index_by_id.get((first.get(attribute) or "").lstrip("#"))
        end = index_by_id.get((last.get(attribute) or "").lstrip("#"))
        if start is not None and end is not None and start < end:
            interior.extend(range(start + 1, end))
    return interior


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


def _jats_links(root: etree.ElementBase) -> DocumentLinks:
    refs = root.xpath("back//ref")
    index_by_id = {ref.get("id"): index for index, ref in enumerate(refs) if ref.get("id")}
    citations = root.xpath('(body | floats-group)//xref[@ref-type="bibr"]')
    return DocumentLinks(
        [jats_ref_raw_text(ref) for ref in refs],
        _linked_indices(citations, "rid", index_by_id),
        _range_interior(root, citations, "rid", index_by_id),
    )


def _tei_links(root: etree.ElementBase) -> DocumentLinks:
    refs = root.xpath("text/back//biblStruct")
    index_by_id = {
        ref.get(XML_ID): index for index, ref in enumerate(refs) if ref.get(XML_ID)
    }
    citations = root.xpath('text/body//ref[@type="bibr"]')
    return DocumentLinks(
        [tei_ref_raw_text(ref) for ref in refs],
        _linked_indices(citations, "target", index_by_id),
        _range_interior(root, citations, "target", index_by_id),
    )


def extract_citation_links(xml: bytes) -> DocumentLinks:
    """The document's reference texts and its body citation links, from TEI or JATS."""
    root = parse_ignore_namespace(BytesIO(xml))
    if root.tag == TEI_ROOT_TAG:  # pylint: disable=no-member
        return _tei_links(root)
    return _jats_links(root)


def count_citation_links(
    gold: DocumentLinks,
    predicted: DocumentLinks,
) -> Dict[str, int]:
    """True positives, false positives and false negatives over one document's links.
    A document whose gold links nothing counts nothing."""
    gold_texts, gold_links, gold_range_interior = gold
    predicted_texts, predicted_links, _ = predicted
    if not gold_links:
        return {"true_positive": 0, "false_positive": 0, "false_negative": 0}
    pairing = pair_one_to_one(gold_texts, predicted_texts) if predicted_links else {}
    gold_by_predicted = {
        predicted_index: gold_index for gold_index, predicted_index in pairing.items()
    }
    gold_counts: Counter[Hashable] = Counter(gold_links)
    predicted_counts: Counter[Hashable] = Counter(
        gold_by_predicted.get(index, ("unpaired", index)) for index in predicted_links
    )
    matched = sum(min(count, predicted_counts[key]) for key, count in gold_counts.items())
    interior_counts: Counter[Hashable] = Counter(gold_range_interior)
    wrong = sum(
        max(0, count - gold_counts[key] - interior_counts[key])
        for key, count in predicted_counts.items()
    )
    return {
        "true_positive": matched,
        "false_positive": wrong,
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
        "expected_something": bool(gold.links),
        "actual_something": bool(predicted.links),
        "expected_count": len(gold.links),
        "predicted_count": len(predicted.links),
    }
    return [
        {
            "field_name": CITATION_LINK_COUNTS_FIELD,
            "scoring_type": LINKED_SCORING_TYPE,
            "scoring_method": method,
            "match_score": match_score,
        }
        for method in measures
    ]
