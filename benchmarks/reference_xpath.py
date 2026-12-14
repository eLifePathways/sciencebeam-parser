"""A reference as one string, the form a parser can see on the page.

Registered by `benchmarks.judge_setup`.
"""
from __future__ import annotations

from typing import List, Optional

from lxml import etree as ET

from sciencebeam_judge.utils.xml import (
    get_normalized_text_content,
    normalized_whitespace,
    remove_whitespace_before_punct,
)

from benchmarks.affiliation_xpath import without_labels

MIXED_CITATION = ".//mixed-citation"
RAW_REFERENCE = 'note[@type="raw_reference"]'


def jats_ref_raw_text(ref: ET.ElementBase) -> str:
    """The reference's `mixed-citation` where it has one, otherwise its own text, without
    its label."""
    mixed_citation = ref.find(MIXED_CITATION)
    node = mixed_citation if mixed_citation is not None else ref
    return get_normalized_text_content(without_labels(node))


def fn_jats_ref_raw_text(_, nodes: List[ET.ElementBase]) -> List[str]:
    return [jats_ref_raw_text(node) for node in nodes]


def tei_note_text(note: ET.ElementBase) -> str:
    """The note's text as set: an element's edge inside it is not a word break."""
    return remove_whitespace_before_punct(normalized_whitespace("".join(note.itertext())).strip())


def fn_tei_note_text(_, nodes: List[ET.ElementBase]) -> List[str]:
    return [tei_note_text(node) for node in nodes]


def tei_ref_raw_text(bibl_struct: ET.ElementBase) -> str:
    """The reference's `raw_reference` note where it has one, otherwise its own text."""
    raw_reference = bibl_struct.find(RAW_REFERENCE)
    if raw_reference is not None:
        return tei_note_text(raw_reference)
    return get_normalized_text_content(bibl_struct)


def fn_tei_ref_raw_text(_, nodes: List[ET.ElementBase]) -> List[str]:
    return [tei_ref_raw_text(node) for node in nodes]


BOOK_TITLE = 'monogr/title[@level="m"][not(@type="main")]'
JOURNAL_TITLE = 'monogr/title[@level="j"]'


def tei_ref_publication_type(bibl_struct: ET.ElementBase) -> str:
    """The `publication-type` the service's JATS gives the reference: `book` only for a
    book title, not for a lone title."""
    if bibl_struct.xpath(BOOK_TITLE) and not bibl_struct.xpath(JOURNAL_TITLE):
        return "book"
    return "journal"


def fn_tei_ref_publication_type(_, nodes: List[ET.ElementBase]) -> List[str]:
    return [tei_ref_publication_type(node) for node in nodes]


def _text_of(match) -> str:
    if isinstance(match, str):
        return normalized_whitespace(match).strip()
    return get_normalized_text_content(match)


def ref_first_text(ref: ET.ElementBase, expression: str) -> str:
    """The first match in the reference's `mixed-citation`, or in the whole reference where
    that has none."""
    mixed_citation = ref.find(MIXED_CITATION)
    for node in ([mixed_citation] if mixed_citation is not None else []) + [ref]:
        matches = node.xpath(expression)
        if isinstance(matches, str):
            matches = [matches] if matches else []
        if matches:
            return _text_of(matches[0])
    return ""


def fn_ref_first_text(_, nodes: List[ET.ElementBase], expression: str) -> List[str]:
    return [ref_first_text(node, expression) for node in nodes]


def register_reference_functions(ns: Optional[ET.FunctionNamespace] = None) -> None:
    if ns is None:
        ns = ET.FunctionNamespace(None)
    ns["jats-ref-raw-text"] = fn_jats_ref_raw_text
    ns["tei-ref-raw-text"] = fn_tei_ref_raw_text
    ns["tei-note-text"] = fn_tei_note_text
    ns["ref-first-text"] = fn_ref_first_text
    ns["tei-ref-publication-type"] = fn_tei_ref_publication_type
