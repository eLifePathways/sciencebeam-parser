"""What a corpus or a field is called when someone outside the project reads it.

The identifiers are what `eval.yml` declares and the predictions store files things
under, so they stay as they are everywhere a name has to be matched. A chart is read
rather than matched, and `scielo_preprints-jats` says less there than SciELO Preprints
does.
"""
from __future__ import annotations

from typing import Dict

CORPUS_LABELS: Dict[str, str] = {
    "biorxiv": "bioRxiv",
    "ore": "ORE",
    "pkp": "PKP",
    "plos-manuscripts": "PLOS",
    "scielo_br": "SciELO Brazil",
    "scielo_mx": "SciELO Mexico",
    "scielo_preprints-jats": "SciELO Preprints",
}


def corpus_label(corpus: str) -> str:
    """The identifier itself where nothing friendlier is known, so a corpus added to
    `eval.yml` charts under its own name rather than failing."""
    return CORPUS_LABELS.get(corpus, corpus)


FIELD_LABELS: Dict[str, str] = {
    "title": "Title",
    "title_any_case": "Title (any case)",
    "title_any_language": "Title (any language)",
    "title_all_languages": "Title (all languages)",
    "title_language": "Title language",
    "language": "Language",
    "abstract": "Abstract",
    "abstract_anywhere": "Abstract (anywhere)",
    "abstract_any_language": "Abstract (any language)",
    "abstract_all_languages": "Abstract (all languages)",
    "abstract_all": "Abstract (all abstracts)",
    "abstract_legacy": "Abstract (legacy)",
    "abstract_language": "Abstract language",
    "author_full_names": "Authors",
    "affiliation_text": "Affiliations",
    "affiliation_linked": "Affiliations (linked)",
    "keywords": "Keywords",
    "body_section_titles": "Section titles",
    "figure_labels": "Figure labels",
    "figure_captions": "Figure captions",
    "figure_label_captions": "Figure labels and captions",
    "acknowledgement": "Acknowledgement",
    "first_reference_text": "First reference",
    "reference_count": "Reference count",
    "reference_count_exact": "Reference count (documents agreeing)",
    "reference_text": "Reference text (any order)",
    "reference_title": "Reference titles",
    "reference_title_any_order": "Reference titles (any order)",
    "reference_doi": "Reference DOIs",
    "reference_fpage": "Reference first pages",
    "reference_lpage": "Reference last pages",
    "reference_volume": "Reference volumes",
    "reference_issue": "Reference issues",
    "reference_year": "Reference years",
    "reference_pmid": "Reference PMIDs",
    "reference_type": "Reference types",
    "citation_link_counts": "Citations (link counts)",
}


def field_label(field: str) -> str:
    """As for a corpus: the identifier where nothing friendlier is known."""
    return FIELD_LABELS.get(field, field)


# What each scoring method does, rather than what the library calls it. The difference
# that matters between `levenshtein` and `edit_sim` is not the measure -- both run the
# same normalised edit distance -- but what is done with it: `levenshtein` counts a value
# as matched or not at a threshold of 0.8, while `edit_sim` scores the similarity itself,
# so a near miss earns partial credit under one and nothing under the other. `edit_sim`
# additionally strips punctuation and whitespace from both sides first.
METHOD_LABELS: Dict[str, str] = {
    "exact": "exact match",
    "soft": "exact match, punctuation ignored",
    "levenshtein": "matched at 80% edit similarity",
    "ratcliff_obershelp": "matched at 95% Ratcliff-Obershelp similarity",
    "edit_sim": "edit similarity scored in full, punctuation ignored",
    "token_set_edit_sim": "edit similarity over the distinct words, order ignored",
}


def method_label(method: str) -> str:
    """As for a corpus or a field: the identifier where nothing friendlier is known."""
    return METHOD_LABELS.get(method, method)
