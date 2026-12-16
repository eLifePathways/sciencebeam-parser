from typing import Dict

from sciencebeam_parser.models.citation.labels import IDENTIFIER_LABEL


class JatsFieldNames:
    TITLE = 'title'
    ABSTRACT = 'abstract'
    KEYWORDS_TITLE = 'keywords_title'
    KEYWORDS = 'keywords'
    MANUSCRIPT_TYPE = 'manuscript_type'
    AUTHOR = 'author'
    AUTHOR_AFF = 'author_aff'
    AUTHOR_NOTES = 'author_notes'
    # What a correspondence block says beyond the name and the email: where to
    # write to, and the telephone number to ring.  A deposit holding that as
    # prose declares none of them, so they are read from the elements a
    # correction supplies.
    # The block itself, which is what says where its values are printed.
    CORRESPONDENCE = 'correspondence'
    CORRESP_AFF = 'corresp_aff'
    CORRESP_ADDRESS = 'corresp_address'
    CORRESP_PHONE = 'corresp_phone'
    # The number an affiliation declares, which a preprint server prints under
    # each author rather than only beside the one to write to.
    PHONE = 'phone'
    # Who reviewed the article, and where they work, which an open review
    # platform names in the panel it sets beside the front matter.
    REVIEWER = 'reviewer'
    REVIEWER_AFF = 'reviewer_aff'
    ARTICLE_NOTES = 'article_notes'
    FUNDING = 'funding'
    COPYRIGHT = 'copyright'
    SUB_ARTICLE = 'sub_article'
    BODY_SECTION_TITLE = 'body_section_title'
    BODY_SECTION_PARAGRAPH = 'body_section_paragraph'
    BODY_FIGURE = 'body_figure'
    BODY_TABLE = 'body_table'
    FLOAT_FIGURE = 'float_figure'
    FLOAT_TABLE = 'float_table'
    BACK_SECTION_TITLE = 'back_section_title'
    BACK_SECTION_PARAGRAPH = 'back_section_paragraph'
    AVAILABILITY_SECTION_TITLE = 'availability_section_title'
    AVAILABILITY_SECTION_PARAGRAPH = 'availability_section_paragraph'
    FUNDING_SECTION_TITLE = 'funding_section_title'
    FUNDING_SECTION_PARAGRAPH = 'funding_section_paragraph'
    BACK_FOOTNOTE = 'back_footnote'
    CONFLICT_SECTION_TITLE = 'conflict_section_title'
    CONFLICT_SECTION_PARAGRAPH = 'conflict_section_paragraph'
    CONTRIBUTION_SECTION_TITLE = 'contribution_section_title'
    CONTRIBUTION_SECTION_PARAGRAPH = 'contribution_section_paragraph'
    # The same two declarations, filed as a footnote rather than a section, which
    # is how a publisher says it prints them with the front matter rather than
    # after the body.
    CONFLICT_NOTE = 'conflict_note'
    CONTRIBUTION_NOTE = 'contribution_note'
    ACK_SECTION_TITLE = 'acknowledgment_section_title'
    ACK_SECTION_PARAGRAPH = 'acknowledgment_section_paragraph'
    APPENDIX_GROUP_TITLE = 'appendix_group_title'
    APPENDIX = 'appendix'
    REFERENCE_LIST_TITLE = 'reference_list_title'
    REFERENCE = 'reference'
    PAGE_NO = 'page_no'
    EMAIL = 'email'
    ORCID = 'orcid'
    DOI = 'doi'
    PUBLICATION_DATE = 'publication_date'
    HISTORY_DATE = 'history_date'
    SUBJECT_CLASSIFICATION = 'subject_classification'
    SELF_CITATION = 'self_citation'


class JatsSubFieldNames:
    # The heading an abstract is printed under, which is part of the block the
    # segmentation region holds and not part of the abstract itself.
    ABSTRACT_TITLE = 'abstract-title'
    AUTHOR_AFF_ADDR = 'author_aff_addr'
    AUTHOR_NAME = 'author-name'
    SELF_CITATION_SOURCE = 'self_citation-source'
    REFERENCE_AUTHOR = 'reference-author'
    REFERENCE_ARTICLE_TITLE = 'reference-article-title'
    REFERENCE_SOURCE = 'reference-source'
    REFERENCE_BOOK_TITLE = 'reference-book-title'
    REFERENCE_REPOSITORY = 'reference-repository'
    REFERENCE_COLLABORATION = 'reference-collaboration'
    REFERENCE_ORGANISATION = 'reference-organisation'
    REFERENCE_SERIES = 'reference-series'
    REFERENCE_YEAR = 'reference-year'
    REFERENCE_VOLUME = 'reference-volume'
    REFERENCE_ISSUE = 'reference-issue'
    REFERENCE_FPAGE = 'reference-fpage'
    REFERENCE_LPAGE = 'reference-lpage'
    REFERENCE_ELOCATION_ID = 'reference-elocation-id'
    REFERENCE_DOI = 'reference-doi'
    REFERENCE_PMID = 'reference-pmid'
    REFERENCE_PMCID = 'reference-pmcid'
    REFERENCE_ARXIV = 'reference-arxiv'
    REFERENCE_ISSN = 'reference-issn'
    REFERENCE_WEB = 'reference-web'
    REFERENCE_LABEL = 'reference-label'
    REFERENCE_PUBLISHER_NAME = 'reference-publisher-name'
    REFERENCE_PUBLISHER_LOC = 'reference-publisher-loc'
    AUTHOR_AFF_LABEL = 'author_aff-label'
    AUTHOR_AFF_INSTITUTION = 'author_aff-institution'
    AUTHOR_AFF_DEPARTMENT = 'author_aff-department'
    AUTHOR_AFF_CITY = 'author_aff-address-city'
    AUTHOR_AFF_POSTCODE = 'author_aff-address-postcode'
    AUTHOR_AFF_REGION = 'author_aff-address-state'
    AUTHOR_AFF_COUNTRY = 'author_aff-address-country'


# ── Segmentation label mapping (mirrors segmentation.conf [tags]) ─────────────
SEGMENTATION_LABEL_BY_FIELD: Dict[str, str] = {
    JatsFieldNames.TITLE:                  '<header>',
    JatsFieldNames.ABSTRACT:               '<header>',
    JatsFieldNames.KEYWORDS_TITLE:         '<header>',
    JatsFieldNames.KEYWORDS:               '<header>',
    JatsFieldNames.MANUSCRIPT_TYPE:        '<header>',
    JatsFieldNames.AUTHOR:                 '<header>',
    JatsFieldNames.AUTHOR_AFF:             '<header>',
    JatsFieldNames.AUTHOR_NOTES:           '<header>',
    JatsFieldNames.ARTICLE_NOTES:          '<header>',
    JatsFieldNames.FUNDING:               '<header>',
    JatsFieldNames.COPYRIGHT:             '<header>',
    JatsFieldNames.SUB_ARTICLE:           '<review>',
    JatsFieldNames.BODY_SECTION_TITLE:     '<body>',
    JatsFieldNames.BODY_SECTION_PARAGRAPH: '<body>',
    JatsFieldNames.BODY_FIGURE:            '<body>',
    JatsFieldNames.BODY_TABLE:             '<body>',
    # `<body>` wherever they print.  GROBID's own corpus labels a bare float
    # caption after the reference list `<body>` 902 times against `<annex>` 234,
    # and reserves `<annex>` for a named supplementary or appendix section, so a
    # corpus meant to mix with it has to agree.
    JatsFieldNames.FLOAT_FIGURE:           '<body>',
    JatsFieldNames.FLOAT_TABLE:            '<body>',
    JatsFieldNames.AVAILABILITY_SECTION_TITLE:     '<availability>',
    JatsFieldNames.AVAILABILITY_SECTION_PARAGRAPH: '<availability>',
    JatsFieldNames.FUNDING_SECTION_TITLE:          '<funding>',
    JatsFieldNames.FUNDING_SECTION_PARAGRAPH:      '<funding>',
    JatsFieldNames.BACK_FOOTNOTE:                  '<footnote>',
    JatsFieldNames.CONFLICT_SECTION_TITLE:         '<conflict>',
    JatsFieldNames.CONFLICT_SECTION_PARAGRAPH:     '<conflict>',
    JatsFieldNames.CONTRIBUTION_SECTION_TITLE:     '<contribution>',
    JatsFieldNames.CONTRIBUTION_SECTION_PARAGRAPH: '<contribution>',
    # A declaration printed with the front matter is part of it, as GROBID's own
    # corpora have it both ways: 113 of its header documents hold a conflict note
    # and 366 of its segmentation documents a `<div type="conflict">` region.
    JatsFieldNames.CONFLICT_NOTE:                  '<header>',
    JatsFieldNames.CONTRIBUTION_NOTE:              '<header>',
    JatsFieldNames.ACK_SECTION_TITLE:      '<acknowledgement>',
    JatsFieldNames.ACK_SECTION_PARAGRAPH:  '<acknowledgement>',
    JatsFieldNames.APPENDIX_GROUP_TITLE:   '<annex>',
    JatsFieldNames.APPENDIX:               '<annex>',
    JatsFieldNames.BACK_SECTION_TITLE:     '<annex>',
    JatsFieldNames.BACK_SECTION_PARAGRAPH: '<annex>',
    JatsFieldNames.REFERENCE_LIST_TITLE:   '<references>',
    JatsFieldNames.REFERENCE:              '<references>',
    JatsFieldNames.PAGE_NO:                '<page>',
    # An email and an ORCID print inside the author block, so a line carrying one
    # is front matter: it claims two contact lines on one document that read as
    # body without it, and an affiliation line on another that reads as a
    # page foot.
    JatsFieldNames.EMAIL:                  '<header>',
    JatsFieldNames.ORCID:                  '<header>',
    # The article's own identifier prints with the front matter, in the version
    # history and in the citation the renderer composes.
    JatsFieldNames.DOI:                    '<header>',
    JatsFieldNames.PUBLICATION_DATE:       '<header>',
    # A journal prints when it received and accepted the article with the
    # front matter, and GROBID's corpus holds such a line in `<front>` 349
    # times against two anywhere else.
    JatsFieldNames.HISTORY_DATE:           '<header>',
    # A subject classification is set with the keywords, which GROBID's
    # corpus holds in `<front>` four times out of four.
    JatsFieldNames.SUBJECT_CLASSIFICATION: '<header>',
    JatsFieldNames.SELF_CITATION:          '<header>',
    JatsFieldNames.REVIEWER:               '<header>',
    JatsFieldNames.REVIEWER_AFF:           '<header>',
    JatsFieldNames.CORRESPONDENCE:         '<header>',
    JatsFieldNames.CORRESP_AFF:            '<header>',
    JatsFieldNames.CORRESP_ADDRESS:        '<header>',
    JatsFieldNames.CORRESP_PHONE:          '<header>',
    JatsFieldNames.PHONE:                  '<header>',
}

# ── Header model label mapping ────────────────────────────────────────────────
HEADER_LABEL_BY_FIELD: Dict[str, str] = {
    JatsFieldNames.TITLE:            '<title>',
    JatsFieldNames.ABSTRACT:         '<abstract>',
    JatsFieldNames.KEYWORDS:         '<keyword>',
    JatsFieldNames.AUTHOR:           '<author>',
    JatsFieldNames.AUTHOR_AFF:       '<affiliation>',
    # `<note>` is not mapped to, and nothing should be: the TEI writes it as bare
    # text under `<front>`, exactly as it writes background, and the parser reads
    # text with no element of its own back as `O`.  A field mapped to it is
    # located, counted as marked, and taught as background.  GROBID writes a bare
    # `<note>` on 1 of its 835 documents, so there is nothing to agree with here
    # either -- a corresponding author's name, email and address take their own
    # labels there, and the words introducing them are `<other>`.
    JatsFieldNames.COPYRIGHT:        '<copyright>',
    JatsFieldNames.FUNDING:          '<funding>',
    # The same statement where the deposit files it as a section of its own
    # rather than as a funding group, which is how a preprint server that has
    # no funding group to file it in declares it.  The page prints it among
    # the front matter either way, as it prints the conflict and contribution
    # statements below.
    JatsFieldNames.FUNDING_SECTION_PARAGRAPH: '<funding>',
    JatsFieldNames.EMAIL:            '<email>',
    JatsFieldNames.ORCID:            '<pubnum>',
    # GROBID writes the article's identifier as `<idno>`, which is what
    # `<pubnum>` writes, on 387 of its 835 header documents, 326 of them a DOI.
    JatsFieldNames.DOI:              '<pubnum>',
    # The date the version was published, as the version history prints it.
    # GROBID writes a printed date as `<date>` on 403 of its 835 header
    # documents, in whatever form the page sets it.
    JatsFieldNames.PUBLICATION_DATE: '<date>',
    # How the article asks to be cited, which GROBID writes as `<reference>` on
    # 451 of its 835 header documents, the words introducing it left background.
    JatsFieldNames.SELF_CITATION:    '<reference>',
    # A statement's own heading is not part of it: GROBID opens none of its 115
    # conflict notes, 11 contribution notes or 878 abstracts with one, which is
    # why `keywords_title` is extracted for segmentation and left unmapped here.
    JatsFieldNames.CONFLICT_SECTION_PARAGRAPH:     '<conflict>',
    JatsFieldNames.CONTRIBUTION_SECTION_PARAGRAPH: '<contribution>',
    JatsFieldNames.CONFLICT_NOTE:                  '<conflict>',
    JatsFieldNames.CONTRIBUTION_NOTE:              '<contribution>',
    # What the article calls itself, which prints above the title.  GROBID writes
    # it as `<note type="doctype">` on 267 of its 835 header documents, "RESEARCH
    # ARTICLE" 88 times.
    JatsFieldNames.MANUSCRIPT_TYPE:  '<doctype>',
    # Who reviewed the article.  GROBID has no label of its own for one and
    # gives all three of its headers that name peer reviewers an `<editor>`,
    # which is reported upstream as a defect rather than followed here, so this
    # label is provisional and changes to whatever that settles on.
    JatsFieldNames.REVIEWER:         '<reviewer>',
    # Where they work, which takes the ordinary mark-up and not a label of its
    # own: "Some affiliation/address information related to the editor can
    # follow, they are encoded with the normal affiliation and address
    # mark-ups", and GROBID's corpus does the same beside a reviewer.  Only the
    # person's own label is in dispute.
    JatsFieldNames.REVIEWER_AFF:     '<affiliation>',
    # A correspondence block's institution, address and telephone number, which
    # GROBID labels on the documents whose background says "correspond": of the
    # 254 it has, 106 carry an `<address>`, 106 an `<affiliation>` and 43 a
    # `<phone>`.  The institution takes the ordinary affiliation mark-up, as a
    # reviewer's does.
    JatsFieldNames.CORRESP_AFF:      '<affiliation>',
    JatsFieldNames.CORRESP_ADDRESS:  '<address>',
    JatsFieldNames.CORRESP_PHONE:    '<phone>',
    JatsFieldNames.PHONE:            '<phone>',
}

# ── Fulltext model label mapping ──────────────────────────────────────────────
FULLTEXT_LABEL_BY_FIELD: Dict[str, str] = {
    JatsFieldNames.BODY_SECTION_TITLE:     '<section>',
    JatsFieldNames.BODY_SECTION_PARAGRAPH: '<paragraph>',
    JatsFieldNames.BODY_FIGURE:            '<figure>',
    JatsFieldNames.BODY_TABLE:             '<table>',
    JatsFieldNames.ACK_SECTION_TITLE:      '<section>',
    JatsFieldNames.ACK_SECTION_PARAGRAPH:  '<paragraph>',
    JatsFieldNames.BACK_SECTION_TITLE:     '<section>',
    JatsFieldNames.BACK_SECTION_PARAGRAPH: '<paragraph>',
}

# ── Citation model label mapping (keyed by sub-field name) ────────────────────
# Tokens whose sub_field_name matches get this label; all others → <note>.
CITATION_LABEL_BY_SUB_FIELD: Dict[str, str] = {
    JatsSubFieldNames.REFERENCE_AUTHOR:          '<author>',
    JatsSubFieldNames.REFERENCE_ARTICLE_TITLE:   '<title>',
    JatsSubFieldNames.REFERENCE_SOURCE:          '<journal>',
    JatsSubFieldNames.REFERENCE_BOOK_TITLE:      '<booktitle>',
    JatsSubFieldNames.REFERENCE_REPOSITORY:      '<publisher>',
    JatsSubFieldNames.REFERENCE_COLLABORATION:   '<collaboration>',
    JatsSubFieldNames.REFERENCE_ORGANISATION:    '<publisher>',
    JatsSubFieldNames.REFERENCE_SERIES:          '<series>',
    JatsSubFieldNames.REFERENCE_YEAR:            '<date>',
    JatsSubFieldNames.REFERENCE_VOLUME:          '<volume>',
    JatsSubFieldNames.REFERENCE_ISSUE:           '<issue>',
    JatsSubFieldNames.REFERENCE_FPAGE:           '<pages>',
    JatsSubFieldNames.REFERENCE_LPAGE:           '<pages>',
    JatsSubFieldNames.REFERENCE_ELOCATION_ID:    '<pages>',
    JatsSubFieldNames.REFERENCE_DOI:             IDENTIFIER_LABEL,
    JatsSubFieldNames.REFERENCE_PMID:            IDENTIFIER_LABEL,
    JatsSubFieldNames.REFERENCE_PMCID:           IDENTIFIER_LABEL,
    JatsSubFieldNames.REFERENCE_ARXIV:           IDENTIFIER_LABEL,
    JatsSubFieldNames.REFERENCE_ISSN:            IDENTIFIER_LABEL,
    JatsSubFieldNames.REFERENCE_WEB:             '<web>',
    JatsSubFieldNames.REFERENCE_LABEL:           '<note>',
    JatsSubFieldNames.REFERENCE_PUBLISHER_NAME:  '<publisher>',
    JatsSubFieldNames.REFERENCE_PUBLISHER_LOC:   '<location>',
}

# ── Affiliation-address model label mapping (keyed by sub-field name) ─────────
AFF_LABEL_BY_SUB_FIELD: Dict[str, str] = {
    JatsSubFieldNames.AUTHOR_AFF_LABEL:       '<marker>',
    JatsSubFieldNames.AUTHOR_AFF_INSTITUTION: '<institution>',
    JatsSubFieldNames.AUTHOR_AFF_DEPARTMENT:  '<department>',
    JatsSubFieldNames.AUTHOR_AFF_CITY:        '<settlement>',
    JatsSubFieldNames.AUTHOR_AFF_POSTCODE:    '<postCode>',
    JatsSubFieldNames.AUTHOR_AFF_REGION:      '<region>',
    JatsSubFieldNames.AUTHOR_AFF_COUNTRY:     '<country>',
}
