# pylint: disable=too-many-lines
import re
from datetime import date
from itertools import chain
from typing import (
    Dict, FrozenSet, Iterator, List, Optional, Sequence, Set, Tuple
)
from dataclasses import dataclass

from lxml import etree

from sciencebeam_parser.training.jats.back_matter import (
    LabelledSections,
    NOTE_PARAGRAPH_FIELD_BY_KIND,
    PARAGRAPH_FIELD_BY_KIND,
    TITLE_FIELD_BY_KIND,
    element_text,
    get_fn_kind,
    is_bold_heading,
    match_fn_keywords,
    match_fn_kinds,
    match_notice_title,
    statement_text,
)
from sciencebeam_parser.training.jats.field_vocab import (
    JatsFieldNames,
    JatsSubFieldNames,
)


@dataclass
class JatsFieldValue:
    text: str
    field_name: str
    sub_field_name: Optional[str] = None
    fallback_text: Optional[str] = None
    exact_only: bool = False
    # The forms a page shortens the name to, which only the pass looking for an
    # author named again reads.
    shortened_texts: Tuple[str, ...] = ()


def _iter_sub_article_stub_texts(
    sub_article: etree._Element,
) -> Iterator[Tuple[etree._Element, str]]:
    """Yield the front-stub text a peer-review report prints above its body.

    A report's heading block -- its licence sentence, reviewer name and
    affiliation -- is in `<front-stub>` rather than in a `<title>` or a `<p>`,
    so without it the region starts at the report's first paragraph and the
    heading above falls back to `<body>`.

    These are matched verbatim or not at all.  The renderer prints them from
    these very elements, and there are enough of them per report that letting
    them slide over the region instead would spend the wide-search budget on the
    headings and lose the report prose that budget is for.

    The report's own DOI is left out: the PDF breaks it into tokens around every
    dot and slash, so it is never found verbatim, and letting that one value
    slide costs more region elsewhere than the heading line it wins.
    """
    for el in sub_article.xpath('.//front-stub//contrib/name'):
        given_names = _element_text_of_first(el, 'given-names')
        surname = _element_text_of_first(el, 'surname')
        text = ' '.join(part for part in (given_names, surname) if part)
        if text:
            yield el, text
    for el in sub_article.xpath('.//front-stub//aff'):
        text = _affiliation_text(el)
        if text:
            yield el, text
    for el in sub_article.xpath('.//front-stub//license-p'):
        text = element_text(el)
        if text:
            yield el, text


def _element_text_of_first(el: etree._Element, tag: str) -> str:
    found = el.find(tag)
    return element_text(found) if found is not None else ''


def _affiliation_text(el: etree._Element) -> str:
    """The affiliation without its `<label>`, which prints as the author's marker."""
    parts = [el.text or '']
    for child in el:
        if child.tag != 'label':
            parts.append(element_text(child))
        parts.append(child.tail or '')
    return ' '.join(' '.join(parts).split())


def _reference_parent_text(ref_el: etree._Element) -> str:
    """Extract parent-match text for a <ref>, skipping <pub-id> subtrees.

    PMID/PMCID values appear in JATS <pub-id> elements but rarely in PDF
    reference lists.  Including them in the SW needle inflates its length
    without adding matched characters, pushing match quality below the 0.8
    threshold and causing the entire reference to go unmatched.  DOI text is
    also excluded here — it is handled by the dedicated REFERENCE_DOI
    sub-field match, so the parent only needs the bibliographic prose.

    A deposit that carries both a `<mixed-citation>` and an `<element-citation>`
    states the same reference twice, once as the page sets it and once tagged
    part by part.  The printed form is the one the page can match, and taking
    both doubles the needle against the text it is looked for in.
    """
    mixed = ref_el.find('.//mixed-citation')
    if mixed is not None and ref_el.find('.//element-citation') is not None:
        ref_el = mixed
    parts: List[str] = []
    for child in ref_el.iter():
        tag = child.tag
        local = tag.split('}', 1)[1] if isinstance(tag, str) and tag.startswith('{') else tag
        if local == 'pub-id':
            if child.tail:
                parts.append(child.tail)
            continue
        if child.text:
            parts.append(child.text)
        if child is not ref_el and child.tail:
            parts.append(child.tail)
    return ' '.join(' '.join(parts).split())


# What a reference's numbering is separated from the reference by, where the
# publisher's conversion swept it into the first value instead: `16.-Example
# Situation` declares the source as `-Example Situation`.  A title or a
# publication's name does not open with one, and the page prints it beside the
# marker, which is background.
_LEADING_SEPARATORS = '-\u2013\u2014.,;:'

_NAME_SUB_FIELDS: FrozenSet[str] = frozenset({
    JatsSubFieldNames.REFERENCE_ARTICLE_TITLE,
    JatsSubFieldNames.REFERENCE_SOURCE,
    JatsSubFieldNames.REFERENCE_BOOK_TITLE,
    JatsSubFieldNames.REFERENCE_REPOSITORY,
    JatsSubFieldNames.REFERENCE_COLLABORATION,
    JatsSubFieldNames.REFERENCE_ORGANISATION,
    JatsSubFieldNames.REFERENCE_SERIES,
    JatsSubFieldNames.REFERENCE_PUBLISHER_NAME,
    JatsSubFieldNames.REFERENCE_PUBLISHER_LOC,
})


def _without_leading_marker(text: str) -> str:
    """An affiliation without the marker the deposit opens it with.

    A reviewer's affiliation is declared `1Example Institute, Exampleton, …`
    and the panel sets it without the digit, which the panel has no second
    affiliation to refer to.
    """
    return re.sub(r'^\s*\d+\s*', '', text or '')


def _without_leading_separator(text: str) -> str:
    without = text.lstrip(_LEADING_SEPARATORS).lstrip()
    return without if without[:1].isalnum() else text


def _iter_sub_field_values(
    parent_el: etree._Element,
    field_name: str,
    sub_xpath_by_sub_field: Sequence[tuple],
) -> Iterator[JatsFieldValue]:
    """Yield one JatsFieldValue per sub-field span found in parent_el."""
    for sub_field_name, xpath in sub_xpath_by_sub_field:
        for child in parent_el.xpath(xpath):
            text = element_text(child)
            if sub_field_name in _NAME_SUB_FIELDS:
                text = _MEDIUM_MARKER.sub('', _without_leading_separator(text))
            if text:
                yield JatsFieldValue(
                    text=text,
                    field_name=field_name,
                    sub_field_name=sub_field_name,
                )


_IN_A_DATASET = 'ancestor::ref//data-title'
# A reference with no publication-type and a title of its own is most likely a
# journal article.
_OUTSIDE_A_JOURNAL = (
    'not(ancestor::*[@publication-type="journal"])'
    ' and (ancestor::*[@publication-type]'
    ' or not(ancestor::ref//*[self::article-title or self::chapter-title]))'
)
_AUTHOR_COLLAB = './/collab[not(ancestor::person-group[@person-group-type!="author"])]'
# An organisation credited as author issued the work, as GROBID's guideline reads it,
# unless the deposit says it is a group of researchers.
COLLABORATION_COLLAB_TYPE = 'collaboration'

# SciELO sets a web resource's medium after its title or its author, and the deposit keeps it there.
_MEDIUM_MARKER = re.compile(r'\s*\[(?:internet|online|en l[ií]nea)\]\s*$', re.IGNORECASE)

# Sub-field XPaths for references (relative to each <ref> element)
_REFERENCE_SUB_FIELDS = [
    (JatsSubFieldNames.REFERENCE_LABEL,           './label'),
    (JatsSubFieldNames.REFERENCE_ARTICLE_TITLE,
     './/article-title | .//chapter-title | .//data-title'),
    (JatsSubFieldNames.REFERENCE_REPOSITORY,      f'.//source[{_IN_A_DATASET}]'),
    (JatsSubFieldNames.REFERENCE_BOOK_TITLE,
     f'.//source[not({_IN_A_DATASET})][{_OUTSIDE_A_JOURNAL}]'),
    (JatsSubFieldNames.REFERENCE_SOURCE,
     f'.//source[not({_IN_A_DATASET})][not({_OUTSIDE_A_JOURNAL})]'),
    (JatsSubFieldNames.REFERENCE_COLLABORATION,
     f'{_AUTHOR_COLLAB}[@collab-type="{COLLABORATION_COLLAB_TYPE}"]'),
    (JatsSubFieldNames.REFERENCE_ORGANISATION,
     f'{_AUTHOR_COLLAB}[not(@collab-type="{COLLABORATION_COLLAB_TYPE}")]'),
    (JatsSubFieldNames.REFERENCE_SERIES,          './/series'),
    (JatsSubFieldNames.REFERENCE_YEAR,            './/year'),
    (JatsSubFieldNames.REFERENCE_VOLUME,          './/volume'),
    (JatsSubFieldNames.REFERENCE_ISSUE,           './/issue'),
    (JatsSubFieldNames.REFERENCE_FPAGE,           './/fpage'),
    (JatsSubFieldNames.REFERENCE_LPAGE,           './/lpage'),
    (JatsSubFieldNames.REFERENCE_ELOCATION_ID,
     './/elocation-id[not(ancestor::ref//fpage)]'
     '[not(contains(., "."))][not(contains(., "/"))][not(contains(., "("))]'),
    (JatsSubFieldNames.REFERENCE_PUBLISHER_NAME,  './/publisher-name'),
    (JatsSubFieldNames.REFERENCE_PUBLISHER_LOC,   './/publisher-loc'),
    (JatsSubFieldNames.REFERENCE_DOI,             './/pub-id[@pub-id-type="doi"]'),
    (JatsSubFieldNames.REFERENCE_PMID,            './/pub-id[@pub-id-type="pmid"]'),
    (JatsSubFieldNames.REFERENCE_PMCID,           './/pub-id[@pub-id-type="pmcid"]'),
    (JatsSubFieldNames.REFERENCE_WEB,
     './/ext-link[@ext-link-type="uri"]'
     '[contains(., "://") or starts-with(normalize-space(.), "www.")]'),
]

# Sub-field XPaths for affiliations (relative to each aff element)
_AFF_SUB_FIELDS = [
    (JatsSubFieldNames.AUTHOR_AFF_LABEL,       './label'),
    (JatsSubFieldNames.AUTHOR_AFF_INSTITUTION, './institution'),
    (JatsSubFieldNames.AUTHOR_AFF_DEPARTMENT,
     './addr-line/named-content[@content-type="department"]'),
    (JatsSubFieldNames.AUTHOR_AFF_CITY,
     './addr-line/named-content[@content-type="city"]'),
    (JatsSubFieldNames.AUTHOR_AFF_POSTCODE,
     './addr-line/named-content[@content-type="postcode"]'),
    (JatsSubFieldNames.AUTHOR_AFF_REGION,      './addr-line/named-content[@content-type="state"]'),
    (JatsSubFieldNames.AUTHOR_AFF_COUNTRY,     './country'),
]


def _iter_reference_author_values(
    ref_el: etree._Element,
    field_name: str,
) -> Iterator[JatsFieldValue]:
    """Yield one JatsFieldValue per <name> in each author person-group, then
    'et al.' if <etal/> is present.  Per-name emission lets the aligner
    match each author independently, so a JATS/PDF format mismatch on one
    name (e.g. given-names abbreviation style) cannot cut off the next name.

    Each name value carries a fallback_text set to just the surname, so the
    aligner can retry with surname-only matching when the full JATS name text
    (e.g. 'Maier BE') does not match the PDF representation ('MAIER, B. F.').
    """
    for pg_el in ref_el.xpath('.//person-group[@person-group-type="author"]'):
        for name_el in pg_el.xpath('name'):
            text = element_text(name_el)
            if not text:
                continue
            surname_el = name_el.find('surname')
            raw_surname = (surname_el.text or '').strip() if surname_el is not None else ''
            fallback = raw_surname if raw_surname and raw_surname != text else None
            yield JatsFieldValue(
                text=text,
                field_name=field_name,
                sub_field_name=JatsSubFieldNames.REFERENCE_AUTHOR,
                fallback_text=fallback,
            )
        if pg_el.xpath('etal'):
            yield JatsFieldValue(
                text='et al.',
                field_name=field_name,
                sub_field_name=JatsSubFieldNames.REFERENCE_AUTHOR,
            )


def iter_reference_sub_field_names(
    root: etree._Element,
) -> Iterator[FrozenSet[str]]:
    """Yield the sub-field names the JATS carries for each reference, in JATS order.

    The reference set is the one iter_field_values emits a REFERENCE value for,
    so a `<ref-list>` inside a `<sub-article>` is not in it: those entries are
    never offered to the aligner and cannot be a shortfall.
    """
    for text_by_sub_field in iter_reference_sub_field_texts(root):
        yield frozenset(text_by_sub_field)


def iter_reference_sub_field_texts(
    root: etree._Element,
) -> Iterator[Dict[str, str]]:
    """Yield each reference's first value per sub-field, in JATS order."""
    for ref_el in root.xpath('back/ref-list/ref'):
        if not _reference_parent_text(ref_el):
            continue
        text_by_sub_field: Dict[str, str] = {}
        for field_value in chain(
            _iter_reference_author_values(ref_el, JatsFieldNames.REFERENCE),
            _iter_sub_field_values(
                ref_el, JatsFieldNames.REFERENCE, _REFERENCE_SUB_FIELDS
            ),
        ):
            if field_value.sub_field_name:
                text_by_sub_field.setdefault(field_value.sub_field_name, field_value.text)
        yield text_by_sub_field


def iter_reference_surnames(root: etree._Element) -> Iterator[List[str]]:
    """Yield the surnames of each reference's authors, in JATS order."""
    for ref_el in root.xpath('back/ref-list/ref'):
        if not _reference_parent_text(ref_el):
            continue
        surnames = (
            ' '.join(element_text(el).split())
            for el in ref_el.xpath('.//person-group[@person-group-type="author"]/name/surname')
        )
        yield [surname for surname in surnames if surname]


def _local_tag(el: etree._Element) -> str:
    tag = el.tag
    if isinstance(tag, str) and tag.startswith('{'):
        return tag.split('}', 1)[1]
    return tag if isinstance(tag, str) else ''


def _aff_addr_parts(aff_el: etree._Element) -> List[str]:
    """Collect address text from an <aff> in document order.

    Covers three JATS patterns:
    - Structured: <addr-line> and/or <country> elements
    - Semi-structured: <institution> present but city/postcode sit in its tail text
      (no <addr-line>), e.g. '<institution>UCL</institution>, London WC1N 1EH,
      <country>UK</country>'
    - Unstructured (label-only affs): returns nothing; address cannot be determined

    Institution tail text is only included when the aff also has a <country> or
    <addr-line> element.  Without that anchor the tail may be continuation of the
    institution name rather than a geographic address (e.g. a department name split
    across two <institution> tags).
    """
    has_structured_addr = bool(aff_el.xpath('./country | ./addr-line'))
    parts: List[str] = []
    for child in aff_el:
        tag = _local_tag(child)
        if tag in ('addr-line', 'country'):
            text = element_text(child)
            if text:
                parts.append(text)
        elif tag == 'institution' and has_structured_addr:
            # Tail text after </institution> is city/postcode when no <addr-line> is present.
            # Only collected when a <country> or <addr-line> confirms this aff has structured
            # address content, to avoid misclassifying department-name continuations.
            tail = ' '.join((child.tail or '').split()).strip(', ')
            if tail:
                parts.append(tail)
    return parts


def _contrib_group_author_texts(
    contrib_group: etree._Element
) -> List[Tuple[str, str, Tuple[str, ...]]]:
    """Each author of the group, as the byline prints them and as the rest of
    the page does.

    JATS stores names in Surname-Given order; PDFs display Given-Surname, so each
    name part is reversed.  Each carries its own affiliation, footnote and
    correspondence markers in the byline, because GROBID labels the whole byline
    `<author>`, the markers between the names included.  A correspondence block
    prints the name without them, so the bare name is carried beside it.
    """
    author_parts: List[Tuple[str, str, Tuple[str, ...]]] = []
    for contrib in contrib_group.xpath(
        'contrib[not(@contrib-type) or @contrib-type="author"]'
    ):
        name_el = contrib.find('name')
        if name_el is None:
            continue
        given = (name_el.findtext('given-names') or '').strip()
        surname = (name_el.findtext('surname') or '').strip()
        name_text = (
            ' '.join(part for part in [given, surname] if part) or element_text(name_el)
        )
        if not name_text:
            continue
        markers = [
            x.text.strip()
            for x in contrib.xpath(
                'xref[@ref-type="aff" or @ref-type="fn" or @ref-type="corresp"]'
            )
            if x.text and x.text.strip()
        ]
        author_parts.append((
            ' '.join([name_text] + markers),
            name_text,
            _shortened_names(given, surname),
        ))
    return author_parts


# How many authors the citation a renderer composes names before "et al.", and
# how many it names in full rather than reaching for one.
_SELF_CITATION_NAMES = 3
_SELF_CITATION_NAMES_IN_FULL = 4


def _cited_names(names: Sequence[str]) -> Sequence[str]:
    if len(names) <= _SELF_CITATION_NAMES_IN_FULL:
        return names
    return names[:_SELF_CITATION_NAMES]


def element_text_of_xpath(root: etree._Element, xpath: str) -> str:
    """The text of the first element the xpath finds, or nothing."""
    for el in root.xpath(xpath):
        text = element_text(el)
        if text:
            return text
    return ''


# How much of a statement its own name can take up before the paragraph is the
# statement rather than the heading of one.
_HEADING_LENGTH = 40


def _ack_kind(ack: etree._Element, el: etree._Element) -> str:
    """What a paragraph under an acknowledgements block is a statement of.

    A publisher files each statement as a section of its own inside the block
    and lets each section's title say which it is, so the block's own title
    answers for none of them and may not be there at all.  The nearest title
    above the paragraph is the one that names it.

    A title naming several -- "Acknowledgement, financial support and full
    disclosure" -- names none of them in particular, and the element it heads
    is an acknowledgement block.
    """
    for parent in [el] + list(el.iterancestors()):
        title_el = parent.find('title') if parent is not el else None
        kinds = match_fn_kinds(element_text(title_el)) if title_el is not None else set()
        if len(kinds) == 1:
            return next(iter(kinds))
        if parent is ack:
            break
    return 'acknowledgement'


def _is_the_statements_own_name(text: str, field_name: str) -> bool:
    """Whether a paragraph is the heading of a statement rather than the
    statement.

    A publisher writes the heading as a paragraph of its own as readily as in
    bold at the head of the prose, and the page prints both the same way.
    GROBID puts it as a principle: the prefix naming a field stays outside the
    mark-up, and only the useful content is encoded.

    It is read as the section's title rather than dropped.  A title carries no
    header label and still places the region, which is what the heading does
    on the page: the segmentation region is the block the page sets, heading
    and all.
    """
    if field_name not in _LEAD_IN_FIELDS or len(text) > _HEADING_LENGTH:
        return False
    # The name and nothing else.  A publisher that writes the heading into the
    # prose as well puts a colon between the two, and a statement short enough
    # to be a heading and about its own subject -- `Autofinanciado.`, `No
    # existe ningún tipo de financiación.` -- reads as one on the words alone.
    # A heading does not end a sentence, which is what tells them apart.
    name = text.rstrip(':').strip()
    if ':' in name or name.endswith(('.', '!', '?')):
        return False
    return bool(match_fn_keywords(name))


# The statements whose value is written without the words introducing it, which
# is what the header model's labels are read from.  GROBID puts it as a
# principle: the prefix naming a field stays outside the mark-up, and only the
# useful content is encoded.
_LEAD_IN_FIELDS: FrozenSet[str] = frozenset({
    JatsFieldNames.CONFLICT_SECTION_PARAGRAPH,
    JatsFieldNames.CONTRIBUTION_SECTION_PARAGRAPH,
    JatsFieldNames.FUNDING_SECTION_PARAGRAPH,
})


def _shortened_names(given: str, surname: str) -> Tuple[str, ...]:
    """The forms a page shortens a name to, longest first.

    A line of ORCIDs sets `Mary J. Doe` where the deposit declares `Mary Jane
    Doe`; the same line on another page sets `Mary Doe`, with the middle names
    dropped rather than initialled, and on a third `Doe MJ`, surname first and
    the given names as bare initials.  GROBID gives any of them a byline of its
    own.

    The surname on its own is not among them.  It is a word before it is a
    name: offered, it labels the local part of an email address, a surname in
    a figure's source line, and on one `ore` document the word "challenge".

    A surname of several words is shortened the same way, and the page keeps
    the particle it opens with: a deposit declaring `De Oliveira Siqueira` is
    set as `de O. Siqueira`.  Split on spaces alone, so a surname the deposit
    hyphenates stays the one word the page prints.

    Longest first, so the fullest form the page actually sets is the one taken.
    The first is offered only where there is something to shorten, so a name of
    two parts is not offered twice.
    """
    parts = [part for part in re.split(r'[^\w]+', given) if part]
    if not parts or not surname:
        return ()
    forms = []
    if len(parts) > 1:
        forms.append(
            ' '.join([parts[0]] + [f'{part[0]}.' for part in parts[1:]] + [surname])
        )
        forms.append(f'{parts[0]} {surname}')
    for shortened_surname in _shortened_surnames(surname):
        forms.append(f'{parts[0]} {shortened_surname}')
    forms.append(f"{surname} {''.join(part[0] for part in parts)}")
    return tuple(forms)


def _shortened_surnames(surname: str) -> Tuple[str, ...]:
    """The forms a page shortens a surname of several words to."""
    words = surname.split()
    if len(words) < 3:
        return ()
    return (
        ' '.join([words[0]] + [f'{word[0]}.' for word in words[1:-1]] + [words[-1]]),
        ' '.join([f'{word[0]}.' for word in words[:-1]] + [words[-1]]),
    )


def _name_initials(name_el: etree._Element) -> str:
    given = (name_el.findtext('given-names') or '').strip()
    return ''.join(part[0] for part in re.split(r'[^\w]+', given) if part)


def _contrib_group_role_text(contrib_group: etree._Element) -> str:
    """Who did what, as the front matter prints it.

    The JATS files each author's roles under their own `<contrib>`; the page
    prints them as one statement, surname and initials before each list.

    Only a CRediT role.  A publisher also writes what an author does for a
    living in a `<role>`, which prints inside the affiliation rather than as a
    statement of who did what.
    """
    statements: List[str] = []
    for contrib in contrib_group.xpath(
        'contrib[not(@contrib-type) or @contrib-type="author"]'
    ):
        name_el = contrib.find('name')
        roles = [
            element_text(role_el)
            for role_el in contrib.xpath('role[contains(@content-type, "credit")]')
            if element_text(role_el)
        ]
        if name_el is None or not roles:
            continue
        surname = (name_el.findtext('surname') or '').strip()
        name_text = ' '.join(
            part for part in (surname, _name_initials(name_el)) if part
        )
        statements.append(f'{name_text}: ' + ', '.join(roles))
    return '; '.join(statements)


def _iter_aff_elements(root: etree._Element) -> Iterator[etree._Element]:
    yield from root.xpath(
        'front/article-meta/contrib-group/aff'
        '| front/article-meta/contrib-group/contrib/aff'
        '| front/article-meta/aff'
    )


_CORRESP_FIELD_BY_TAG: Dict[str, str] = {
    'institution': JatsFieldNames.CORRESP_AFF,
    'addr-line': JatsFieldNames.CORRESP_ADDRESS,
    'phone': JatsFieldNames.CORRESP_PHONE,
}


def _iter_corresp_values(corresp: etree._Element) -> Iterator[JatsFieldValue]:
    """What a correspondence block declares beyond the name and the email.

    A deposit that holds the block as prose declares none of these, and the
    aligner has nothing to divide it by: where the institution ends and the
    address begins is a judgement, so it is made in a reviewed correction to
    the deposit rather than here.
    """
    for el in corresp:
        field_name = _CORRESP_FIELD_BY_TAG.get(str(el.tag))
        if field_name is None:
            continue
        text = element_text(el)
        if text:
            yield JatsFieldValue(text=text, field_name=field_name)


# A resolver URL the deposit writes into a note's prose.  Long enough that a
# segment either side of it still says what it is.
_NOTE_PROSE_MIN_LENGTH = 20
_RESOLVER_URL_PATTERN = re.compile(r'https?://\S+')


def _iter_note_prose(text: str) -> Iterator[str]:
    """The note's prose, broken where the deposit wrote a resolver URL into it.

    An editorial-responsibility note names each editor and follows the name with
    an ORCID URL the page does not print, so the note as deposited is never
    found on the page.  Each side of the URL is, and a page that does print the
    URL has the segments either side of it just the same.

    What is left between two of them is punctuation rather than prose, and is
    dropped: a value of one character is found everywhere and says nothing.
    """
    segments = [
        part.strip() for part in _RESOLVER_URL_PATTERN.split(text)
        if len(part.strip()) >= _NOTE_PROSE_MIN_LENGTH
    ]
    if len(segments) < 2:
        yield text
        return
    yield from segments


# How much of a table laid out as a declaration says which declaration it is.
# Its own name opens it, where a numbered table opens with "Table 1".
_DECLARATION_HEADING_LENGTH = 60


def _declaration_fields_for_caption(
    caption: str,
) -> Optional[Tuple[str, str]]:
    """The fields a table carries where its caption names a declaration.

    A journal lays a declaration out as a table -- a grid of authors against
    what each did, a list of abbreviations -- and the caption is what says so.
    GROBID files both under the declaration rather than under the float: 296 of
    its contribution sections open with a heading of that kind, and an
    abbreviations block sits in `<div type="annex">` 22 times against 1 in body.
    """
    if not caption:
        return None
    heading = caption[:_DECLARATION_HEADING_LENGTH]
    kind = match_fn_keywords(heading)
    if kind in TITLE_FIELD_BY_KIND and kind in PARAGRAPH_FIELD_BY_KIND:
        return TITLE_FIELD_BY_KIND[kind], PARAGRAPH_FIELD_BY_KIND[kind]
    if match_notice_title(heading):
        return (
            JatsFieldNames.BACK_SECTION_TITLE,
            JatsFieldNames.BACK_SECTION_PARAGRAPH,
        )
    return None


def _iter_table_values(
    el: etree._Element, position: Dict[etree._Element, int]
) -> List[Tuple[int, JatsFieldValue]]:
    """A table's caption, and the note the page sets under its rows.

    The note is a value of its own because the page prints it below the table
    rather than beside the caption.  Only where the caption took the element's
    text in part: otherwise the note is already in there.
    """
    children = el.xpath('./label') + el.xpath('./caption')
    text = (element_text(el) if not children
            else ' '.join(element_text(c) for c in children if element_text(c)))
    entries: List[Tuple[int, JatsFieldValue]] = []
    # Only a table with neither a label nor a caption: a publisher lays a
    # declaration out as a table and numbers it among nothing, where every
    # table of the article proper carries its "Table 1" and the caption under
    # it, which may mention a declaration without being one.
    declared = None if children else _declaration_fields_for_caption(text)
    if declared is not None:
        title_field, paragraph_field = declared
        entries.append((position[el], JatsFieldValue(
            text=text, field_name=title_field)))
        for p_el in el.xpath('.//td | .//p'):
            p_text = element_text(p_el)
            if p_text:
                entries.append((position[p_el], JatsFieldValue(
                    text=p_text, field_name=paragraph_field)))
        return entries
    if text:
        entries.append((position[el], JatsFieldValue(
            text=text, field_name=JatsFieldNames.BODY_TABLE)))
    if not children:
        return entries
    for foot in el.xpath('./table-wrap-foot'):
        foot_text = element_text(foot)
        if foot_text:
            entries.append((position[foot], JatsFieldValue(
                text=foot_text, field_name=JatsFieldNames.BODY_TABLE)))
    return entries


# What a translated article's own parts are, read in the order the sub-article
# sets them.  The front stub carries the title and the abstract, the body the
# argument, and the back the reference list the translation repeats and the
# notes the translator writes under it.
#
# The keyword list whole rather than one value per keyword: a keyword is two or
# three words the argument uses again -- "access to renal" -- and on its own it
# claims a body line on whatever page it lands on, where the list as printed is
# long enough to be found where it is.
_TRANSLATION_FIELD_BY_XPATH = (
    ('front-stub//title-group//article-title', JatsFieldNames.TITLE),
    ('front-stub//abstract//p', JatsFieldNames.ABSTRACT),
    ('front-stub//kwd-group', JatsFieldNames.KEYWORDS),
    ('body//sec/title', JatsFieldNames.BODY_SECTION_TITLE),
    ('body//p', JatsFieldNames.BODY_SECTION_PARAGRAPH),
    ('back//ref-list/title', JatsFieldNames.REFERENCE_LIST_TITLE),
    ('back//fn', JatsFieldNames.BACK_FOOTNOTE),
)


def _iter_translation_values(
    sub_article: etree._Element, position: Dict[etree._Element, int]
) -> List[Tuple[int, JatsFieldValue]]:
    """A translated article's content, under the fields the article's own has."""
    entries: List[Tuple[int, JatsFieldValue]] = []
    for xpath, field_name in _TRANSLATION_FIELD_BY_XPATH:
        for el in sub_article.xpath(xpath):
            text = element_text(el)
            if text:
                entries.append(
                    (position[el], JatsFieldValue(text=text, field_name=field_name))
                )
    for ref_el in sub_article.xpath('back/ref-list/ref'):
        text = _reference_parent_text(ref_el)
        if text:
            entries.append((position[ref_el], JatsFieldValue(
                text=text, field_name=JatsFieldNames.REFERENCE)))
    # The declarations the translation makes in its own language.  A journal
    # that prints the translation alone prints these and not the article's, and
    # the article's are what the aligner was being given.
    for el in sub_article.xpath('front-stub/author-notes/fn'):
        text = element_text(el)
        if not text:
            continue
        note_field = NOTE_PARAGRAPH_FIELD_BY_KIND.get(get_fn_kind(el) or '')
        if note_field is None:
            for prose in _iter_note_prose(text):
                entries.append((position[el], JatsFieldValue(
                    text=prose, field_name=JatsFieldNames.AUTHOR_NOTES)))
            continue
        statement = statement_text(el)
        if statement:
            entries.append(
                (position[el], JatsFieldValue(text=statement, field_name=note_field))
            )
    return entries


# The month names a journal sets a date in, beside the English ones `strftime`
# gives.  These publishers print the history in their own language.
_MONTH_NAMES_BY_LANGUAGE = {
    'pt': ('janeiro', 'fevereiro', 'mar\u00e7o', 'abril', 'maio', 'junho',
           'julho', 'agosto', 'setembro', 'outubro', 'novembro', 'dezembro'),
    'es': ('enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio', 'julio',
           'agosto', 'septiembre', 'octubre', 'noviembre', 'diciembre'),
}


def _iter_printed_date_forms(day: int, month: int, year: int) -> Iterator[str]:
    """A date in the forms a journal prints it, one value per form.

    Five documents of one corpus print their submission history five ways --
    "May 12, 2020", "March 7th, 2018", "Novembro 16, 2020", "25/06/2015",
    "02/08/2024" -- so the date is offered in each rather than in the one the
    publication date happens to use.
    """
    printed = date(year, month, day)
    yield printed.strftime('%d/%m/%Y')
    yield printed.strftime('%d %b %Y')
    english = printed.strftime('%B')
    yield f'{english} {day}, {year}'
    yield f'{english} {day}'
    for names in _MONTH_NAMES_BY_LANGUAGE.values():
        name = names[month - 1]
        yield f'{name.capitalize()} {day}, {year}'
        yield f'{day} de {name} de {year}'


# What the deposit declares above the body, for the body that prints it again.
_FRONT_MATTER_REPEAT_PATHS = (
    './/article-title', './/subtitle', './/trans-title',
    './/aff', './/abstract//p', './/trans-abstract//p',
)

# Shorter than this and a line the body shares with the front matter is a
# phrase both happen to use.
_FRONT_MATTER_REPEAT_MIN_LENGTH = 20

# How much of the body paragraph a declared value has to be for the paragraph
# to be that value printed again, rather than a section that quotes it.
_FRONT_MATTER_REPEAT_MIN_RATIO = 0.6

# How nearly the two have to say the same thing for one to be the title.
_TITLE_REPEAT_MIN_RATIO = 0.9

# Where the repeated title stands, and how far the title page can run: a body
# that prints the title again further in is citing it, not opening with it.
_REPEATED_TITLE_MAX_INDEX = 5
_TITLE_PAGE_MAX_PARAGRAPHS = 20


def _for_comparison(text: str) -> str:
    return ' '.join(text.lower().split())


def _is_one_inside_the_other(one: str, other: str, min_ratio: float) -> bool:
    if one not in other and other not in one:
        return False
    shorter, longer = sorted((len(one), len(other)))
    return shorter >= longer * min_ratio


def _get_front_matter_texts(root: etree._Element) -> List[str]:
    """What the deposit declares above the body, ready to be compared against."""
    front = root.find('front')
    if front is None:
        return []
    texts = []
    for path in _FRONT_MATTER_REPEAT_PATHS:
        for el in front.xpath(path):
            text = _for_comparison(element_text(el))
            if len(text) >= _FRONT_MATTER_REPEAT_MIN_LENGTH:
                texts.append(text)
    return texts


def _repeats_the_front_matter(text: str, front_texts: Sequence[str]) -> bool:
    """Whether the paragraph prints again something the deposit declares."""
    normalised = _for_comparison(text)
    if len(normalised) < _FRONT_MATTER_REPEAT_MIN_LENGTH:
        return False
    return any(
        # A paragraph inside a declared value is part of it: the deposit
        # carries the abstract whole and the body sets it out in paragraphs.
        normalised in front_text
        or _is_one_inside_the_other(
            normalised, front_text, _FRONT_MATTER_REPEAT_MIN_RATIO
        )
        for front_text in front_texts
    )


def _get_title_page_repeated_in_the_body(
    root: etree._Element, paragraphs: Sequence[etree._Element]
) -> Set[etree._Element]:
    """The paragraphs at the head of the body that set the title page again.

    An older deposit carries the title page inside `<body>` as well as in
    `<front>`: the kind of article, the title, the byline, the affiliation and
    the abstract are each a paragraph of the body.  The page prints them once,
    so the body wins those lines from the front matter and the article is left
    without a front matter at all.

    The title standing at the head of the body is what says a deposit does
    this.  From there, everything down to the last paragraph that repeats a
    declared value belongs to the title page, including the lines between them
    that the two places word differently -- a byline that reverses the names,
    an affiliation that drops its country.
    """
    titles = root.xpath('front//article-title')
    title = _for_comparison(element_text(titles[0])) if titles else ''
    if len(title) < _FRONT_MATTER_REPEAT_MIN_LENGTH:
        return set()
    opens = next(
        (
            index
            for index, el in enumerate(paragraphs[:_REPEATED_TITLE_MAX_INDEX])
            if _is_one_inside_the_other(
                _for_comparison(element_text(el)), title, _TITLE_REPEAT_MIN_RATIO
            )
        ),
        None,
    )
    if opens is None:
        return set()
    front_texts = _get_front_matter_texts(root)
    closes = opens
    for index, el in enumerate(paragraphs[:_TITLE_PAGE_MAX_PARAGRAPHS]):
        if index > closes and _repeats_the_front_matter(element_text(el), front_texts):
            closes = index
    return set(paragraphs[:closes + 1])


class JatsFieldExtractor:
    """Extract (text, field_name, sub_field_name) triples from a JATS <article> root."""

    def iter_field_values(self, root: etree._Element) -> Iterator[JatsFieldValue]:
        yield from self._iter_front_values(root)
        yield from self._iter_body_values(root)
        yield from self._iter_back_values(root)
        yield from self._iter_floats_group_values(root)
        yield from self._iter_sub_article_values(root)

    def _emit(
        self,
        elements: List[etree._Element],
        field_name: str,
    ) -> Iterator[JatsFieldValue]:
        for el in elements:
            text = element_text(el)
            if text:
                yield JatsFieldValue(text=text, field_name=field_name)

    # ── Front matter ──────────────────────────────────────────────────────────

    def _iter_front_values(self, root: etree._Element) -> Iterator[JatsFieldValue]:
        yield from self._iter_front_metadata_values(root)
        yield from self._iter_front_contrib_values(root)

    def _iter_front_metadata_values(self, root: etree._Element) -> Iterator[JatsFieldValue]:
        # A document written in two languages prints both titles, one under the
        # other, and declares the second as <trans-title>.  Read only the first
        # and the other is left unlabelled, directly above a byline that is not.
        for el in root.xpath(
            'front/article-meta/title-group/article-title'
            ' | front/article-meta/title-group/trans-title-group/trans-title'
        ):
            text = element_text(el)
            if text:
                yield JatsFieldValue(text=text, field_name=JatsFieldNames.TITLE)

        # A document that prints its abstract twice declares the second as
        # <trans-abstract>.  Both are printed, so both are the header the page
        # shows; read only the first and the other is left unlabelled, and which
        # region it ends up in is decided by whatever happens to border it.
        #
        # The heading above an abstract is not part of it, which is how GROBID
        # has it: of the 880 abstracts its header corpus carries, none opens
        # with one.  The value keeps it, because it is what the page prints
        # above the text and what tells one abstract's opening from another's,
        # and it is offered again as a sub-field, which is looked for inside the
        # abstract's own match and carries no header label.  A structured
        # abstract's inner headings -- Background, Methods -- are printed in its
        # run and stay inside it.
        for el in root.xpath(
            'front/article-meta/abstract | front/article-meta/trans-abstract'
        ):
            text = element_text(el)
            if not text:
                continue
            yield JatsFieldValue(text=text, field_name=JatsFieldNames.ABSTRACT)
            for title_el in el.xpath('./title'):
                heading = element_text(title_el)
                if heading:
                    yield JatsFieldValue(
                        text=heading,
                        field_name=JatsFieldNames.ABSTRACT,
                        sub_field_name=JatsSubFieldNames.ABSTRACT_TITLE,
                    )

        # Per GROBID annotation guidelines, the "Keywords" heading is not annotated
        # in the header model.  It is still emitted as KEYWORDS_TITLE so that the
        # segmentation model can label it as <header>.  Combine all <kwd> children
        # of a <kwd-group> into a single KEYWORDS field value.
        for kwd_group in root.xpath('front/article-meta/kwd-group'):
            for title_el in kwd_group.xpath('./title'):
                text = element_text(title_el)
                if text:
                    yield JatsFieldValue(text=text, field_name=JatsFieldNames.KEYWORDS_TITLE)
            kwd_texts = [
                element_text(kwd_el)
                for kwd_el in kwd_group.xpath('./kwd')
                if element_text(kwd_el)
            ]
            if kwd_texts:
                yield JatsFieldValue(
                    text=', '.join(kwd_texts),
                    field_name=JatsFieldNames.KEYWORDS,
                )

        # What the article calls itself, printed above the title.  A publisher
        # says it either on the subject or on the group holding it.
        #
        # Verbatim or not at all: one publisher's whole answer is "Article", and
        # matched approximately that reaches any word of the page that looks
        # like it -- "particular" on one preprint.
        for el in root.xpath(
            'front/article-meta/article-categories'
            '/subj-group/subject[@subj-group-type="display-channel"]'
            ' | front/article-meta/article-categories'
            '/subj-group[@subj-group-type="heading"]/subject'
        ):
            text = element_text(el)
            if text:
                yield JatsFieldValue(
                    text=text,
                    field_name=JatsFieldNames.MANUSCRIPT_TYPE,
                    exact_only=True,
                )

        yield from self._iter_front_publication_values(root)

    def _iter_front_publication_values(self, root: etree._Element) -> Iterator[JatsFieldValue]:
        """Funding statements and copyright / licence text from front matter."""
        for el in root.xpath('front/article-meta/funding-group/funding-statement'):
            text = element_text(el)
            if text:
                yield JatsFieldValue(text=text, field_name=JatsFieldNames.FUNDING)

        for el in root.xpath(
            'front/article-meta/permissions/copyright-statement'
            ' | front/article-meta/permissions/license/license-p'
        ):
            text = element_text(el)
            if text:
                yield JatsFieldValue(text=text, field_name=JatsFieldNames.COPYRIGHT)

    def _iter_front_notes_values(self, root: etree._Element) -> Iterator[JatsFieldValue]:
        """`<front>/<notes>` is what a versioned article says changed since the
        previous version, printed in the front matter, boxed."""
        for el in root.xpath('front/notes/*'):
            text = element_text(el)
            if text:
                yield JatsFieldValue(text=text, field_name=JatsFieldNames.ARTICLE_NOTES)

    def _iter_reviewer_values(self, root: etree._Element) -> Iterator[JatsFieldValue]:
        """Who reviewed the article, and where they work.

        An open review platform files each report as a `<sub-article>` of its
        own and prints the reviewers in the panel it sets beside the front
        matter, with the name and the institution as one entry.

        One reviewer per name rather than per report, because a platform files
        a report per version and the same person reviews more than one of them.
        The name is reversed as a byline's is, the deposit holding it
        surname-first and the page setting it given-first.

        The report's own stub, not everything under it: a reply to a review is
        filed as a `<sub-article>` inside the report it answers, and its
        contributor is the article's author rather than a reviewer.
        """
        seen: Set[str] = set()
        for report in root.xpath('//sub-article[@article-type="reviewer-report"]'):
            for contrib in report.xpath('./front-stub//contrib'):
                name_el = contrib.find('name')
                if name_el is None:
                    continue
                name_text = ' '.join(part for part in (
                    (name_el.findtext('given-names') or '').strip(),
                    (name_el.findtext('surname') or '').strip(),
                ) if part)
                if not name_text or name_text in seen:
                    continue
                seen.add(name_text)
                yield JatsFieldValue(
                    text=name_text, field_name=JatsFieldNames.REVIEWER
                )
            for aff in report.xpath('./front-stub//aff'):
                aff_text = _without_leading_marker(element_text(aff))
                if not aff_text or aff_text in seen:
                    continue
                seen.add(aff_text)
                yield JatsFieldValue(
                    text=aff_text, field_name=JatsFieldNames.REVIEWER_AFF
                )

    def _iter_self_citation_values(self, root: etree._Element) -> Iterator[JatsFieldValue]:
        """How the article asks to be cited, as the renderer composes it.

        No element carries it: the page sets the authors, the title and where it
        appeared, and the renderer builds the line from the metadata.  The
        identifier at the end of it is left out, because GROBID writes that as
        the `<idno>` beside the reference rather than as part of it.

        Every author up to four, and three where there are more: that is what
        the renderer prints, four names joined with "and" on the papers that
        have four and three with "et al." on the ones with five and with
        eleven.  Listing the rest would add names the page does not print, and
        the match pays for those where it does not pay for the words it skips.

        In two values, because the renderer sets a phrase between them that no
        element carries -- which version this is and how its reviewers voted --
        and one value covering both halves pays for that phrase: on the document
        whose reviewers disagreed at length it is 75 characters and the match
        falls under the threshold.  Where it appeared is the second of them, as
        a sub-field, so that it is looked for inside the citation: the journal,
        the year and the volume are what the running foot of every page carries
        as well.
        """
        names = [
            name
            for contrib in root.xpath(
                'front/article-meta/contrib-group'
                '/contrib[not(@contrib-type) or @contrib-type="author"]'
            )
            for name_el in [contrib.find('name')]
            if name_el is not None
            for name in [' '.join(part for part in (
                (name_el.findtext('surname') or '').strip(),
                _name_initials(name_el),
            ) if part)]
            if name
        ]
        title = element_text_of_xpath(root, 'front/article-meta/title-group/article-title')
        journal = element_text_of_xpath(
            root, 'front/journal-meta/journal-title-group/journal-title'
            ' | front/journal-meta/journal-title'
        )
        year = element_text_of_xpath(
            root, 'front/article-meta/pub-date[@pub-type="epub"]/year'
        )
        volume = element_text_of_xpath(root, 'front/article-meta/volume')
        elocation = element_text_of_xpath(root, 'front/article-meta/elocation-id')
        if not (names and title and journal and year and volume and elocation):
            return
        yield JatsFieldValue(
            text=f'{", ".join(_cited_names(names))} {title}',
            field_name=JatsFieldNames.SELF_CITATION,
        )
        yield JatsFieldValue(
            text=f'{journal} {year}, {volume}:{elocation}',
            field_name=JatsFieldNames.SELF_CITATION,
            sub_field_name=JatsSubFieldNames.SELF_CITATION_SOURCE,
        )

    def _iter_publication_date_values(self, root: etree._Element) -> Iterator[JatsFieldValue]:
        """When this version was published, as the version history prints it.

        The JATS carries the day, the month and the year apart, and the page
        sets them as "06 Sep 2023": a zero-padded day, the month in three
        letters, which is the form both of these publishers print.

        Verbatim or not at all.  A date is eleven characters and a version
        history prints one per version, so approximately matched it reaches the
        neighbouring one -- "23 Jun 2022" and "12 Jul 2022" share nine of their
        characters in the same places.
        """
        for el in root.xpath('front/article-meta/pub-date[@pub-type="epub"]'):
            day, month, year = (
                (el.findtext('day') or '').strip(),
                (el.findtext('month') or '').strip(),
                (el.findtext('year') or '').strip(),
            )
            if not (day and month and year):
                continue
            try:
                printed = date(int(year), int(month), int(day)).strftime('%d %b %Y')
            except ValueError:
                continue
            yield JatsFieldValue(
                text=printed,
                field_name=JatsFieldNames.PUBLICATION_DATE,
                exact_only=True,
            )

    def _iter_history_values(self, root: etree._Element) -> Iterator[JatsFieldValue]:
        """When the journal received and accepted the article, as the page says.

        The JATS carries the day, the month and the year apart and says nothing
        about how they are set, so each date is offered in the forms a journal
        prints: whichever the page uses is the one that matches.
        """
        for el in root.xpath('front/article-meta/history/date'):
            day, month, year = (
                (el.findtext('day') or '').strip(),
                (el.findtext('month') or '').strip(),
                (el.findtext('year') or '').strip(),
            )
            if not (day and month and year):
                continue
            try:
                forms = list(_iter_printed_date_forms(int(day), int(month), int(year)))
            except ValueError:
                continue
            for text in forms:
                yield JatsFieldValue(
                    text=text,
                    field_name=JatsFieldNames.HISTORY_DATE,
                    exact_only=True,
                )

    def _iter_front_identifier_values(self, root: etree._Element) -> Iterator[JatsFieldValue]:
        """The article's own DOI, as the page prints it.

        A preprint server prints it as the resolver URL rather than as the bare
        identifier the JATS carries, and prints it more than once: in the version
        history and in the citation the renderer composes from the metadata.
        """
        for el in root.xpath('front/article-meta/article-id[@pub-id-type="doi"]'):
            text = element_text(el)
            if text:
                yield JatsFieldValue(
                    text=f'https://doi.org/{text}',
                    field_name=JatsFieldNames.DOI,
                )

    def _iter_front_contact_values(self, root: etree._Element) -> Iterator[JatsFieldValue]:
        """An author's email and ORCID, which print beside the name they belong to.

        The JATS carries an ORCID as the resolver URL whether the page prints it
        that way or as the bare identifier, so the bare one goes with it as a
        fallback.
        """
        for xpath, field_name in (
            ('front/article-meta//email', JatsFieldNames.EMAIL),
            (
                'front/article-meta//contrib-id[@contrib-id-type="orcid"]',
                JatsFieldNames.ORCID,
            ),
        ):
            for el in root.xpath(xpath):
                text = element_text(el)
                if not text:
                    continue
                fallback = (
                    text.rsplit('/', 1)[-1]
                    if field_name == JatsFieldNames.ORCID and '/' in text
                    else None
                )
                yield JatsFieldValue(
                    text=text, field_name=field_name, fallback_text=fallback or None
                )

    def _iter_author_note_values(self, root: etree._Element) -> Iterator[JatsFieldValue]:
        """The notes printed under the byline, and the declarations among them.

        A publisher files the conflict and contribution statements here as well
        as in the back matter, and prints them with the front matter either way,
        which is the header's to label rather than a region of its own.  The
        rest -- who to write to, who contributed equally -- has no label, and is
        emitted so that the segmentation model reads the lines as front matter.
        """
        for el in root.xpath('front/article-meta/author-notes/*'):
            text = element_text(el)
            if not text:
                continue
            note_field = (
                NOTE_PARAGRAPH_FIELD_BY_KIND.get(get_fn_kind(el) or '')
                if el.tag == 'fn' else None
            )
            if note_field is None:
                if el.tag == 'corresp':
                    yield JatsFieldValue(
                        text=text, field_name=JatsFieldNames.CORRESPONDENCE
                    )
                    yield from _iter_corresp_values(el)
                else:
                    for prose in _iter_note_prose(text):
                        yield JatsFieldValue(
                            text=prose, field_name=JatsFieldNames.AUTHOR_NOTES
                        )
                continue
            statement = statement_text(el)
            if statement:
                yield JatsFieldValue(text=statement, field_name=note_field)

    def _iter_front_contrib_values(self, root: etree._Element) -> Iterator[JatsFieldValue]:
        # Per GROBID annotation guidelines, all author tokens in the byline (including
        # affiliation markers and separating punctuation) are labelled <author>.
        # Emit one merged field value per contrib-group so the aligner covers the
        # whole byline span, including commas, "&", etc. between individual names.
        # JATS stores names in Surname-Given order; PDFs display Given-Surname, so
        # each name part is reversed.  Affiliation/fn/corresp xref markers are
        # appended to each name so the combined needle matches the PDF author line.
        for contrib_group in root.xpath('front/article-meta/contrib-group'):
            author_parts = _contrib_group_author_texts(contrib_group)
            byline_texts = [byline_text for byline_text, _, _ in author_parts]
            # The merged value matches a byline printed as one run, which is what
            # it is for.  Where each author is printed against their own
            # affiliation instead, several hundred characters separate one name
            # from the next and the run matches nothing like itself, so each
            # author is offered on their own as well.
            #
            # They come first because a sub-field whose parent has matched is
            # searched inside that match, and the run matches a few of its own
            # words somewhere even where it does not match the byline -- which
            # would confine the names to wherever those words happened to land.
            for byline_text, name_text, short_texts in author_parts:
                yield JatsFieldValue(
                    text=byline_text,
                    field_name=JatsFieldNames.AUTHOR,
                    sub_field_name=JatsSubFieldNames.AUTHOR_NAME,
                    fallback_text=name_text,
                    shortened_texts=short_texts,
                )
            if byline_texts:
                yield JatsFieldValue(
                    text=' '.join(byline_texts),
                    field_name=JatsFieldNames.AUTHOR,
                )
            role_text = _contrib_group_role_text(contrib_group)
            if role_text:
                yield JatsFieldValue(
                    text=role_text,
                    field_name=JatsFieldNames.CONTRIBUTION_NOTE,
                )

        for aff_el in _iter_aff_elements(root):
            text = element_text(aff_el)
            if text:
                yield JatsFieldValue(text=text, field_name=JatsFieldNames.AUTHOR_AFF)
            # The number the affiliation declares, where a deposit holds one.
            # A preprint server prints it under each author rather than only
            # beside the one to write to, so it is not the correspondence
            # block's to declare.
            for phone_el in aff_el.xpath('./phone'):
                phone = element_text(phone_el)
                if phone:
                    yield JatsFieldValue(text=phone, field_name=JatsFieldNames.PHONE)
            # Emit a bulk address value BEFORE individual sub-fields so that commas
            # between city and country also get the AUTHOR_AFF_ADDR sub-field label
            # (individual city/country sub-fields overwrite their own tokens afterward).
            addr_texts = _aff_addr_parts(aff_el)
            if addr_texts:
                yield JatsFieldValue(
                    text=' '.join(addr_texts),
                    field_name=JatsFieldNames.AUTHOR_AFF,
                    sub_field_name=JatsSubFieldNames.AUTHOR_AFF_ADDR,
                )
            yield from _iter_sub_field_values(
                aff_el, JatsFieldNames.AUTHOR_AFF, _AFF_SUB_FIELDS
            )

        # The notes first, and the contacts after them: a corresponding-author
        # note is the email with a label in front of it, and whichever is
        # matched last is the label the tokens keep.  The note has none of its
        # own, so matched last it takes the email's away.
        yield from self._iter_author_note_values(root)

        yield from self._iter_front_contact_values(root)

        yield from self._iter_self_citation_values(root)

        yield from self._iter_reviewer_values(root)

        yield from self._iter_front_identifier_values(root)

        yield from self._iter_publication_date_values(root)
        yield from self._iter_history_values(root)

        yield from self._iter_front_notes_values(root)

        for el in root.xpath('front/article-meta/fpage | front/article-meta/lpage'):
            text = element_text(el)
            if text:
                yield JatsFieldValue(text=text, field_name=JatsFieldNames.PAGE_NO)

    # ── Body ──────────────────────────────────────────────────────────────────

    def _iter_body_values(self, root: etree._Element) -> Iterator[JatsFieldValue]:
        body = root.find('body')
        if body is None:
            return
        # Build document-order index so that section titles, paragraphs, figures,
        # and tables are yielded interleaved as they appear in the XML, not grouped
        # by type.  If section titles are all emitted first the aligner's
        # body_content_end advances past the early paragraphs before they are matched.
        position: Dict[etree._Element, int] = {el: i for i, el in enumerate(root.iter())}
        entries: List[Tuple[int, JatsFieldValue]] = []
        labelled = LabelledSections.of(root)

        for el in body.xpath('.//sec/title'):
            text = element_text(el)
            if text:
                entries.append((position[el], JatsFieldValue(
                    text=text,
                    field_name=labelled.title_field(
                        el, JatsFieldNames.BODY_SECTION_TITLE
                    ))))

        paragraphs = body.xpath(
            './/p[not(ancestor::fig) and not(ancestor::table-wrap)]'
        )
        title_page = _get_title_page_repeated_in_the_body(root, paragraphs)
        for el in paragraphs:
            text = element_text(el)
            if text and el not in title_page:
                entries.append((position[el], JatsFieldValue(
                    text=text,
                    field_name=labelled.paragraph_field(
                        el, JatsFieldNames.BODY_SECTION_PARAGRAPH
                    ))))

        for el in body.xpath('.//fig'):
            children = el.xpath('./label') + el.xpath('./caption')
            text = (element_text(el) if not children
                    else ' '.join(element_text(c) for c in children if element_text(c)))
            if text:
                entries.append((position[el], JatsFieldValue(
                    text=text, field_name=JatsFieldNames.BODY_FIGURE)))

        for el in body.xpath('.//table-wrap'):
            entries.extend(_iter_table_values(el, position))

        for _, fv in sorted(entries):
            yield fv

    def _iter_floats_group_values(self, root: etree._Element) -> Iterator[JatsFieldValue]:
        """Yield the captions of floats JATS holds at the end of the document.

        `<floats-group>` is where a publisher puts tables and figures that print
        after the reference list rather than beside the text that cites them.
        Nothing else reads it, so its pages -- seventeen of them on one document,
        and some share of 49 of 50 scielo documents -- had no field to align
        against and fell to the `<body>` sink.

        Only the label and caption are taken, as the body path does, because the
        cells of a table do not align as running text.  That is enough: the
        caption anchors the float, and the deriver's gap merge carries `<annex>`
        over the rest of it and on to the end of the document.
        """
        floats_group = root.find('floats-group')
        if floats_group is None:
            return
        position: Dict[etree._Element, int] = {el: i for i, el in enumerate(root.iter())}
        entries: List[Tuple[int, JatsFieldValue]] = []
        for xpath, field_name in (
            ('.//fig', JatsFieldNames.FLOAT_FIGURE),
            ('.//table-wrap', JatsFieldNames.FLOAT_TABLE),
        ):
            for el in floats_group.xpath(xpath):
                children = el.xpath('./label') + el.xpath('./caption')
                text = (element_text(el) if not children
                        else ' '.join(element_text(c) for c in children if element_text(c)))
                if text:
                    entries.append((position[el], JatsFieldValue(
                        text=text, field_name=field_name)))
        for _, fv in sorted(entries):
            yield fv

    # ── Back matter ───────────────────────────────────────────────────────────

    def _iter_back_values(self, root: etree._Element) -> Iterator[JatsFieldValue]:
        yield from self._iter_back_narrative_values(root)
        yield from self._iter_back_reference_values(root)

    def _iter_back_narrative_values(  # pylint: disable=too-many-branches
        self, root: etree._Element
    ) -> Iterator[JatsFieldValue]:
        position: Dict[etree._Element, int] = {el: i for i, el in enumerate(root.iter())}
        entries: List[Tuple[int, JatsFieldValue]] = []

        # A publisher files a funding statement under `<ack>` and lets its title
        # say so, and the title is the better evidence of the two.
        for ack in root.xpath('//ack'):
            for el in ack.xpath('.//title'):
                text = element_text(el)
                if text:
                    entries.append((position[el], JatsFieldValue(
                        text=text, field_name=TITLE_FIELD_BY_KIND[_ack_kind(ack, el)])))
            for el in ack.xpath('.//p'):
                kind = _ack_kind(ack, el)
                field_name = PARAGRAPH_FIELD_BY_KIND[kind]
                if _is_the_statements_own_name(element_text(el), field_name):
                    field_name = TITLE_FIELD_BY_KIND[kind]
                # The heading again, where the publisher wrote it into the
                # prose as well as into the section's title, which is how a
                # page comes to print it twice over.
                text = (
                    statement_text(el) if field_name in _LEAD_IN_FIELDS
                    else element_text(el)
                )
                if text:
                    entries.append((position[el], JatsFieldValue(
                        text=text, field_name=field_name)))

        for el in root.xpath('//app-group/title'):
            text = element_text(el)
            if text:
                entries.append((position[el], JatsFieldValue(
                    text=text, field_name=JatsFieldNames.APPENDIX_GROUP_TITLE)))

        for el in root.xpath('//app'):
            text = element_text(el)
            if text:
                entries.append((position[el], JatsFieldValue(
                    text=text, field_name=JatsFieldNames.APPENDIX)))

        # A data-availability section is back matter the model has its own label
        # for, so it is taken out of the generic sweep rather than labelled
        # `<annex>` with everything else that follows the body.
        labelled = LabelledSections.of(root)

        for el in root.xpath('back//sec//title | back//fn//bold'):
            text = element_text(el)
            if text and labelled.claims(el) and (el.tag != 'bold' or is_bold_heading(el)):
                entries.append((position[el], JatsFieldValue(
                    text=text, field_name=labelled.title_field(el, ''))))

        for el in root.xpath('back//sec//p | back//fn//p'):
            if not labelled.claims(el) or is_bold_heading(el):
                continue
            field_name = labelled.paragraph_field(el, '')
            if _is_the_statements_own_name(element_text(el), field_name):
                field_name = labelled.title_field(el, '')
            # A footnote states its kind in bold at the head of the paragraph as
            # often as in a paragraph of its own, and either way the page prints
            # it as a lead-in rather than as part of the statement -- for the two
            # statements the header model has a label for.  For the rest the
            # whole paragraph is the value, because what the value does there is
            # place a region: without its lead-in, one ethics statement is left
            # as its approval number and matches the methods sentence quoting it.
            text = (
                statement_text(el) if field_name in _LEAD_IN_FIELDS
                else element_text(el)
            )
            if text:
                entries.append((position[el], JatsFieldValue(
                    text=text, field_name=field_name)))

        for el in root.xpath('back//sec[not(ancestor::ack)]/title'):
            text = element_text(el)
            if text and not labelled.claims(el):
                entries.append((position[el], JatsFieldValue(
                    text=text, field_name=JatsFieldNames.BACK_SECTION_TITLE)))

        for el in root.xpath(
            'back//sec[not(ancestor::ack)]/p[not(ancestor::ack)]'
            ' | back//p[not(ancestor::sec) and not(ancestor::ack)]'
        ):
            text = element_text(el)
            if text and not labelled.claims(el):
                entries.append((position[el], JatsFieldValue(
                    text=text, field_name=JatsFieldNames.BACK_SECTION_PARAGRAPH)))

        for _, fv in sorted(entries):
            yield fv

    def _iter_back_reference_values(self, root: etree._Element) -> Iterator[JatsFieldValue]:
        for el in root.xpath('back/ref-list/title'):
            text = element_text(el)
            if text:
                yield JatsFieldValue(
                    text=text, field_name=JatsFieldNames.REFERENCE_LIST_TITLE
                )

        for ref_el in root.xpath('back/ref-list/ref'):
            text = _reference_parent_text(ref_el)
            if text:
                yield JatsFieldValue(text=text, field_name=JatsFieldNames.REFERENCE)
            yield from _iter_reference_author_values(ref_el, JatsFieldNames.REFERENCE)
            yield from _iter_sub_field_values(
                ref_el, JatsFieldNames.REFERENCE, _REFERENCE_SUB_FIELDS
            )

    # ── Sub-articles (ORE peer-review reports, etc.) ──────────────────────────

    def _iter_sub_article_values(self, root: etree._Element) -> Iterator[JatsFieldValue]:
        """Yield the content of each `<sub-article>` under the field it is.

        A peer-review report is the SUB_ARTICLE field, which segmentation labels
        `<review>`: ORE files each report as a sub-article, and taking its
        content in document order maps those pages to the region.

        A translation is not.  It is the article again in another language, and
        a journal prints both in one PDF, so its title, its argument and its
        reference list are the article's own fields -- labelling them `<review>`
        teaches a model that a translated article is peer review.
        """
        position: Dict[etree._Element, int] = {el: i for i, el in enumerate(root.iter())}
        entries: List[Tuple[int, JatsFieldValue]] = []

        for sub_article in root.xpath('.//sub-article'):
            if sub_article.get('article-type') == 'translation':
                entries.extend(_iter_translation_values(sub_article, position))
                continue
            for el in sub_article.xpath('.//title | .//p'):
                text = element_text(el)
                if text:
                    entries.append((position[el], JatsFieldValue(
                        text=text, field_name=JatsFieldNames.SUB_ARTICLE)))
            for el, text in _iter_sub_article_stub_texts(sub_article):
                entries.append((position[el], JatsFieldValue(
                    text=text, field_name=JatsFieldNames.SUB_ARTICLE, exact_only=True)))

        for _, fv in sorted(entries, key=lambda entry: entry[0]):
            yield fv
