# pylint: disable=too-many-lines
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import (
    Dict, FrozenSet, Iterable, Iterator, List, NamedTuple, Optional, Protocol, Sequence, Set,
    Tuple
)

from sciencebeam_alignment.align import LocalSequenceMatcher, SimpleScoring

from sciencebeam_parser.document.layout_document import (
    LayoutDocument, LayoutLine, LayoutToken,
)
from sciencebeam_parser.training.jats.annotated_document import JatsAnnotatedLayoutDocument
from sciencebeam_parser.training.jats.field_extractor import JatsFieldValue
from sciencebeam_parser.training.jats.field_vocab import (
    SEGMENTATION_LABEL_BY_FIELD,
    JatsFieldNames,
    JatsSubFieldNames,
)
from sciencebeam_parser.training.jats.segmentation import (
    get_amendments_box_line_ids,
    get_cover_page_line_ids,
    get_lines_in_printed_order,
    get_page_furniture_line_ids,
    get_side_column_line_ids
)
from sciencebeam_parser.training.jats.text_normalizer import (
    normalize_for_alignment,
    starts_with_a_combining_mark,
)


LOGGER = logging.getLogger(__name__)

_NO_TOKEN_INDEX = -1


class _TokenStarts(Protocol):
    """What the tail extension needs: the text, and where its tokens begin."""

    haystack: str

    def is_token_start(self, pos: int) -> bool:
        ...


# Fields whose matches establish the document region boundary (end of front matter).
# Body content is searched from the end of the last anchor match, so that front-matter
# fields which false-match citations late in the document do not push the search start
# past the actual body position.
# What an affiliation does not take from: the byline it is printed under.
_BYLINE_FIELDS: FrozenSet[str] = frozenset({JatsFieldNames.AUTHOR})

_ANCHOR_FIELDS: FrozenSet[str] = frozenset({
    JatsFieldNames.TITLE,
    JatsFieldNames.ABSTRACT,
})

# A data-availability section is one run of consecutive values, so each of them
# can be searched from where the previous one landed.  The section's own values
# are what place it; the fallback floor below is the end of the abstract, which
# on a paper whose front matter continues past it would otherwise let a value
# naming the article match the "how to cite" line on page one.
_AVAILABILITY_FIELDS: FrozenSet[str] = frozenset({
    JatsFieldNames.AVAILABILITY_SECTION_TITLE,
    JatsFieldNames.AVAILABILITY_SECTION_PARAGRAPH,
})
_FRONT_MATTER_BUFFER = 2000

# What the front matter prints after the abstract rather than before it, and
# further on than its bound reaches: the citation a renderer composes is set on
# the second or the third page, where the front-matter window is the abstract
# and a buffer.  Searched from the abstract instead, and to the end of the
# document, because which page carries it varies by publisher and by paper.
_AFTER_FRONT_MATTER_FIELDS: FrozenSet[str] = frozenset({
    JatsFieldNames.SELF_CITATION,
})

# What the front matter prints more than once, and is labelled wherever it
# prints: a preprint server sets the article's identifier in its version history
# and again in the citation the renderer composes.  GROBID's header corpus
# labels a repeated identifier the same way, on 38 of its 835 documents.
_REPEATED_FRONT_MATTER_FIELDS: FrozenSet[str] = frozenset({
    JatsFieldNames.DOI,
    JatsFieldNames.PUBLICATION_DATE,
})

# What the front matter prints more than once and is labelled wherever it
# prints there, as against anywhere in the document.  A correspondence block
# repeats an author's address under their name, and the page says it again
# beside the byline.  GROBID's own header corpus is of two minds about this:
# four of its 837 documents label the same address twice and three leave the
# second one background, which is too few either way to be a convention, so
# this follows the reviews of our own corpus, which ask for both.
#
# A keyword line is here for a different reason.  A page prints one per
# language and GROBID labels every one of them: all 43 of its documents
# carrying more than one keyword run carry a run per language.  Where the terms
# are technical names that do not translate the two lines read alike, and the
# deposit then declares a single `kwd-group` for what the page sets twice, so
# the second line is the one left background.
#
# To the end of the front matter rather than of the document, because an
# address is printed again in a reference list and in a peer review report, and
# neither of those is this article's correspondence.
_REPEATED_IN_FRONT_MATTER_FIELDS: FrozenSet[str] = frozenset({
    JatsFieldNames.EMAIL,
    JatsFieldNames.KEYWORDS,
})

# The notes that are matched so the region reads their lines as front matter
# and carry no label of their own.  GROBID labels the name printed inside a
# correspondence note as a byline, so a name is looked for inside one.
_UNLABELLED_NOTE_FIELDS: FrozenSet[str] = frozenset({
    JatsFieldNames.AUTHOR_NOTES,
    JatsFieldNames.ARTICLE_NOTES,
    JatsFieldNames.CORRESPONDENCE,
})

# What a correspondence block declares, which belongs inside the block and
# nowhere else.  An institution it names is often the one a byline already
# carries, so a search of the whole region finds the byline's printing, which
# another field is holding, and the block's own is left background.
_CORRESP_FIELDS: FrozenSet[str] = frozenset({
    JatsFieldNames.CORRESP_AFF,
    JatsFieldNames.CORRESP_ADDRESS,
    JatsFieldNames.CORRESP_PHONE,
})

# The author block's fields, which the JATS declares once per author and the
# page prints once per author: three authors of one institute each carry the
# same affiliation, and the page sets it under each of their names.  A second
# value saying what the first one said is a second printing, so it is looked for
# after the first rather than where the first already is.
_PER_AUTHOR_FIELDS: FrozenSet[str] = frozenset({
    JatsFieldNames.AUTHOR_AFF,
    JatsFieldNames.EMAIL,
    JatsFieldNames.ORCID,
})

# The declarations a publisher files in the back matter and may print in the
# front, which is where these two corpora's preprint servers print them: after
# the affiliations and before the abstract, in the block of metadata the first
# pages end with.
_FRONT_PRINTED_STATEMENT_FIELDS: FrozenSet[str] = frozenset({
    JatsFieldNames.CONFLICT_SECTION_TITLE,
    JatsFieldNames.CONFLICT_SECTION_PARAGRAPH,
    JatsFieldNames.CONTRIBUTION_SECTION_TITLE,
    JatsFieldNames.CONTRIBUTION_SECTION_PARAGRAPH,
    JatsFieldNames.FUNDING_SECTION_TITLE,
    JatsFieldNames.FUNDING_SECTION_PARAGRAPH,
})

# When the "Keywords" section header is matched, individual keyword values are searched
# from that position forward rather than from position 0.  Without this, short common
# keywords ("confidence", "Bayesian") false-match in the title or abstract.
_KEYWORDS_SECTION_ANCHOR_FIELDS: FrozenSet[str] = frozenset({JatsFieldNames.KEYWORDS_TITLE})
_KEYWORDS_FIELDS: FrozenSet[str] = frozenset({JatsFieldNames.KEYWORDS})

# What the first page carries besides the title and abstract.  The abstract is
# what bounds their window; where it does not match, they still belong at the
# front, so they search from the start of the document rather than following the
# cursor into the body.
_FRONT_MATTER_FIELDS: FrozenSet[str] = frozenset({
    JatsFieldNames.AUTHOR,
    JatsFieldNames.AUTHOR_AFF,
    JatsFieldNames.AUTHOR_NOTES,
    JatsFieldNames.CORRESPONDENCE,
    JatsFieldNames.COPYRIGHT,
    JatsFieldNames.FUNDING,
    JatsFieldNames.MANUSCRIPT_TYPE,
    JatsFieldNames.KEYWORDS,
    JatsFieldNames.KEYWORDS_TITLE,
    JatsFieldNames.EMAIL,
    JatsFieldNames.ORCID,
    JatsFieldNames.DOI,
    JatsFieldNames.PUBLICATION_DATE,
    # A declaration the publisher files as a note is printed with the front
    # matter, which on these corpora is before the abstract rather than after
    # the body: searched from the body floor, the page had already printed it.
    JatsFieldNames.CONFLICT_NOTE,
    JatsFieldNames.CONTRIBUTION_NOTE,
    # The panel naming the reviewers is set beside the front matter, so a
    # reviewer belongs at the front however far down the page the panel runs.
    JatsFieldNames.REVIEWER,
    JatsFieldNames.REVIEWER_AFF,
})

# How far the front matter reaches, which is as far as the last value of it that
# has been found.  The abstract is what first says so: the fields above are then
# confined to [0, front_matter_end + _FRONT_MATTER_BUFFER] so they cannot
# false-match a citation printed later in the document, and authors, which
# precede the abstract on the page but follow it in the JATS, are looked for at
# the front rather than from where the abstract left the cursor.
#
# And every value of it found inside that window says the front matter reaches
# at least that far, which is what keeps the bound from being a fixed distance:
# `ore` prints a thousand characters of front matter on the page after the
# abstract, and a buffer measured from the abstract alone covers them only while
# nothing moves.  Each value can carry the bound one buffer further and only
# from inside it, so the evidence is what extends it.
_FRONT_MATTER_END_FIELDS: FrozenSet[str] = _FRONT_MATTER_FIELDS | {
    JatsFieldNames.ABSTRACT,
}
# Where the abstract ended, which is a different fact and the one a floor wants:
# the citation the renderer composes is printed after the abstract, and the
# keywords after the heading above them.  Measured against the reach instead,
# each would be looked for after every other value of the front matter, which on
# `ore` is past where the page prints it.
_ABSTRACT_END_FIELDS: FrozenSet[str] = frozenset({JatsFieldNames.ABSTRACT})

# Fields that appear after the front matter region. They search from the body floor
# (end of last anchor match) rather than from the global last_match_end.
_BODY_CONTENT_FIELDS: FrozenSet[str] = frozenset({
    JatsFieldNames.BODY_SECTION_TITLE,
    JatsFieldNames.BODY_SECTION_PARAGRAPH,
    JatsFieldNames.BODY_FIGURE,
    JatsFieldNames.BODY_TABLE,
    # A float prints with the body or after it, never inside the front matter.
    # Unconstrained, a table caption matches a sentence of the abstract and the
    # majority vote hands that line to the body.
    JatsFieldNames.FLOAT_FIGURE,
    JatsFieldNames.FLOAT_TABLE,
    JatsFieldNames.ACK_SECTION_TITLE,
    JatsFieldNames.ACK_SECTION_PARAGRAPH,
    JatsFieldNames.APPENDIX_GROUP_TITLE,
    JatsFieldNames.APPENDIX,
    JatsFieldNames.BACK_SECTION_TITLE,
    JatsFieldNames.BACK_SECTION_PARAGRAPH,
    JatsFieldNames.AVAILABILITY_SECTION_TITLE,
    JatsFieldNames.AVAILABILITY_SECTION_PARAGRAPH,
    JatsFieldNames.CONTRIBUTION_SECTION_TITLE,
    JatsFieldNames.CONTRIBUTION_SECTION_PARAGRAPH,
    JatsFieldNames.CONFLICT_SECTION_TITLE,
    JatsFieldNames.CONFLICT_SECTION_PARAGRAPH,
    JatsFieldNames.FUNDING_SECTION_TITLE,
    JatsFieldNames.FUNDING_SECTION_PARAGRAPH,
    JatsFieldNames.BACK_FOOTNOTE,
})

# Reference fields use a dedicated floor so that appendix/body content matched
# after the reference section cannot push body_content_end past the references.
# reference_list_title anchors the search; references then advance reference_floor
# incrementally.  Without this separation, body content from mathematical appendices
# (which may physically appear after references in the PDF) would advance
# body_content_end past all reference positions.
_REFERENCE_ANCHOR_FIELDS: FrozenSet[str] = frozenset({
    JatsFieldNames.REFERENCE_LIST_TITLE,
})
_REFERENCE_FIELDS: FrozenSet[str] = frozenset({
    JatsFieldNames.REFERENCE,
})

# Fields that appear entirely after the main body and reference sections
# (e.g. ORE peer-review sub-articles).  Searched from last_match_end rather than
# from the front-matter window, preventing author-response text (which often quotes
# the paper verbatim) from overwriting body / figure tokens via the global fallback.
_POST_BODY_FIELDS: FrozenSet[str] = frozenset({
    JatsFieldNames.SUB_ARTICLE,
})

# How many post-body values may search the whole region before the rest fall back
# to the cursor.  Searching from a floor costs O(region x needle) for a value the
# exact prefilter misses, and there are thousands per document: unbounded, the
# worst document cost more than the other thirty-eight together.  A region label
# does not need them all -- these place the region, and the gap merge in the
# segmentation deriver carries it to the end of the document.
_POST_BODY_MAX_WIDE_SEARCHES = 200

# Reserved key in the post-body text-end map, counting the wide searches spent.
_WIDE_SEARCH_BUDGET_KEY = '\x00wide-search-budget'

# Smith-Waterman scoring: match=2, mismatch=-1, gap=-1
_SCORING = SimpleScoring(match_score=2, mismatch_score=-1, gap_score=-1)

# Window size limits to keep LocalSequenceMatcher fast (O(window * needle))
_DEFAULT_MIN_WINDOW = 2000
_WINDOW_NEEDLE_MULTIPLIER = 6
# Each window overlaps the last by the needle's length, so a value straddling a
# boundary is still found whole in the next one.  Where the needle is longer than
# the window there is no such boundary to cover, and this is the share of a window
# the search advances by instead.
_MIN_WINDOW_STRIDE_RATIO = 2
# Slack beyond the needle, for the punctuation and line breaks the page sets in it.
_WINDOW_OVERLAP_BUFFER = 20

# Sub-field containment buffer: search sub-fields this many chars beyond the parent's
# matched range.  Keeps short sub-field values (e.g. "USA", "2020") from matching
# identical text elsewhere in the document.
_SUB_FIELD_PARENT_BUFFER = 200
# Pure-number labels precede the JATS parent text; this extends the search backward.
_SUB_FIELD_PARENT_PRE_BUFFER = 20
# Digit-prefix labels (e.g. "1-") may also precede the parent match start because SW
# aligns the parent by skipping the label digit, leaving p_start at the suffix char.
# A small buffer is enough — single-digit + space = 2 chars.
_SUB_FIELD_LABEL_DIGIT_PRE_BUFFER = 3
# Author names appear before the title/journal anchor text that SW latches onto.
# When the JATS given-names are initials ("RC") but the PDF has "R. C." (each initial
# as a separate token), the run of gaps makes SW skip the author prefix entirely and
# start the parent match at the title.  200 chars covers long multi-author lists too.
_SUB_FIELD_REFERENCE_AUTHOR_PRE_BUFFER = 200
# Identifier sub-fields (DOI, PMID, PMCID) are the only ones that appear in a URL tail
# AFTER the parent match text.  Their match ends advance the backward-search floor so
# the next reference's author search cannot reach back into the URL.
_REFERENCE_IDENTIFIER_SUB_FIELDS = frozenset({
    JatsSubFieldNames.REFERENCE_DOI,
    JatsSubFieldNames.REFERENCE_PMID,
    JatsSubFieldNames.REFERENCE_PMCID,
})

# Anchor+chain labelling strategy:
# Smith-Waterman produces many tiny (1–4 char) matching blocks while traversing
# interleaved sidebar content.  Those blocks must not cause sidebar tokens to be
# labelled.  We use two constants:
#
#   _MIN_ANCHOR_BLOCK_SIZE: a block is an "anchor" only if it is at least this
#     many characters long.  Sidebar words are almost never exact multi-word
#     substrings of the abstract/keywords needle, so their SW blocks stay small.
#
#   _MAX_HAYSTACK_GAP_TO_FILL: a small (non-anchor) block is included only if it
#     starts within this many characters of the previous *included* block end.
#     This fills legitimate intra-field gaps (e.g. the 2-char comma gap between
#     "confidence, bayesian," and "ddm") without re-entering a sidebar whose
#     last anchor lies hundreds of chars earlier.
#
# Fallback: when a field value produces NO anchor blocks at all (the entire text
# is shorter than _MIN_ANCHOR_BLOCK_SIZE), every block is labelled so short
# fields are never silently dropped.
# A sub-field that is a search device rather than a label of its own: where the
# citation appeared is looked for inside the citation, because every running
# foot of the page carries the same words, and once found it is part of the
# citation like the names and the title are.
_SEARCH_ONLY_SUB_FIELDS = frozenset({
    JatsSubFieldNames.SELF_CITATION_SOURCE,
})

_MIN_ANCHOR_BLOCK_SIZE = 5
_MAX_HAYSTACK_GAP_TO_FILL = 3
# Maximum number of non-author tokens permitted between two author spans before
# the gap fill gives up.  Covers up to ~5 initials with periods and separators.
_MAX_AUTHOR_GAP_TOKENS = 10

# Type alias for the return value of _fuzzy_match_field_value:
#   (abs_start, abs_end, [(block_start, block_end), ...])
_MatchResult = Tuple[int, int, List[Tuple[int, int]]]

# What a value can open with that an alignment drops: the punctuation the
# deposit writes against the word and the page sets apart from it.
_PUNCTUATION_IN_FRONT = re.compile(r'^[^\w\s]+')

# How far in front of its match the opening of a value can lie: the space the
# extraction leaves between two tokens and nothing more.
_MAX_OPENING_GAP = 1

# When a parent REFERENCE match fails at the primary threshold (0.8), retry at this
# lower value.  JATS author initials may be concatenated ("CA") while the PDF expands
# them ("C. A."), and institutional refs can omit boilerplate text that pads the needle
# without appearing in the PDF reference list.  0.55 is sufficient to capture truncated
# PDF references (e.g. a ref whose year/volume/URL are absent, giving quality ~0.60)
# while rejecting genuinely absent ones.
_REFERENCE_PARENT_MIN_THRESHOLD = 0.55

# Who reviewed the article, and where they work.  Both are looked for in the
# panel the page sets beside the front matter and nowhere else: the reports
# themselves name the same people at the end of the document, and a value that
# reached them would take the review region into the header.
_PANEL_FIELDS: FrozenSet[str] = frozenset({
    JatsFieldNames.REVIEWER,
    JatsFieldNames.REVIEWER_AFF,
})

# What a reviewer's affiliation may be matched at.  The panel drops a part the
# deposit carries -- `Example Institute, Exampleton, East, Exampleland` is set as
# `Example Institute, Exampleton, Exampleland` -- which costs two fifths of the match
# and leaves it at 0.60 on the documents measured.  The lower bar is the one a
# reference's parent already takes, for the reason it takes it: the page prints
# the value with parts of it missing, and the range it is looked for in is
# narrow enough that a worse match has nowhere to land.
_PANEL_MIN_THRESHOLD = _REFERENCE_PARENT_MIN_THRESHOLD


@dataclass
class AlignmentConfig:
    threshold: float = 0.8
    max_window: int = 8000


class _TokenIndex:
    """Flat character-level haystack built from all layout tokens.

    Tracks which character offset belongs to which token so that a match
    range [a, b) in the haystack can be mapped back to a set of tokens.

    Line-break hyphens are removed and the two word halves concatenated so
    that tokens ["hyphen", "-"] at end of line followed by ["ation"] at the
    start of the next line appear as "hyphenation" in the haystack, matching
    the unhyphenated form found in the JATS source text.
    """

    def __init__(
        self,
        tokens: List[LayoutToken],
        skip_tokens: Optional[Set[int]] = None,
        no_space_after: Optional[Set[int]] = None,
        order: Optional[Sequence[int]] = None,
    ) -> None:
        self.tokens = tokens
        if skip_tokens is None:
            skip_tokens = set()
        if no_space_after is None:
            no_space_after = set()
        parts: List[str] = []
        token_index_at: List[int] = []

        for tok_idx in (range(len(tokens)) if order is None else order):
            token = tokens[tok_idx]
            if tok_idx in skip_tokens:
                continue
            norm = normalize_for_alignment(token.text)
            if not norm:
                continue
            for _ in norm:
                token_index_at.append(tok_idx)
            parts.append(norm)
            if tok_idx not in no_space_after:
                parts.append(' ')
                token_index_at.append(_NO_TOKEN_INDEX)

        self.haystack = ''.join(parts)
        self._token_index_at = token_index_at
        self._skip_tokens = skip_tokens
        # Where the page's own furniture lies in the haystack, as character
        # ranges.  Set by _build_token_index; empty means nothing is skipped.
        self.furniture_ranges: List[Tuple[int, int]] = []
        # Where the page sets a column beside the one the article runs down.
        self.side_column_ranges: List[Tuple[int, int]] = []
        # Where a publisher's cover page lies, which no value of the article's
        # own is searched in.
        self.cover_ranges: List[Tuple[int, int]] = []
        # Where the box a revised article says what changed in lies, which only
        # the note that box is may be looked for in.
        self.amendments_ranges: List[Tuple[int, int]] = []

    def get_token_char_ranges(self, token_indices: Set[int]) -> List[Tuple[int, int]]:
        """The haystack covered by those tokens, merged into contiguous runs."""
        ranges: List[Tuple[int, int]] = []
        start: Optional[int] = None
        end: Optional[int] = None
        for pos, tok_idx in enumerate(self._token_index_at):
            if tok_idx in token_indices:
                if start is None:
                    start = pos
                end = pos + 1
                continue
            # The space between two of these tokens is theirs as much as the
            # tokens are: counted as content it leaves a gap the width of the
            # run, which is what a value printed around it would have to cross.
            if tok_idx == _NO_TOKEN_INDEX and start is not None:
                continue
            if start is not None and end is not None:
                ranges.append((start, end))
            start = None
            end = None
        if start is not None and end is not None:
            ranges.append((start, end))
        return ranges

    def tokens_in_range(self, start: int, end: int) -> List[LayoutToken]:
        seen: Set[int] = set()
        result_indices: List[int] = []
        for i in range(start, min(end, len(self._token_index_at))):
            tok_idx = self._token_index_at[i]
            if tok_idx != _NO_TOKEN_INDEX and tok_idx not in seen:
                seen.add(tok_idx)
                result_indices.append(tok_idx)
        # Include bare end-of-line hyphen tokens (skip_tokens) whose preceding
        # word token was collected.  These hyphens are invisible in the haystack
        # but are physically part of the hyphenated word and should carry the
        # same label as the surrounding tokens.
        if self._skip_tokens:
            filled: List[int] = []
            added_skips: Set[int] = set()
            for tok_idx in result_indices:
                filled.append(tok_idx)
                next_idx = tok_idx + 1
                if next_idx in self._skip_tokens and next_idx not in added_skips:
                    filled.append(next_idx)
                    added_skips.add(next_idx)
            result_indices = filled
        return [self.tokens[i] for i in result_indices]

    def is_token_start(self, pos: int) -> bool:
        """Return True if pos is the first character of a layout token (not mid-token)."""
        if pos <= 0:
            return True
        if pos >= len(self._token_index_at):
            return False
        return self._token_index_at[pos - 1] != self._token_index_at[pos]

    def is_in_token(self, pos: int) -> bool:
        """Return True if pos is within a token (not a space between tokens)."""
        if pos < 0 or pos >= len(self._token_index_at):
            return False
        return self._token_index_at[pos] != _NO_TOKEN_INDEX

    def is_token_boundary_after(self, pos: int) -> bool:
        """Return True if the character at pos is the last in its token (or pos is past end)."""
        if pos >= len(self._token_index_at):
            return True
        if not self.is_in_token(pos):
            return True
        next_pos = pos + 1
        if next_pos >= len(self._token_index_at):
            return True
        return self._token_index_at[pos] != self._token_index_at[next_pos]


def _build_token_index(  # pylint: disable=too-many-locals
    layout_document: LayoutDocument,
    keep_line_ids: Optional[Set[int]] = None,
) -> _TokenIndex:
    """The haystack every value is searched in.

    `keep_line_ids` narrows it to one region's lines, which is how a value
    printed around an interruption can be looked for without the interruption
    in the way.  The lines left out stay in `all_tokens`, so a match still maps
    back to the document's own tokens.
    """
    all_tokens: List[LayoutToken] = []
    skip_tokens: Set[int] = set()
    no_space_after: Set[int] = set()
    # Where the page's own furniture sits, so that a reference printed around it
    # can be matched as though it were not there.  The haystack keeps it: taking
    # it out would join what printed either side of it for every value, and a
    # body paragraph or an affiliation would then match straight across the gap.
    # Only the window a reference is searched in drops it, in
    # _fuzzy_search_in_window.
    furniture_line_ids = get_page_furniture_line_ids(layout_document)
    cover_line_ids = get_cover_page_line_ids(layout_document)
    side_column_line_ids = get_side_column_line_ids(layout_document)
    amendments_line_ids = get_amendments_box_line_ids(layout_document)
    furniture_token_indices: Set[int] = set()
    cover_token_indices: Set[int] = set()
    side_column_token_indices: Set[int] = set()
    amendments_token_indices: Set[int] = set()
    token_range_by_line_id: Dict[int, Tuple[int, int]] = {}
    for line in layout_document.iter_all_lines():
        line_tokens: List[LayoutToken] = line.tokens or []
        token_range_by_line_id[id(line)] = (
            len(all_tokens), len(all_tokens) + len(line_tokens)
        )
        if id(line) in furniture_line_ids:
            furniture_token_indices.update(
                range(len(all_tokens), len(all_tokens) + len(line_tokens))
            )
        if id(line) in cover_line_ids:
            cover_token_indices.update(
                range(len(all_tokens), len(all_tokens) + len(line_tokens))
            )
        if id(line) in side_column_line_ids:
            side_column_token_indices.update(
                range(len(all_tokens), len(all_tokens) + len(line_tokens))
            )
        if id(line) in amendments_line_ids:
            amendments_token_indices.update(
                range(len(all_tokens), len(all_tokens) + len(line_tokens))
            )
        outside_region = keep_line_ids is not None and id(line) not in keep_line_ids
        for i, token in enumerate(line_tokens):
            tok_global_idx = len(all_tokens)
            all_tokens.append(token)
            if outside_region:
                skip_tokens.add(tok_global_idx)
                continue
            if i > 0 and starts_with_a_combining_mark(token.text or ''):
                # The accent belongs to the word in front of it, which the font
                # printed without one: joined back on, the page says the word
                # the deposit declares rather than two halves of it.
                no_space_after.add(tok_global_idx - 1)
            if i == len(line_tokens) - 1:
                norm = normalize_for_alignment(token.text)
                if norm == '-':
                    # Bare end-of-line hyphen produced by the PDF tokenizer when
                    # a word is split across lines (e.g. ["hyphen", "-"] then
                    # ["ation"]). Skip the "-" entirely and suppress the trailing
                    # space on the preceding word so the two halves join without a
                    # gap: "hyphen" + "ation" → "hyphenation".
                    skip_tokens.add(tok_global_idx)
                    if i > 0:
                        no_space_after.add(tok_global_idx - 1)
    token_index = _TokenIndex(
        all_tokens, skip_tokens=skip_tokens, no_space_after=no_space_after,
        order=[
            token
            for line in get_lines_in_printed_order(layout_document, furniture_line_ids)
            for token in range(*token_range_by_line_id[id(line)])
        ],
    )
    token_index.furniture_ranges = token_index.get_token_char_ranges(
        furniture_token_indices
    )
    token_index.cover_ranges = token_index.get_token_char_ranges(
        cover_token_indices
    )
    token_index.side_column_ranges = token_index.get_token_char_ranges(
        side_column_token_indices
    )
    token_index.amendments_ranges = token_index.get_token_char_ranges(
        amendments_token_indices
    )
    return token_index


# How much more page than its own length a value may span before the extra
# counts against it.  Line breaks and hyphenation stretch an honest match a
# little; a paragraph claiming the figure caption printed inside it stretches
# it several times over.
_MATCH_SPAN_TOLERANCE = 1.2
# What a value may span when it is asked again over a window every other value's
# answer has been taken out of.  What is left inside it is text nothing accounts
# for, and only the value's own words are labelled from that answer, so the page
# it reaches across costs it less than it does the first time.
_CLEANED_RETRY_SPAN_TOLERANCE = 2.0


def _match_quality(
    matching_blocks: List[Tuple[int, int, int]],
    needle_len: int,
    span_tolerance: float = _MATCH_SPAN_TOLERANCE,
) -> float:
    """How much of the needle was found, against how much page it took to find it.

    Counting only the needle lets a value match its characters scattered over
    any amount of text -- a paragraph claiming the figure caption printed in the
    middle of it -- so the page the match spans but does not account for counts
    against it too.
    """
    if needle_len == 0:
        return 1.0
    blocks = [(ai, size) for ai, _bi, size in matching_blocks if size]
    if not blocks:
        return 0.0
    matched = sum(size for _, size in blocks)
    span = (blocks[-1][0] + blocks[-1][1]) - blocks[0][0]
    return matched / max(needle_len, span / span_tolerance)


def _scan_tail_chars_at_token_starts(
    tail: str,
    scan_start: int,
    token_index: '_TokenStarts',
) -> int:
    """Scan for each char in tail at token-start positions with gaps ≤ _MAX_HAYSTACK_GAP_TO_FILL.

    Returns the absolute position just after the last successfully matched char.
    If no chars can be matched, returns scan_start.  Used to bridge gaps such as
    ". " between dotted initials ("L. Y.") when the needle has "ly".
    """
    pos = scan_start
    end = scan_start
    for char in tail:
        limit = pos + _MAX_HAYSTACK_GAP_TO_FILL + 1
        found = False
        while pos < limit and pos < len(token_index.haystack):
            if token_index.is_token_start(pos) and token_index.haystack[pos] == char:
                end = pos + 1
                pos = end
                found = True
                break
            pos += 1
        if not found:
            break
    return end


def _extend_match_for_needle_tail(
    window: str,
    needle: str,
    window_start: int,
    abs_a_end: int,
    matched_blocks: List[Tuple[int, int, int]],
    abs_block_ranges: List[Tuple[int, int]],
    token_index: Optional['_TokenStarts'] = None,
) -> Tuple[int, List[Tuple[int, int]]]:
    """Greedily extend the SW match to cover any unmatched needle suffix.

    Smith-Waterman terminates when extending the match would not increase the
    score.  A single-character suffix separated from the last block by one or
    two gap characters produces a net-zero extension (e.g. two gap penalties
    cancel one match bonus), so SW stops early.  This function scans forward
    within _MAX_HAYSTACK_GAP_TO_FILL characters of the current match end for
    the first unmatched needle character and appends consecutive matches as an
    extra block, mirroring the pre-anchor fill logic on the other end.

    Example: needle "brockmann d", match ends at "brockmann "; " , d" in the
    haystack has "d" at gap 2, which is within the fill threshold.

    When token_index is provided, a second pass uses _scan_tail_chars_at_token_starts
    to bridge larger gaps between remaining suffix chars (e.g. "l . y ." where
    the needle suffix "ly" needs to hop over ". " to reach "y").
    """
    needle_tail = needle[max(bi + size for _, bi, size in matched_blocks):]
    if not needle_tail:
        return abs_a_end, abs_block_ranges

    win_pos = abs_a_end - window_start
    first_pos = window[win_pos: win_pos + _MAX_HAYSTACK_GAP_TO_FILL + 1].find(needle_tail[0])
    if first_pos == -1:
        return abs_a_end, abs_block_ranges

    tail_start = win_pos + first_pos
    match_count = 0
    for tc in needle_tail:
        if tail_start + match_count >= len(window) or window[tail_start + match_count] != tc:
            break
        match_count += 1

    if not match_count:
        return abs_a_end, abs_block_ranges

    ext_start = window_start + tail_start
    # If chars remain unmatched and a token_index is available, try to bridge gaps
    # to find them at token boundaries (handles ". " gaps between dotted initials).
    if token_index is not None and match_count < len(needle_tail):
        bridge_end = _scan_tail_chars_at_token_starts(
            needle_tail[match_count:], ext_start + match_count, token_index
        )
        if bridge_end > ext_start + match_count:
            return bridge_end, abs_block_ranges + [(ext_start, bridge_end)]

    return ext_start + match_count, abs_block_ranges + [(ext_start, ext_start + match_count)]


def _extend_match_for_needle_head(
    window: str,
    needle: str,
    window_start: int,
    abs_a_start: int,
    matched_blocks: List[Tuple[int, int, int]],
    abs_block_ranges: List[Tuple[int, int]],
    token_index: Optional['_TokenStarts'] = None,
) -> Tuple[int, List[Tuple[int, int]]]:
    """Greedily extend the SW match to cover any unmatched needle prefix.

    The same early stop as the tail, at the other end: a short first piece
    separated from the rest by a gap scores net zero, so the traceback drops it.
    `U.` before `S. Department of Interior`, the `z.` of an address, the first
    initial of `J.A. Example` where the page sets a space after each dot.
    `_extend_match_for_needle_tail` repairs the end of a value; this repairs its
    start.

    Each character of the prefix is looked for at a token's own start, within
    the gap the fill allows, so that the extension takes the piece the page
    prints rather than the tail of the word before it.
    """
    first_matched = min(bi for _, bi, size in matched_blocks if size)
    needle_head = needle[:first_matched]
    if not needle_head:
        return abs_a_start, abs_block_ranges

    position = abs_a_start - window_start
    earliest = position
    for char in reversed(needle_head):
        limit = max(0, position - _MAX_HAYSTACK_GAP_TO_FILL - 1)
        found = False
        while position > limit:
            position -= 1
            if window[position] != char:
                continue
            if token_index is not None and not token_index.is_token_start(
                window_start + position
            ):
                continue
            earliest = position
            found = True
            break
        if not found:
            break
    if earliest == abs_a_start - window_start:
        return abs_a_start, abs_block_ranges

    ext_start = window_start + earliest
    return ext_start, [(ext_start, abs_a_start)] + abs_block_ranges


def _clean_window(
    haystack: str,
    window_start: int,
    window_end: int,
    furniture_ranges: Sequence[Tuple[int, int]],
) -> Tuple[str, List[Tuple[int, int, int]]]:
    """The window with the page's furniture taken out, and how to get back.

    Returns the text and, per surviving run, `(offset in the text, offset in the
    haystack, length)`.  The runs are in order and their offsets increase, so a
    range in the text maps to one or more ranges in the haystack.
    """
    parts: List[str] = []
    segments: List[Tuple[int, int, int]] = []
    cursor = window_start
    cleaned_length = 0
    for furniture_start, furniture_end in furniture_ranges:
        start = max(furniture_start, cursor)
        end = min(furniture_end, window_end)
        if start >= end:
            continue
        if start > cursor:
            parts.append(haystack[cursor:start])
            segments.append((cleaned_length, cursor, start - cursor))
            cleaned_length += start - cursor
        cursor = end
    if cursor < window_end:
        parts.append(haystack[cursor:window_end])
        segments.append((cleaned_length, cursor, window_end - cursor))
    return ''.join(parts), segments


def _map_cleaned_range(
    segments: Sequence[Tuple[int, int, int]], start: int, end: int
) -> List[Tuple[int, int]]:
    """A range of the cleaned text, as the haystack ranges it came from."""
    mapped: List[Tuple[int, int]] = []
    for cleaned_offset, haystack_offset, length in segments:
        piece_start = max(start, cleaned_offset)
        piece_end = min(end, cleaned_offset + length)
        if piece_start < piece_end:
            mapped.append((
                haystack_offset + piece_start - cleaned_offset,
                haystack_offset + piece_end - cleaned_offset,
            ))
    return mapped


class _CleanedTokenView:
    """A token index as the cleaned window sees it.

    `_extend_match_for_needle_tail` asks whether a position starts a token, and
    what character is there.  Both questions are about the page, so they are
    answered from the real index after mapping the position back.
    """

    def __init__(
        self,
        token_index: '_TokenIndex',
        cleaned: str,
        segments: Sequence[Tuple[int, int, int]],
    ) -> None:
        self.haystack = cleaned
        self._token_index = token_index
        self._segments = segments

    def _to_haystack(self, pos: int) -> Optional[int]:
        mapped = _map_cleaned_range(self._segments, pos, pos + 1)
        return mapped[0][0] if mapped else None

    def is_token_start(self, pos: int) -> bool:
        haystack_pos = self._to_haystack(pos)
        if haystack_pos is None:
            return False
        return self._token_index.is_token_start(haystack_pos)


def _fuzzy_search_in_cleaned_window(  # pylint: disable=too-many-locals
    haystack: str,
    needle: str,
    window_start: int,
    window_end: int,
    threshold: float,
    furniture_ranges: Sequence[Tuple[int, int]],
    token_index: Optional['_TokenIndex'] = None,
    span_tolerance: float = _MATCH_SPAN_TOLERANCE,
) -> Optional[_MatchResult]:
    """`_fuzzy_search_in_window` over a window the furniture has been taken out of."""
    cleaned, segments = _clean_window(
        haystack, window_start, window_end, furniture_ranges
    )
    if not cleaned:
        return None
    sm = LocalSequenceMatcher(a=cleaned, b=needle, scoring=_SCORING)
    blocks = sm.get_matching_blocks()
    if _match_quality(blocks, len(needle), span_tolerance) < threshold:
        return None
    matched_blocks = [(ai, bi, size) for ai, bi, size in blocks if size]
    if not matched_blocks:
        return None
    cleaned_end = matched_blocks[-1][0] + matched_blocks[-1][2]
    cleaned_ranges = [(ai, ai + size) for ai, _bi, size in matched_blocks]
    cleaned_view = (
        _CleanedTokenView(token_index, cleaned, segments) if token_index else None
    )
    cleaned_end, cleaned_ranges = _extend_match_for_needle_tail(
        cleaned, needle, 0, cleaned_end, matched_blocks, cleaned_ranges, cleaned_view,
    )
    _, cleaned_ranges = _extend_match_for_needle_head(
        cleaned, needle, 0, matched_blocks[0][0], matched_blocks, cleaned_ranges,
        cleaned_view,
    )
    abs_block_ranges: List[Tuple[int, int]] = []
    for start, end in cleaned_ranges:
        abs_block_ranges.extend(_map_cleaned_range(segments, start, end))
    if not abs_block_ranges:
        return None
    abs_block_ranges.sort()
    return abs_block_ranges[0][0], abs_block_ranges[-1][1], abs_block_ranges


def _fuzzy_search_in_window(  # pylint: disable=too-many-locals
    haystack: str,
    needle: str,
    window_start: int,
    window_end: int,
    threshold: float,
    token_index: Optional['_TokenIndex'] = None,
    furniture_ranges: Optional[Sequence[Tuple[int, int]]] = None,
    span_tolerance: float = _MATCH_SPAN_TOLERANCE,
) -> Optional[_MatchResult]:
    """Try to find `needle` in haystack[window_start:window_end].

    Returns (abs_start, abs_end, [(block_start, block_end), ...]) if quality >=
    threshold, else None.  Block ranges are in absolute haystack coordinates.
    After the SW match, a greedy tail extension fills any unmatched needle
    suffix whose first character falls within _MAX_HAYSTACK_GAP_TO_FILL chars
    of the current match end (mirrors the pre-anchor fill on the trailing side).

    With `furniture_ranges`, the page's own furniture is taken out of the window
    before the match and the result is mapped back.  A running foot printed
    between the two halves of a title is then neither page the match has to span
    nor a gap it has to pay for, and the value reads continuously across the
    break -- while the haystack everything else is matched against is untouched.
    """
    if furniture_ranges:
        return _fuzzy_search_in_cleaned_window(
            haystack, needle, window_start, window_end, threshold, furniture_ranges,
            token_index, span_tolerance,
        )
    window = haystack[window_start:window_end]
    sm = LocalSequenceMatcher(a=window, b=needle, scoring=_SCORING)
    blocks = sm.get_matching_blocks()
    quality = _match_quality(blocks, len(needle), span_tolerance)
    if quality < threshold:
        return None
    matched_blocks = [(ai, bi, size) for ai, bi, size in blocks if size]
    if not matched_blocks:
        return None
    a_start = matched_blocks[0][0] + window_start
    last = matched_blocks[-1]
    a_end = last[0] + last[2] + window_start
    abs_block_ranges: List[Tuple[int, int]] = [
        (ai + window_start, ai + size + window_start)
        for ai, _bi, size in matched_blocks
    ]
    a_end, abs_block_ranges = _extend_match_for_needle_tail(
        window, needle, window_start, a_end, matched_blocks, abs_block_ranges, token_index
    )
    a_start, abs_block_ranges = _extend_match_for_needle_head(
        window, needle, window_start, a_start, matched_blocks, abs_block_ranges,
        token_index
    )
    return a_start, a_end, abs_block_ranges


# A value's opening words, as a pattern that tolerates the punctuation the page
# keeps as separate tokens.  Six words is enough to be distinctive without
# reaching past a line break that may have hyphenated the seventh.
_PROBE_WORDS = 6
_PROBE_MIN_LETTERS = 8
# How far either side of the surrounding anchors a value may still be found.
_EXPECTED_WINDOW_SLACK = 2000


def _value_probe(text: str) -> Optional['re.Pattern']:
    words = re.findall(r'[a-z0-9]+', normalize_for_alignment(text))[:_PROBE_WORDS]
    if sum(len(word) for word in words) < _PROBE_MIN_LETTERS:
        return None
    return re.compile(r'[^a-z0-9]+'.join(re.escape(word) for word in words))


def _value_span(text: str) -> int:
    """How much page a value can take up, allowing for what it is printed with."""
    return len(normalize_for_alignment(text)) * 2 + 200


def _is_reference_parent(fv: JatsFieldValue) -> bool:
    return fv.sub_field_name is None and fv.field_name in _REFERENCE_FIELDS


def _iter_anchor_positions(
    token_index: '_TokenIndex',
    field_values: Sequence[JatsFieldValue],
    config: AlignmentConfig,
) -> Iterator[Tuple[int, int]]:
    """Each value, by index, that has exactly one place it can be.

    Its opening words occur once in the page, and the whole of it matches
    there.  Both halves matter: a title the page breaks across lines can have
    its opening words occur only in the "how to cite" line, which is one
    occurrence of the wrong thing.
    """
    for index, field_value in enumerate(field_values):
        if field_value.sub_field_name is not None:
            continue
        probe = _value_probe(field_value.text)
        if probe is None:
            continue
        found = [match.start() for match in probe.finditer(token_index.haystack)]
        if len(found) != 1:
            continue
        confirmed = _fuzzy_match_field_value(
            token_index, field_value, config,
            search_start=found[0],
            search_end=found[0] + _value_span(field_value.text),
        )
        if confirmed is not None:
            yield index, found[0]


def _longest_increasing(anchors: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """The longest run of anchors whose page order follows the document's.

    An anchor that contradicts the others is a value whose opening words happen
    to be unique somewhere it does not belong, so it is dropped rather than
    allowed to drag the values around it with it.
    """
    if not anchors:
        return []
    best = [1] * len(anchors)
    prior: List[Optional[int]] = [None] * len(anchors)
    for i in range(1, len(anchors)):
        for j in range(i):
            if anchors[j][1] < anchors[i][1] and best[j] + 1 > best[i]:
                best[i], prior[i] = best[j] + 1, j
    index: Optional[int] = max(range(len(anchors)), key=lambda i: best[i])
    out = []
    while index is not None:
        out.append(anchors[index])
        index = prior[index]
    return out[::-1]


class _ExpectedWindow(NamedTuple):
    """Where a value is expected, and on what evidence.

    An anchor window is the value's own confirmed match, which is the strongest
    statement the aligner has about where it is.  A window between two anchors
    is a bound derived from its neighbours, and says only that the value is
    somewhere between them.
    """
    start: int
    end: int
    is_anchor: bool


class _ExpectedPlaces(NamedTuple):
    """Where each value is expected, and where a dropped anchor matched.

    An anchor the order dropped is still a place the whole value matched, and
    a deposit that writes its two titles in the opposite order to the page has
    one of them dropped every time.  Kept apart from the windows, because it
    is not a statement about where the value should be looked for first -- only
    about where it is known to be if nothing else finds it.
    """
    windows: Dict[int, _ExpectedWindow]
    dropped: Dict[int, int]


def _expected_windows(  # pylint: disable=too-many-locals
    token_index: '_TokenIndex',
    field_values: Sequence[JatsFieldValue],
    config: AlignmentConfig,
) -> _ExpectedPlaces:
    """Where each value is expected, from the anchors either side of it."""
    confirmed = list(_iter_anchor_positions(token_index, field_values, config))
    anchors = _longest_increasing(confirmed)
    kept = {index for index, _ in anchors}
    dropped = {
        index: position for index, position in confirmed if index not in kept
    }
    # An anchor is placed at its own position.  Its opening words occur once in
    # the page and the whole of it matches there, so the search has nothing left
    # to decide -- and left to decide it can prefer an earlier, poorer match: the
    # byline on the title page over the correspondence line the value came from.
    windows: Dict[int, _ExpectedWindow] = {
        index: _ExpectedWindow(
            position, position + _value_span(field_values[index].text), True
        )
        for index, position in anchors
    }
    if len(anchors) < 2:
        return _ExpectedPlaces(windows, dropped)
    # Of the rest, only the values that need placing.  A value whose opening
    # words occur nowhere has nothing for a window to choose between; steering
    # it only disturbs what the floors already get right.
    for (before_index, before), (after_index, after) in zip(anchors, anchors[1:]):
        for index in range(before_index + 1, after_index):
            low = max(0, before - _EXPECTED_WINDOW_SLACK)
            high = after + _EXPECTED_WINDOW_SLACK
            # A reference is printed between the references either side of it,
            # so the anchors bound it whether or not its own text is ambiguous.
            # The bound is what it needs: a reference the page interrupts falls
            # below the threshold where it belongs, and an unbounded search then
            # runs on to a copy of the same citation elsewhere in the document.
            if _is_reference_parent(field_values[index]):
                windows[index] = _ExpectedWindow(low, high, False)
                continue
            probe = _value_probe(field_values[index].text)
            if probe is None:
                continue
            spots = [match.start() for match in probe.finditer(token_index.haystack)]
            # Only where the value is ambiguous and one of its occurrences is
            # in the window.  Steering it somewhere its text does not appear
            # would only trade a wrong match for a worse one.
            if len(spots) > 1 and any(low <= spot < high for spot in spots):
                windows[index] = _ExpectedWindow(low, high, False)
    return _ExpectedPlaces(windows, dropped)


def _get_unmasked_segments(
    search_start: int,
    search_end: int,
    masked_ranges: List[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    """Split [search_start, search_end) into segments that don't overlap masked_ranges.

    Masked boundaries are hard: SW runs on each segment independently and
    cannot produce a match that spans across a masked span.
    """
    clipped = sorted(
        (max(m0, search_start), min(m1, search_end))
        for m0, m1 in masked_ranges
        if m0 < search_end and m1 > search_start
    )
    segments: List[Tuple[int, int]] = []
    cur = search_start
    for m_start, m_end in clipped:
        if cur < m_start:
            segments.append((cur, m_start))
        cur = max(cur, m_end)
    if cur < search_end:
        segments.append((cur, search_end))
    return segments


def _is_pure_number(text: str) -> bool:
    return bool(re.fullmatch(r'\d+', text))


_BRACKET_LABEL_RE = re.compile(r'^(\[)(.+)(\])$|^(\()(.+)(\))$')
_LABEL_DIGIT_PREFIX_RE = re.compile(r'^(\d+)(.+)$')

# How far before the first segment start to search for the bracket label inner content.
# Needed because the parent SW match may start at "]" (skipping the preceding "[" and
# the inner number), so the sub-field search range starts after the label tokens.
_BRACKET_LABEL_BACK_BUFFER = 10


def _find_inner_token(
    token_index: _TokenIndex,
    inner: str,
    segments: List[Tuple[int, int]],
) -> Optional[_MatchResult]:
    """Locate `inner` as a standalone token within segments; pure-number fast path."""
    if _is_pure_number(inner):
        return _exact_number_match(token_index, inner, segments)
    haystack = token_index.haystack
    inner_len = len(inner)
    for seg_start, seg_end in segments:
        pos = seg_start
        while pos <= seg_end - inner_len:
            idx = haystack.find(inner, pos, seg_end)
            if idx == -1:
                break
            end = idx + inner_len
            if (token_index.is_in_token(idx)
                    and token_index.is_token_start(idx)
                    and token_index.is_token_boundary_after(end - 1)):
                return (idx, end, [(idx, end)])
            pos = idx + 1
    return None


def _try_bracket_label_match(  # pylint: disable=too-many-locals
    token_index: _TokenIndex,
    needle: str,
    segments: List[Tuple[int, int]],
) -> Optional[_MatchResult]:
    """Match bracket-style labels like [1] or (2) whose tokens are split by the PDF tokeniser.

    When the PDF tokeniser produces three tokens "[", "1", "]" the haystack has
    "[ 1 ]".  Smith-Waterman cannot match "[1]" across those spaces because the
    scoring library's traceback terminates early at gap moves, yielding quality < threshold.

    This function strips the outer brackets, matches the inner content, then extends
    the match range to cover the bracket tokens that immediately surround the hit.
    The search extends _BRACKET_LABEL_BACK_BUFFER chars before the first segment start
    because the parent SW match often begins at "]", leaving "[" and the number before
    its first matched block (and thus outside the nominal search range).
    """
    m = _BRACKET_LABEL_RE.fullmatch(needle)
    if not m:
        return None
    if m.group(1):
        open_b, inner, close_b = m.group(1), m.group(2), m.group(3)
    else:
        open_b, inner, close_b = m.group(4), m.group(5), m.group(6)

    extended = (
        [(max(0, segments[0][0] - _BRACKET_LABEL_BACK_BUFFER), segments[0][1])]
        + list(segments[1:])
    ) if segments else segments

    inner_match = _find_inner_token(token_index, inner, extended)
    if inner_match is None:
        return None

    m_start, m_end, blocks = inner_match
    haystack = token_index.haystack

    # Extend to include adjacent opening bracket token (up to 2 chars before m_start).
    new_start = m_start
    new_blocks: List[Tuple[int, int]] = list(blocks)
    for pos in range(max(0, m_start - 2), m_start):
        if (haystack[pos] == open_b
                and token_index.is_in_token(pos)
                and token_index.is_token_start(pos)):
            new_start = pos
            new_blocks = [(pos, pos + 1)] + new_blocks
            break

    # Extend to include adjacent closing bracket token (up to 2 chars after m_end).
    new_end = m_end
    for pos in range(m_end, min(m_end + 2, len(haystack))):
        if (haystack[pos] == close_b
                and token_index.is_in_token(pos)
                and token_index.is_token_start(pos)):
            new_end = pos + 1
            new_blocks = new_blocks + [(pos, pos + 1)]
            break

    return new_start, new_end, new_blocks


def _try_numeric_prefix_label_match(
    token_index: _TokenIndex,
    label_needle: str,
    segments: List[Tuple[int, int]],
) -> Optional[_MatchResult]:
    """Match labels like "1-" when SW fails because the PDF has "1 -" (space between
    digit and suffix).  Finds the digit prefix as an exact token via _exact_number_match
    then extends the match to cover the immediately adjacent suffix characters."""
    m = _LABEL_DIGIT_PREFIX_RE.match(label_needle)
    if not m:
        return None
    numeric_part, suffix = m.group(1), m.group(2)
    result = _exact_number_match(token_index, numeric_part, segments)
    if result is None:
        return None
    num_start, num_end, num_blocks = result
    haystack = token_index.haystack
    pos = num_end
    while pos < len(haystack) and haystack[pos] == ' ':
        pos += 1
    if haystack[pos:pos + len(suffix)] == suffix:
        return num_start, pos + len(suffix), num_blocks + [(pos, pos + len(suffix))]
    return result


def _matched_length(result: _MatchResult) -> int:
    """How much of the page a match accounts for, by its own blocks."""
    return sum(end - start for start, end in result[2])


def _is_exact_sw_match(result: _MatchResult, needle_len: int) -> bool:
    """True when SW found the needle as one contiguous block (no gaps)."""
    _, _, blocks = result
    return len(blocks) == 1 and (blocks[0][1] - blocks[0][0]) == needle_len


def _is_punct_suffix_token(
    token_index: _TokenIndex,
    haystack: str,
    end: int,
) -> bool:
    """Return True when the characters after `end` (still in the same token) are all
    punctuation.  This covers "1." or "1," where the PDF tokeniser attaches the
    delimiter to the digit, so the exact number "1" cannot be matched with a clean
    token boundary but is still the correct label to extract."""
    pos = end
    while pos < len(haystack) and token_index.is_in_token(pos):
        if not haystack[pos].isspace() and haystack[pos] not in '.,;:)]}':
            return False
        if not token_index.is_token_boundary_after(pos):
            pos += 1
            continue
        break
    return True


def _iter_exact_number_positions(
    token_index: _TokenIndex,
    needle: str,
    segments: List[Tuple[int, int]],
) -> Iterator[int]:
    haystack = token_index.haystack
    needle_len = len(needle)
    for seg_start, seg_end in segments:
        pos = seg_start
        while pos <= seg_end - needle_len:
            idx = haystack.find(needle, pos, seg_end)
            if idx == -1:
                break
            end = idx + needle_len
            if (token_index.is_in_token(idx)
                    and token_index.is_token_start(idx)
                    and (token_index.is_token_boundary_after(end - 1)
                         or _is_punct_suffix_token(token_index, haystack, end))):
                yield idx
            pos = idx + 1


def _exact_number_match(
    token_index: _TokenIndex,
    needle: str,
    segments: List[Tuple[int, int]],
    prefer_before: Optional[int] = None,
) -> Optional[_MatchResult]:
    """The number, where the page sets it.

    Taking the first occurrence in range is right for a number searched forwards.
    A reference label is not: it is searched from before its own reference, so
    that the number the page prints ahead of the text is in range, and the tail
    of the reference before it is in range too.  A bare number matches anything
    there -- a year, a volume, a DOI fragment -- and does so first.  Where the
    caller says which position the number belongs in front of, the last
    occurrence at or before it is the one the page prints.
    """
    positions = list(_iter_exact_number_positions(token_index, needle, segments))
    if not positions:
        return None
    if prefer_before is None:
        idx = positions[0]
    else:
        before = [pos for pos in positions if pos <= prefer_before]
        idx = before[-1] if before else positions[0]
    return idx, idx + len(needle), [(idx, idx + len(needle))]


# Shortest needle the exact prefilter will accept.  Below it a verbatim hit says
# little -- "Yes" occurs everywhere -- and the sliding matcher is cheap anyway,
# since its cost is proportional to the needle.
_EXACT_PREFILTER_MIN_LENGTH = 40


def _exact_substring_match(
    haystack: str,
    needle: str,
    segments: List[Tuple[int, int]],
    token_index: '_TokenIndex',
) -> Optional[_MatchResult]:
    """Return the first verbatim occurrence of `needle`, on a token boundary.

    The sliding matcher returns the leftmost exact match too, by scanning windows
    in order and returning as soon as one is exact, so this changes which match
    is chosen only where there is none.  What it changes is the cost: the matcher
    is O(window x needle) over every window of the search range, which is the
    whole post-body region for a field searched from a floor.
    """
    for seg_start, seg_end in segments:
        pos = haystack.find(needle, seg_start, seg_end)
        while pos != -1:
            end = pos + len(needle)
            if token_index.is_token_start(pos) and token_index.is_token_boundary_after(end - 1):
                return pos, end, [(pos, end)]
            pos = haystack.find(needle, pos + 1, seg_end)
    return None


# A value long enough that the page may set it in more than one place, and the
# shortest piece worth matching on its own: below this a sentence is common
# enough to land anywhere.  A value is accepted in pieces when they cover as
# much of it as the threshold asks of a whole match.
_FRAGMENT_MIN_NEEDLE_LENGTH = 400
_FRAGMENT_MIN_PIECE_LENGTH = 120
# A piece is also capped, because the page can break in the middle of a long
# sentence and whatever piece holds that break is lost entirely.
_FRAGMENT_MAX_PIECE_LENGTH = 250


def _iter_sentences(text: str) -> Iterator[str]:
    """The value by sentence, with a long one cut at a word boundary."""
    for sentence in re.split(r'(?<=[.;:])\s+', text):
        while len(sentence) > _FRAGMENT_MAX_PIECE_LENGTH:
            cut = sentence.rfind(' ', 0, _FRAGMENT_MAX_PIECE_LENGTH)
            if cut <= 0:
                break
            yield sentence[:cut]
            sentence = sentence[cut + 1:]
        if sentence:
            yield sentence


def _iter_needle_pieces(text: str) -> Iterator[str]:
    """The value in pieces, each long enough to place on its own."""
    piece = ''
    for sentence in _iter_sentences(text):
        piece = f'{piece} {sentence}'.strip() if piece else sentence
        if len(piece) >= _FRAGMENT_MIN_PIECE_LENGTH:
            yield piece
            piece = ''
    if piece:
        yield piece


def _iter_piece_matches(
    token_index: _TokenIndex,
    field_value: JatsFieldValue,
    config: AlignmentConfig,
    pieces: List[str],
    search_start: int,
    search_end: Optional[int],
    masked_ranges: Optional[List[Tuple[int, int]]],
) -> Iterator[Tuple[str, _MatchResult]]:
    """Each piece that is found, in order, no piece reaching behind the last."""
    cursor = search_start
    for piece in pieces:
        match = _fuzzy_match_field_value(
            token_index,
            JatsFieldValue(text=piece, field_name=field_value.field_name),
            config,
            search_start=cursor,
            search_end=search_end,
            masked_ranges=masked_ranges,
        )
        if match is None:
            continue
        cursor = match[1]
        yield piece, match


def _match_field_value_in_pieces(
    token_index: _TokenIndex,
    field_value: JatsFieldValue,
    config: AlignmentConfig,
    search_start: int,
    search_end: Optional[int],
    masked_ranges: Optional[List[Tuple[int, int]]],
) -> Optional[_MatchResult]:
    """Find a long value that the page sets in more than one place.

    An abstract can run out of room on its page and continue overleaf, with the
    rest of the front matter printed in between, so no window holds the whole of
    it and the value matches nothing at all.  Each piece is matched on its own
    and in order, and they are taken together when they cover as much of the
    value as a whole match would have had to.
    """
    pieces = [piece for piece in _iter_needle_pieces(field_value.text) if piece]
    if len(pieces) < 2:
        return None
    needle_length = len(normalize_for_alignment(field_value.text))
    matches = list(_iter_piece_matches(
        token_index, field_value, config, pieces,
        search_start, search_end, masked_ranges,
    ))
    if not matches or not needle_length:
        return None
    covered = sum(len(normalize_for_alignment(piece)) for piece, _ in matches)
    if covered / needle_length < config.threshold:
        return None
    return (
        matches[0][1][0],
        max(match[1] for _, match in matches),
        [block for _, match in matches for block in match[2]],
    )


def get_search_window_size(needle_length: int, max_window: int) -> int:
    return max(
        _DEFAULT_MIN_WINDOW,
        min(max_window, needle_length * _WINDOW_NEEDLE_MULTIPLIER),
    )


def get_search_stride(window_size: int, needle_length: int) -> int:
    """How far the sliding search advances between windows.

    A window overlaps the last by the needle's length so that a value lying across
    a boundary is still found whole.  A needle longer than the window cannot lie
    wholly inside one at any offset, so that overlap buys nothing and the leftover
    shrinks to nothing: the search then advances a character at a time and reads
    every one of them window_size times over.  Half a window is the floor, which
    still reads everything twice.
    """
    return max(
        window_size // _MIN_WINDOW_STRIDE_RATIO,
        window_size - needle_length - _WINDOW_OVERLAP_BUFFER,
    )


def _fuzzy_match_field_value(  # noqa: E501 pylint: disable=too-many-locals,too-many-return-statements,too-many-branches
    token_index: _TokenIndex,
    field_value: JatsFieldValue,
    config: AlignmentConfig,
    search_start: int,
    search_end: Optional[int] = None,
    masked_ranges: Optional[List[Tuple[int, int]]] = None,
    prefer_exact: bool = False,
    allow_pieces: bool = False,
    prefer_before: Optional[int] = None,
    skip_furniture: bool = False,
    clean_ranges: Optional[Sequence[Tuple[int, int]]] = None,
    span_tolerance: float = _MATCH_SPAN_TOLERANCE,
) -> Optional[_MatchResult]:
    needle = normalize_for_alignment(field_value.text)
    if not needle:
        return None

    haystack = token_index.haystack
    hay_end = len(haystack) if search_end is None else min(search_end, len(haystack))

    segments: List[Tuple[int, int]] = (
        _get_unmasked_segments(search_start, hay_end, masked_ranges)
        if masked_ranges
        else [(search_start, hay_end)]
    )

    if _is_pure_number(needle):
        return _exact_number_match(token_index, needle, segments, prefer_before)

    need_len = len(needle)
    if field_value.exact_only:
        # No length floor: the search is confined to one region, so a short
        # needle landing on a second occurrence carries the same label anyway,
        # and a reviewer can be named in seven characters.
        return _exact_substring_match(haystack, needle, segments, token_index)
    if prefer_exact and need_len >= _EXACT_PREFILTER_MIN_LENGTH:
        exact = _exact_substring_match(haystack, needle, segments, token_index)
        if exact is not None:
            return exact
    window_size = get_search_window_size(need_len, config.max_window)
    stride = get_search_stride(window_size, need_len)
    furniture_ranges: Optional[Sequence[Tuple[int, int]]] = (
        clean_ranges if clean_ranges is not None
        else (token_index.furniture_ranges if skip_furniture else None)
    )

    gap_match: Optional[_MatchResult] = None
    for seg_start, seg_end in segments:
        start = seg_start
        while start < seg_end:
            end = min(start + window_size, seg_end)
            result = _fuzzy_search_in_window(
                haystack, needle, start, end, config.threshold, token_index,
                furniture_ranges=furniture_ranges,
                span_tolerance=span_tolerance,
            )
            # Where a value may be looked for, which is not where its last word
            # may fall: a range's own end says the front matter reaches this
            # far, and a statement printed inside it says the rest of its last
            # line.  A segment's end is a mask rather than a bound, so nothing
            # reaches past that.
            reach = (
                min(len(haystack), hay_end + need_len)
                if end >= hay_end else seg_end
            )
            if result is not None and result[1] >= end > start and reach > end:
                # The match runs to the end of the window it was searched in,
                # so what it was still reading may be the next word in the
                # page.  Asked again over a window that reaches further, a
                # grant statement keeps the half of its last line that the
                # window had cut off.
                wider = _fuzzy_search_in_window(
                    haystack, needle, start, min(reach, end + window_size),
                    config.threshold, token_index,
                    furniture_ranges=furniture_ranges,
                    span_tolerance=span_tolerance,
                )
                if wider is not None and _matched_length(wider) > _matched_length(result):
                    result = wider
            if result is not None:
                if _is_exact_sw_match(result, need_len):
                    return result
                if gap_match is None:
                    gap_match = result
                elif (
                    _overlaps([(gap_match[0], gap_match[1])], result[0], result[1])
                    and _matched_length(result) > _matched_length(gap_match)
                ):
                    # The same place, read again in a window that reaches
                    # further.  The windows overlap, so a value the first of
                    # them cut short is whole in the next, and the fuller
                    # reading of the same span is the better answer -- where
                    # the two do not overlap they are two printings and the
                    # first is still the one being asked about.
                    gap_match = result
            if end >= seg_end:
                break
            start += stride

    if gap_match is None:
        bracket_match = _try_bracket_label_match(token_index, needle, segments)
        if bracket_match is not None:
            return bracket_match

    if gap_match is None and field_value.sub_field_name == JatsSubFieldNames.REFERENCE_LABEL:
        prefix_match = _try_numeric_prefix_label_match(token_index, needle, segments)
        if prefix_match is not None:
            return prefix_match

    if gap_match is None and allow_pieces and need_len >= _FRAGMENT_MIN_NEEDLE_LENGTH:  # noqa: E501
        return _match_field_value_in_pieces(
            token_index, field_value, config, search_start, search_end, masked_ranges
        )
    return gap_match


def is_contained_in_parent_match(
    fv: JatsFieldValue,
    parent_match_by_field: Dict[str, Tuple[int, int, int]],
) -> bool:
    """Whether this value's search range is containment rather than a floor.

    A floor says where a value probably is not, from the order the document
    reads in, and may be wrong where the page disagrees with the JATS.  A
    sub-field whose parent has been matched is not that kind of statement: a
    reference's author is inside that reference, and no evidence about reading
    order makes it otherwise.
    """
    return fv.sub_field_name is not None and fv.field_name in parent_match_by_field


def narrow_search_range_to_window(
    search_start: int,
    search_end: Optional[int],
    window: Sequence[int],
) -> Tuple[int, Optional[int]]:
    """The containment range, narrowed to the window without escaping it."""
    narrowed_start = max(search_start, window[0])
    narrowed_end = window[1] if search_end is None else min(search_end, window[1])
    if narrowed_end <= narrowed_start + 1:
        return search_start, search_end
    return narrowed_start, narrowed_end


_REFERENCE_SUB_FIELDS_SEARCHED_BEFORE_THE_PARENT = frozenset({
    JatsSubFieldNames.REFERENCE_AUTHOR,
    JatsSubFieldNames.REFERENCE_SOURCE,
    JatsSubFieldNames.REFERENCE_BOOK_TITLE,
    JatsSubFieldNames.REFERENCE_REPOSITORY,
    JatsSubFieldNames.REFERENCE_COLLABORATION,
    JatsSubFieldNames.REFERENCE_ORGANISATION,
})


def _sub_field_search_range(
    fv: JatsFieldValue,
    parent_match_by_field: Dict[str, Tuple[int, int, int]],
) -> Tuple[int, Optional[int]]:
    """Where a sub-field is looked for: inside the match its parent made."""
    p_start, p_end, pre_parent_ref_floor = parent_match_by_field[fv.field_name]
    if fv.sub_field_name == JatsSubFieldNames.REFERENCE_LABEL and _is_pure_number(fv.text):
        pre = _SUB_FIELD_PARENT_PRE_BUFFER
    elif (
        fv.sub_field_name == JatsSubFieldNames.REFERENCE_LABEL
        and bool(_LABEL_DIGIT_PREFIX_RE.match(fv.text))
    ):
        pre = _SUB_FIELD_LABEL_DIGIT_PRE_BUFFER
    elif fv.sub_field_name in _REFERENCE_SUB_FIELDS_SEARCHED_BEFORE_THE_PARENT:
        # Source can precede the parent's SW match start when the PDF orders
        # source before article-title but the JATS parent text has them reversed.
        # SW then latches onto the article-title anchor and sets p_start after
        # the source, so we need the same backward buffer as for authors.
        pre = _SUB_FIELD_REFERENCE_AUTHOR_PRE_BUFFER
    else:
        pre = 0
    # For authors and source: never extend before the end of the previous
    # reference (prevents sub-field matches from bleeding into earlier bibls).
    if fv.sub_field_name in _REFERENCE_SUB_FIELDS_SEARCHED_BEFORE_THE_PARENT:
        sub_start = max(p_start - pre, pre_parent_ref_floor)
    else:
        sub_start = p_start - pre
    return max(0, sub_start), p_end + _SUB_FIELD_PARENT_BUFFER


def _anchor_search_start(
    fv: JatsFieldValue,
    last_match_end: int,
    body_content_end: int,
    reference_floor: int,
    post_body_text_end: Optional[Dict[str, int]],
    anchor_match_end_by_field: Optional[Dict[str, int]],
) -> int:
    """Where an anchor or a post-body value is looked for from.

    Anchor fields (abstract, title) and post-body fields (sub-articles) both
    search from last_match_end so they follow reading order and cannot fall
    back to the front-matter window.

    A post-body field searches from a floor rather than that cursor.
    Sub-article values repeat within a document and do not follow the page, so a
    cursor loses every value earlier than the last match.  The floor keeps what
    the cursor was for -- body and figures lie before it -- while letting the
    region be searched in any order, and no post-body match advances it, so it
    cannot creep.
    """
    spent = (post_body_text_end or {}).get(_WIDE_SEARCH_BUDGET_KEY, 0)
    if (
        fv.field_name in _POST_BODY_FIELDS
        and (fv.exact_only or spent < _POST_BODY_MAX_WIDE_SEARCHES)
    ):
        # The reference list, where there is one, is the floor rather than the
        # last body match.  An author response quotes the paper, so a body
        # paragraph can match inside the peer review and carry the floor past
        # most of the region with it; the reference list cannot, because it
        # prints between the body and the peer review.
        #
        # A repeated value still advances past its own previous match, because
        # ORE prints one copy of each checklist question per reviewer and the
        # copies have to land on different ones: searching every copy from the
        # floor collapses them all onto the first.
        start = max(
            0,
            (reference_floor if reference_floor > 0 else body_content_end) - 200,
            (post_body_text_end or {}).get(fv.text, 0),
        )
    else:
        own_end = (anchor_match_end_by_field or {}).get(fv.field_name)
        base = own_end if own_end is not None else last_match_end
        start = max(0, base - 200)
    return start


# The per-field window rules are split by the kind of statement each makes, and
# the two longest of them have functions of their own; this says which applies.
# pylint: disable-next=too-many-return-statements
def _search_range(
    fv: JatsFieldValue,
    last_match_end: int,
    body_floor: int,
    body_content_end: int,
    front_matter_end: int,
    keywords_floor: int,
    reference_floor: int,
    parent_match_by_field: Dict[str, Tuple[int, int, int]],
    post_body_text_end: Optional[Dict[str, int]] = None,
    anchor_match_end_by_field: Optional[Dict[str, int]] = None,
    abstract_end: int = 0,
) -> Tuple[int, Optional[int]]:
    """Return (search_start, search_end) for fv given current position state."""
    if is_contained_in_parent_match(fv, parent_match_by_field):
        return _sub_field_search_range(fv, parent_match_by_field)
    if fv.field_name in _BODY_CONTENT_FIELDS:
        return max(0, max(body_floor, body_content_end) - 200), None
    if fv.field_name in _REFERENCE_ANCHOR_FIELDS or fv.field_name in _REFERENCE_FIELDS:
        # References use a dedicated floor that is independent of body_content_end.
        # This prevents appendix or late body content from advancing body_content_end
        # past the reference section, which would make the reference search start
        # skip over all reference positions.
        return (max(0, reference_floor - 200) if reference_floor > 0 else max(0, body_floor)), None
    if fv.field_name in _ANCHOR_FIELDS or fv.field_name in _POST_BODY_FIELDS:
        return _anchor_search_start(
            fv, last_match_end, body_content_end, reference_floor,
            post_body_text_end, anchor_match_end_by_field,
        ), None
    if fv.field_name in _AFTER_FRONT_MATTER_FIELDS:
        return max(0, abstract_end), None
    if front_matter_end > 0:
        # Front-matter constrained fields (authors, affs, keywords).
        # Keywords are anchored to just after the keywords header/abstract so
        # short common words ("confidence", "Bayesian") don't false-match in the
        # abstract.  Other front-matter fields start from position 0.
        is_keywords = fv.field_name in _KEYWORDS_FIELDS
        start = max(keywords_floor, abstract_end) if is_keywords else 0
        return start, front_matter_end + _FRONT_MATTER_BUFFER
    return (
        0 if fv.field_name in _FRONT_MATTER_FIELDS
        else max(0, last_match_end - 200)
    ), None


def _letters_of(text: str) -> str:
    """A value's letters and digits, with what the page sets between them gone.

    A deposit writes `Gomez-Noronha` and the page sets `Gomez Noronha`, which
    is the same name differently punctuated.  It writes `Duarte CE` and another
    author is `Duarte FC`, which is a different name by one letter: those are
    the two cases a repeat has to tell apart, and the punctuation is what gets
    in the way of telling them apart by length.
    """
    return ''.join(re.findall(r'\w+', normalize_for_alignment(text)))


# How long a word has to be before one letter's difference in it reads as the
# page spelling a name differently rather than as a different name: an initial
# differs from another author's initial in the only letter it has.
_MIN_WORD_FOR_A_DIFFERENT_SPELLING = 4


def _is_the_name_spelt_differently(printed: str, declared: str) -> bool:
    """Whether a run is the declared name with one letter of it different.

    A page naming its authors twice can spell one of them two ways, and the
    deposit carries the byline's spelling, so the list beneath it answers to
    nothing: the alignment steps over the letter that differs and the repeat
    is then a letter short of the name.

    One letter of one word, the word long enough that a letter is not most of
    it.  No two authors any of these deposits declares are a letter apart, so
    what this admits is the same person under either spelling.
    """
    printed_words = normalize_for_alignment(printed).split()
    declared_words = normalize_for_alignment(declared).split()
    if len(printed_words) != len(declared_words):
        return False
    differing = [
        (_letters_of(one), _letters_of(other))
        for one, other in zip(printed_words, declared_words)
        if _letters_of(one) != _letters_of(other)
    ]
    if len(differing) != 1:
        return False
    one, other = differing[0]
    if len(one) != len(other) or len(one) < _MIN_WORD_FOR_A_DIFFERENT_SPELLING:
        return False
    return sum(a != b for a, b in zip(one, other)) == 1


def _is_the_same_printing(  # pylint: disable=too-many-arguments
    token_index: '_TokenIndex',
    block_ranges: Sequence[Tuple[int, int]],
    field_value: JatsFieldValue,
    exact: bool,
    by_letters: bool = False,
    min_coverage: float = 1.0,
) -> bool:
    """Whether what the match reached is another printing of the value.

    An identifier is every character of it.  A preprint server lists the one it
    gave each version and they differ in their last character, and a paper
    cites a protocol whose identifier differs from its own in one digit, so a
    near miss is a different identifier rather than the same one set again.
    Counting how much of the page the match covers does not see that: an
    alignment stepping over one character on each side covers exactly as many
    as the value has.

    A name or a keyword line is not read that way.  The page hyphenates, breaks
    and accents those differently from the deposit, and a printing that differs
    in a character is still that printing.

    An affiliation is read looser still.  A page that sets the institution
    again under each author abbreviates it there: it drops the state the
    deposit closes the address with, or the region inside it, so a second
    printing is most of the value rather than all of it.  What answers for
    that is a share of the value, because nothing shorter than most of an
    institution's name reads as that institution.
    """
    needle = normalize_for_alignment(field_value.text)
    covered = sum(end - begin for begin, end in block_ranges)
    if by_letters and covered < len(needle):
        # Every letter of it, and nothing about the punctuation: a deposit
        # writing `Gomez-Noronha` and a page setting `Gomez Noronha` fall short
        # by the hyphen alone.  Length cannot be relaxed to let that through,
        # because the printings one character short are also a different author
        # and an ordinary word, and both differ in their letters.
        #
        # Beside the length rather than instead of it, so a printing that
        # already satisfied one is not turned away by the other.
        matched = ''.join(
            token_index.haystack[begin:end] for begin, end in block_ranges
        )
        if _letters_of(matched) == _letters_of(needle):
            return True
        # Read as the page sets it rather than as the match covers it: the
        # letter a match steps over is still printed between the two halves
        # of what it reached.
        return _is_the_name_spelt_differently(
            token_index.haystack[block_ranges[0][0]:block_ranges[-1][1]], needle
        )
    if exact:
        matched = ''.join(
            token_index.haystack[begin:end] for begin, end in block_ranges
        )
        return matched.replace(' ', '') == needle.replace(' ', '')
    return covered >= len(needle) * min_coverage


def _label_repeated_matches(  # pylint: disable=too-many-arguments,too-many-locals
    annotated: JatsAnnotatedLayoutDocument,
    token_index: _TokenIndex,
    field_value: JatsFieldValue,
    config: AlignmentConfig,
    search_start: int,
    search_end: Optional[int],
    masked_ranges: Optional[List[Tuple[int, int]]],
    instance_id: int,
    only_unclaimed: bool = False,
    exact: bool = False,
    by_letters: bool = False,
    min_coverage: float = 1.0,
) -> int:
    """Label every further place the value is printed, and say how many.

    Each one is its own instance, because the page sets them apart and the
    training format writes an element per run.  The search starts where the last
    match ended, so it cannot settle on the same place twice, and it stops at
    the first miss rather than scanning the rest of the range for one.

    Only where every character of it is there.  A repeat is another printing of
    the same string, and a match missing a character of the needle is the
    neighbouring string rather than this one -- a preprint server lists the
    identifier of every version it has published, and they differ in their last
    character.  The page sets the identifier in pieces the match reads across,
    so this is not the same as matching it verbatim.
    """
    found = 0
    start = search_start
    while search_end is None or start < search_end:
        match_range = _fuzzy_match_field_value(
            token_index, field_value, config,
            search_start=start, search_end=search_end,
            masked_ranges=masked_ranges,
        )
        if match_range is None:
            break
        _, repeat_end, block_ranges = match_range
        if repeat_end <= start:
            break
        start = repeat_end
        if not _is_the_same_printing(
            token_index, block_ranges, field_value, exact, by_letters, min_coverage
        ):
            continue
        found += 1
        _label_tokens_for_blocks(
            annotated, token_index, block_ranges,
            field_value.field_name, field_value.sub_field_name, instance_id + found,
            only_unclaimed=only_unclaimed,
        )
    return found


# How far either side of where a value answered the second question looks.  The
# page it reaches across is what was printed inside it, and a first page's worth
# of it is more than any of these corpora set there.
# What a page sets after a heading, which belongs to the heading rather than to
# the block beneath it.
_HEADING_SEPARATORS: FrozenSet[str] = frozenset({':', '.', '-'})

_RETRY_SLACK = 4000
# What counts as the value's own words in that answer: shorter than this and it
# is a word the page happens to share with it, which is what the first question
# already settled.
_RETRY_MIN_BLOCK_SIZE = 12


def _iter_retry_blocks(
    block_ranges: Sequence[Tuple[int, int]]
) -> Iterator[Tuple[int, int]]:
    """The runs of a second answer that are the value's own words.

    A letter the page shares with the value is not the value, and the first
    question already answered for the run it found; this one is here for the
    runs it had to step over, and those are sentences.  What sits against one of
    them is kept with it, the way the first answer keeps the bracket its
    sentence opens with.
    """
    kept = [
        (start, end) for start, end in block_ranges
        if end - start >= _RETRY_MIN_BLOCK_SIZE
    ]
    if not kept:
        return
    for start, end in sorted(block_ranges):
        against_one = any(
            start <= kept_end + _MAX_HAYSTACK_GAP_TO_FILL
            and end >= kept_start - _MAX_HAYSTACK_GAP_TO_FILL
            for kept_start, kept_end in kept
        )
        if against_one:
            yield start, end


@dataclass
class _AnchorMatch:
    """What an anchor value answered, and what it was asked over."""
    field_value: JatsFieldValue
    masked_ranges: List[Tuple[int, int]]
    own_range: Tuple[int, int]
    instance_id: int


def _label_what_the_second_answer_found(
    annotated: JatsAnnotatedLayoutDocument,
    token_index: _TokenIndex,
    anchor: '_AnchorMatch',
    block_ranges: Sequence[Tuple[int, int]],
) -> None:
    """Label what the value reached the second time, over what nothing claimed."""
    for block_start, block_end in _iter_retry_blocks(block_ranges):
        if _overlaps(token_index.side_column_ranges, block_start, block_end):
            # The panel beside the article is not what the value reaches.
            continue
        for token in token_index.tokens_in_range(block_start, block_end):
            if annotated.get_token_field(token):
                continue
            annotated.set_token_label(
                token, anchor.field_value.field_name,
                anchor.field_value.sub_field_name, anchor.instance_id,
            )


def _relabel_anchors_over_what_nothing_explains(
    annotated: JatsAnnotatedLayoutDocument,
    token_index: _TokenIndex,
    config: AlignmentConfig,
    anchor_matches: Sequence['_AnchorMatch'],
    matched_ranges: Sequence[Tuple[int, int]],
) -> None:
    """Ask a title or an abstract again, with every other answer taken out.

    What is printed inside an abstract is mostly text the page explains and the
    aligner has placed: the footnotes of the page it runs onto are the authors'
    affiliations, their emails and their ORCIDs, and the match pays for crossing
    them until it settles for a shorter run.  By the end of the loop each of
    those is a range of its own, so the question can be asked again over a
    window they have been taken out of -- which is what `_clean_window` already
    does for the page's own furniture.

    Over where it answered rather than over the document: the span is known, so
    the window is the span and what the page sets either side of it, which is
    how both halves of a value printed around an interruption come to be asked
    about at once.

    One more thing comes out of the window, for the same reason the furniture
    does: the column the page sets beside the article, which this pass already
    refuses to label.  `ore` sets its peer review panel down the side of the
    first page, and an abstract that runs off that page and onto the next is
    printed around it.

    Only what nothing has claimed is labelled from the answer, so a value that
    reaches further cannot take what another one is holding.
    """
    for anchor in anchor_matches:
        own_start, own_end = anchor.own_range
        clean_ranges = sorted(
            set(token_index.furniture_ranges)
            | set(token_index.side_column_ranges)
            | {
                (start, end) for start, end in matched_ranges
                if (start, end) != anchor.own_range
            }
        )
        if not clean_ranges:
            continue
        search_start = max(0, own_start - _RETRY_SLACK)
        search_end = min(len(token_index.haystack), own_end + _RETRY_SLACK)
        retry_config = AlignmentConfig(
            threshold=config.threshold,
            max_window=max(config.max_window, (search_end - search_start) * 2),
        )
        result = _fuzzy_match_field_value(
            token_index, anchor.field_value, retry_config,
            search_start=search_start,
            search_end=search_end,
            masked_ranges=anchor.masked_ranges or None,
            clean_ranges=clean_ranges,
            span_tolerance=_CLEANED_RETRY_SPAN_TOLERANCE,
        )
        if result is None:
            continue
        _label_what_the_second_answer_found(
            annotated, token_index, anchor, result[2]
        )


def _fill_abstract_lines(
    annotated: JatsAnnotatedLayoutDocument,
    layout_document: LayoutDocument,
) -> None:
    """Give an abstract the whole of each line it runs down, and those between.

    An abstract is a block: the page sets it as whole lines, and two things
    stand outside one.  The heading above it, which is why the line it begins
    on is filled from its first word rather than from the line's start.  And
    whatever begins on the line it ends on, which is why no line is filled past
    the last word of the abstract on it -- 125 of GROBID's abstracts have a last
    line that goes on to say `Keywords:` and 45 more that say `Key words:`,
    besides the availability statements and copyright lines.

    A line the page sets between two of the abstract's lines is the abstract's
    as well, however little of it the deposit declares: a publisher revising an
    abstract after it was deposited leaves whole lines of the printing
    answering to nothing.  The block is what says which lines those are, and
    says nothing across two of them, which is what keeps an abstract that
    answered in pieces down the paper from taking everything between them.

    Only what nothing has claimed is filled, so a marker the page sets inside
    one of those lines keeps its own label.
    """
    begun: Set[int] = set()
    for block in layout_document.iter_all_blocks():
        lines = block.lines or []
        tokens = [token for line in lines for token in (line.tokens or [])]
        entries = [annotated.token_label_by_id.get(id(token)) for token in tokens]
        by_instance: Dict[int, List[int]] = {}
        for index, entry in enumerate(entries):
            if (
                entry is not None
                and entry[0] == JatsFieldNames.ABSTRACT
                and entry[1] is None
            ):
                by_instance.setdefault(entry[2], []).append(index)
        # Each instance over its own run, so a block carrying an abstract in
        # two languages does not read as one abstract printed around the other.
        for instance_id, at in by_instance.items():
            _fill_an_abstract_run(
                annotated, tokens, entries,
                # The line an abstract begins on is the only one with anything
                # of its own outside it, and that is the heading above it.  A
                # line it reaches later is its line, whatever the page printed
                # in between.
                _line_start_at(lines, at[0]) if instance_id in begun else at[0],
                at[-1], instance_id,
            )
            begun.add(instance_id)


def _line_start_at(lines: Sequence[LayoutLine], index: int) -> int:
    """Where the line holding that token of a block begins."""
    start = 0
    for line in lines:
        following = start + len(line.tokens or [])
        if index < following:
            return start
        start = following
    return start


def _fill_an_abstract_run(  # pylint: disable=too-many-arguments
    annotated: JatsAnnotatedLayoutDocument,
    tokens: Sequence[LayoutToken],
    entries: List[Optional[Tuple[str, Optional[str], int]]],
    fill_from: int,
    fill_to: int,
    instance_id: int,
) -> None:
    """Give one instance of an abstract what nothing holds inside its run."""
    for index in range(fill_from, fill_to + 1):
        if entries[index] is not None:
            continue
        annotated.set_token_label(
            tokens[index], JatsFieldNames.ABSTRACT, None, instance_id
        )
        entries[index] = annotated.token_label_by_id[id(tokens[index])]


_OPENING_SEPARATORS: FrozenSet[str] = frozenset({',', ';', '-'})

# What a statement the page introduces by name opens on.  "Author's
# contribution: WADS conceived ..." declares the colon with the words
# introducing it, which GROBID keeps out of the statement.
#
# The colon alone.  A statement is one run of prose and the commas inside it
# are its own, so releasing those as well only shortens the runs a page breaks
# the statement into.
_LEAD_IN_SEPARATORS: FrozenSet[str] = frozenset({':'})

# The statements a page introduces by name, which the deposit declares without
# the words that introduce them.
_LEAD_IN_STATEMENT_FIELDS: FrozenSet[str] = frozenset({
    JatsFieldNames.CONFLICT_SECTION_PARAGRAPH,
    JatsFieldNames.CONTRIBUTION_SECTION_PARAGRAPH,
})


def _iter_shortened_affiliations(text: str) -> Iterator[str]:
    """The forms a panel sets an affiliation in, longest first.

    A deposit declares the departments in front of the institution and the
    region between the city and the country; the panel sets neither.  So each
    form is a run of the declared parts with the leading ones dropped, with and
    without the part before the last, and two parts is the least that still
    names a place.

    Longest first, so the fullest form the page actually sets is the one taken.
    """
    parts = [part.strip() for part in text.split(',') if part.strip()]
    seen: Set[str] = set()
    for dropped in range(len(parts) - 1):
        kept = parts[dropped:]
        for without_region in (False, True):
            form_parts = kept[:-2] + kept[-1:] if without_region else kept
            if len(form_parts) < 2:
                continue
            form = ', '.join(form_parts)
            if form == text or form in seen:
                continue
            seen.add(form)
            yield form


def _release_the_separator_a_value_opens_with(
    annotated: JatsAnnotatedLayoutDocument,
    token_index: _TokenIndex,
    field_name: str,
    separators: FrozenSet[str] = _OPENING_SEPARATORS,
) -> None:
    """A separator does not open a value.

    The panel sets a reviewer's name and where they work with a comma between
    them, and the comma belongs to neither, so a span that opens on one gives
    it back.
    """
    previous: Optional[str] = None
    for token in token_index.tokens:
        field = annotated.get_token_field(token)
        if (
            field == field_name
            and previous != field_name
            and token.text in separators
        ):
            del annotated.token_label_by_id[id(token)]
            continue
        previous = field


# What a page may set each term of a keyword list in.  The brackets alone: the
# full stop closing such a list is the end of the line rather than part of the
# last term, and the deposit's own separators are inside the run already.
_KEYWORD_BRACKETS: FrozenSet[str] = frozenset({'[', ']'})


def _give_a_keyword_list_the_punctuation_it_is_printed_with(
    annotated: JatsAnnotatedLayoutDocument,
    layout_document: LayoutDocument,
) -> None:
    """A list keeps the brackets the page sets its terms in.

    The deposit declares the terms and not the punctuation, so a run matched
    across the list carries every bracket printed between its first term and
    its last and neither of the two closing it in.  Read back, a list opening
    on a term and closing on one says the page sets the first and last terms
    differently from the rest, which it does not.

    Only the punctuation of a list, and only where nothing else holds it: the
    words of a line are its own.
    """
    for line in layout_document.iter_all_lines():
        tokens = line.tokens or []
        entries = [annotated.token_label_by_id.get(id(token)) for token in tokens]
        listed = [
            index for index, entry in enumerate(entries)
            if entry is not None and entry[0] in _KEYWORDS_FIELDS
        ]
        if not listed:
            continue
        entry = entries[listed[0]]
        assert entry is not None
        for index in range(max(0, listed[0] - 1), min(len(tokens), listed[-1] + 2)):
            if entries[index] is not None:
                continue
            if tokens[index].text not in _KEYWORD_BRACKETS:
                continue
            annotated.set_token_label(tokens[index], entry[0], entry[1], entry[2])


# How many words a page may set inside a name the deposit declares without
# them, which is a middle name and an initial standing for one.
_MAX_WORDS_INSIDE_A_NAME = 2


def _is_a_name_word(text: str) -> bool:
    """Whether a word could be part of somebody's name.

    Capitalised and nothing but letters, or an initial with its full stop.
    The words joining two names are not: `and`, `y` and `e` are lower case,
    and so is every preposition a byline runs its names together with.
    """
    return bool(re.fullmatch(r"[^\W\d_][^\W\d_'-]*\.?", text) and text[:1].isupper())


def _is_background(entry: Optional[Tuple[str, Optional[str], int]]) -> bool:
    """Whether nothing with a label of its own is holding a token.

    A note carries no header label: it is matched so the region reads its
    lines as front matter, so a word it covers is as free as an unlabelled
    one.
    """
    return entry is None or entry[0] in _UNLABELLED_NOTE_FIELDS


def _give_a_name_the_word_printed_inside_it(
    annotated: JatsAnnotatedLayoutDocument,
    layout_document: LayoutDocument,
) -> None:
    """A word a page sets inside a name is part of that name.

    A deposit declares the given names and the surname it holds, and a page
    may print a middle name it does not: the name then matches in two runs
    with the middle name standing between them as background, which reads as
    two people where the page names one.

    Only a word that could be a name, so that the `and` of a byline joining
    two of them keeps them apart, and only where nothing else holds it.
    """
    for line in layout_document.iter_all_lines():
        tokens = line.tokens or []
        entries = [annotated.token_label_by_id.get(id(token)) for token in tokens]
        for index, entry in enumerate(entries):
            if entry is None or entry[0] != JatsFieldNames.AUTHOR:
                continue
            if index + 1 >= len(entries) or not _is_background(entries[index + 1]):
                continue
            inside: List[int] = []
            position = index + 1
            while (
                position < len(tokens)
                and _is_background(entries[position])
                and len(inside) < _MAX_WORDS_INSIDE_A_NAME
                and _is_a_name_word(tokens[position].text or '')
            ):
                inside.append(position)
                position += 1
            following = entries[position] if position < len(entries) else None
            if not inside or following is None or following[0] != entry[0]:
                continue
            for at in inside:
                annotated.set_token_label(tokens[at], entry[0], entry[1], entry[2])


def _stands_apart(before: LayoutToken, token: LayoutToken) -> bool:
    """Whether a token is set apart from the word in front of it.

    The hyphen a page separates an institution from an identifier with has a
    space on each side.  The one inside `e-mail` has neither, and taking it
    for a separator would leave a word cut in half.
    """
    return bool(before.whitespace) and bool(token.whitespace)


def _release_the_separator_a_value_closes_with(
    annotated: JatsAnnotatedLayoutDocument,
    token_index: _TokenIndex,
    field_names: FrozenSet[str],
    separators: FrozenSet[str] = _OPENING_SEPARATORS,
) -> None:
    """A separator does not close a value either.

    A page setting an author's institution between their name and their
    identifier puts a dash on each side of it, and the one at the end belongs
    to neither the institution nor the identifier.
    """
    tokens = token_index.tokens
    for index, token in enumerate(tokens):
        if index == 0 or token.text not in separators:
            continue
        field = annotated.get_token_field(token)
        if field not in field_names:
            continue
        following = (
            annotated.get_token_field(tokens[index + 1])
            if index + 1 < len(tokens) else None
        )
        if following == field:
            continue
        if not _stands_apart(tokens[index - 1], token):
            continue
        del annotated.token_label_by_id[id(token)]


# How many tokens the words introducing a value can run to before they are
# the value in front of them rather than an introduction to the one behind.
_MAX_INTRODUCING_TOKENS = 4

# What a page calls the things it prints beside an affiliation.  GROBID puts
# it as a principle that the prefix naming a field stays outside the mark-up,
# and its own corpus has the word naming an email or a number under `<front>`
# on 323 occurrences and inside an affiliation on none.
_PUNCTUATION_BEHIND = re.compile(r'[^\w]+$')

_FIELD_NAMES_A_PAGE_PRINTS: FrozenSet[str] = frozenset({
    'e-mail', 'email', 'correo', 'correo electrónico', 'correio',
    'correio eletrônico', 'tel', 'tel.', 'teléfono', 'telefone', 'telefono',
    'fone', 'phone', 'telephone', 'orcid', 'fax',
})


def _names_a_field(run: str) -> bool:
    """Whether a run of words is the name a page gives what it prints next.

    The name and the punctuation printed with it, which GROBID keeps outside
    the mark-up along with the name: a colon behind it, and the bracket a
    number opens with where the match stopped short of it.
    """
    return _PUNCTUATION_BEHIND.sub(
        '', normalize_for_alignment(run)
    ) in _FIELD_NAMES_A_PAGE_PRINTS


def _release_the_words_introducing_what_follows(
    annotated: JatsAnnotatedLayoutDocument,
    token_index: _TokenIndex,
    field_names: FrozenSet[str],
) -> None:
    """A value does not end on the words introducing the next one.

    A page sets an author's contact details in a row, naming each before it
    prints it: `e-mail:` before the address, `Fone:` before the number,
    `ORCID:` before the identifier.  GROBID puts it as a principle that the
    prefix naming a field stays outside the mark-up, and the last of the three
    already does, because the affiliation's match stops before it.  The other
    two fall inside that match and are read as the institution.

    The name is the words immediately in front of the value and no more: a
    page setting a country at the end of an affiliation and the name of what
    it prints next reads as one run, and the country is the affiliation's.  So
    the shortest run reaching the value that names a field is the name, and
    what runs on in front of it stays where it is.
    """
    tokens = token_index.tokens
    fields = [annotated.get_token_field(token) for token in tokens]
    for index, field in enumerate(fields):
        if field is None or field in field_names or index == 0:
            continue
        start = index
        held: List[int] = []
        while start > 0 and index - start < _MAX_INTRODUCING_TOKENS:
            previous = fields[start - 1]
            if previous is None:
                start -= 1
                continue
            if previous not in field_names:
                break
            held.append(start - 1)
            start -= 1
            run = ''.join((tokens[at].text or '') for at in range(start, index))
            if _names_a_field(run):
                for at in held:
                    del annotated.token_label_by_id[id(tokens[at])]
                break


def _join_what_a_line_prints_inside_one_value(
    annotated: JatsAnnotatedLayoutDocument,
    layout_document: LayoutDocument,
) -> None:
    """Words a line sets inside one value belong to that value.

    A page composes the citation it asks to be cited by out of the deposit's
    own fields, and prints inside it an `et al.` and a peer-review state the
    deposit never declared, so the value matched the line in three pieces.
    GROBID writes one: across its 837 header documents the only label a line
    carries on both sides of background is a list -- two emails joined by `or`,
    two ISSNs by a slash, two phone numbers -- and never a single value printed
    around something else.

    So where a line carries the same value on both sides of words nothing has
    claimed, those words are the value's.  A list keeps its pieces apart
    because each of its values is an instance of its own, and the page's
    furniture and the column it sets beside the article keep theirs because
    they are lines of their own.

    The front matter only.  A reference is a line of fields rather than one
    value printed whole, and the words between two pieces of its title are the
    year it appeared and the publisher that issued it.
    """
    for line in layout_document.iter_all_lines():
        tokens = line.tokens or []
        entries = [annotated.token_label_by_id.get(id(token)) for token in tokens]
        labelled = [index for index, entry in enumerate(entries) if entry is not None]
        for left, right in zip(labelled, labelled[1:]):
            entry = entries[left]
            if right == left + 1 or entry is None or entry != entries[right]:
                continue
            field_name, sub_field_name, instance_id = entry
            if SEGMENTATION_LABEL_BY_FIELD.get(field_name) != '<header>':
                continue
            for index in range(left + 1, right):
                annotated.set_token_label(
                    tokens[index], field_name, sub_field_name, instance_id
                )


_MARKER_PUNCTUATION: FrozenSet[str] = frozenset({'.', '-', ')', ':', ','})


# The digits a page sets a marker in, raised or on the line, and the symbols it
# reaches for instead once it runs out of them.
_SUPERSCRIPT_DIGITS = '\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079'
_MARKER_SYMBOLS = '*\u2020\u2021\u00a7'


_MARKER_PATTERN = r'[0-9]{1,2}|[a-z]|[%s]{1,2}|[%s]' % (
    _SUPERSCRIPT_DIGITS, _MARKER_SYMBOLS
)


def _is_bare_marker(text: str) -> bool:
    """Whether a token is only a marker tying a name to an affiliation.

    A page sets the marker raised where its fonts allow it, and the extraction
    keeps it raised, so the superscript digits are markers as much as the
    ordinary ones.
    """
    return bool(re.fullmatch(_MARKER_PATTERN, text))


def _without_the_marker_it_opens_with(text: str) -> str:
    """An affiliation without the marker the deposit declares it behind.

    The marker belongs to the list the page sets behind it, and the printing
    under an author's name has the name to tie it to instead.
    """
    return re.sub(r'^\s*(?:%s)\s*' % _MARKER_PATTERN, '', text)


def _give_an_affiliation_the_marker_before_it(
    annotated: JatsAnnotatedLayoutDocument,
    layout_document: LayoutDocument,
) -> None:
    """The marker an affiliation is printed behind is the affiliation's.

    A page lists its affiliations one per line behind the marker tying each to
    a name, and sets the next one on the same line where they are short.  The
    deposit declares the marker against the name instead, so at the head of the
    block it is background, and the link between a name and where that author
    works is then only in the markers the byline kept.

    GROBID keeps the marker inside the affiliation on 2,076 of its runs and
    outside one on 78.  Only a bare marker and the punctuation printed with it
    is taken, so an affiliation behind a word keeps that word outside.

    On the affiliation's own line, because a marker on the line above belongs
    to what that line says: a page sets the corresponding author's asterisk
    after their name and the affiliation block under it.
    """
    for line in layout_document.iter_all_lines():
        tokens = line.tokens or []
        entries = [annotated.token_label_by_id.get(id(token)) for token in tokens]
        for index, entry in enumerate(entries):
            if entry is None or entry[0] != JatsFieldNames.AUTHOR_AFF:
                continue
            if index == 0:
                continue
            previous = entries[index - 1]
            if previous is not None and previous[0] == JatsFieldNames.AUTHOR_AFF:
                continue
            opening: List[int] = []
            position = index - 1
            found_marker = False
            while position >= 0 and entries[position] is None:
                text = tokens[position].text
                if _is_bare_marker(text):
                    # The marker itself ends the walk.  What stands before it
                    # closes the affiliation above, and a full stop there is
                    # that affiliation's rather than this one's.
                    opening.append(position)
                    found_marker = True
                    break
                if text not in _MARKER_PUNCTUATION:
                    break
                opening.append(position)
                position -= 1
            if not found_marker:
                continue
            for at in opening:
                annotated.set_token_label(tokens[at], entry[0], entry[1], entry[2])


# The punctuation a page sets between the markers closing a byline.  A slash
# joins two of them where a block's opening marker never carries one.
_BYLINE_MARKER_PUNCTUATION: FrozenSet[str] = _MARKER_PUNCTUATION | frozenset({'/'})


def _give_a_byline_the_marker_behind_it(
    annotated: JatsAnnotatedLayoutDocument,
    layout_document: LayoutDocument,
) -> None:
    """A marker printed behind a byline is the byline's.

    A deposit declares the markers tying each author to an affiliation and
    says nothing about the rest, so a page that also ties them to a line of
    degrees prints a letter the deposit has no value for: the degree is
    declared as a role and the letter standing for it nowhere.  GROBID keeps
    the markers closing a byline inside the author, which is where the letter
    belongs beside the digits the deposit did declare.

    On the byline's own line, up to the first token that is not a marker, and
    over nothing another value is holding.  The punctuation between two
    markers is taken with them and the punctuation behind the last is not: a
    comma there separates this author from the next.
    """
    for line in layout_document.iter_all_lines():
        tokens = line.tokens or []
        entries = [annotated.token_label_by_id.get(id(token)) for token in tokens]
        for index, entry in enumerate(entries):
            if entry is None or entry[0] != JatsFieldNames.AUTHOR:
                continue
            if index + 1 < len(entries) and entries[index + 1] is not None:
                continue
            closing: List[int] = []
            last_marker: Optional[int] = None
            position = index + 1
            while position < len(tokens) and entries[position] is None:
                text = tokens[position].text
                if _is_bare_marker(text):
                    last_marker = len(closing)
                elif text not in _BYLINE_MARKER_PUNCTUATION:
                    break
                closing.append(position)
                position += 1
            if last_marker is None:
                continue
            for at in closing[:last_marker + 1]:
                annotated.set_token_label(tokens[at], entry[0], entry[1], entry[2])


def _give_a_block_the_marker_it_opens_with(
    annotated: JatsAnnotatedLayoutDocument,
    layout_document: LayoutDocument,
) -> None:
    """A marker a line opens with belongs to what that line says.

    The same digit prints twice where a byline is followed by its affiliations:
    once beside the name it belongs to, and once at the head of the affiliation
    block.  The byline has the first, which is where GROBID keeps it, and the
    block has the second -- so a marker standing at the start of a line the
    affiliation runs along is the affiliation's, whichever value matched it.
    """
    for line in layout_document.iter_all_lines():
        tokens = line.tokens or []
        if len(tokens) < 2:
            continue
        entries = [annotated.token_label_by_id.get(id(token)) for token in tokens]
        first, rest = entries[0], entries[1:]
        if first is None or first[0] != JatsFieldNames.AUTHOR:
            continue
        following = next(
            (entry for entry in rest if entry is not None), None
        )
        if following is None or following[0] != JatsFieldNames.AUTHOR_AFF:
            continue
        annotated.set_token_label(
            tokens[0], following[0], following[1], following[2]
        )


# How much of a value has to be left over before what the match stopped short
# of is worth looking for: fewer words than this and the remainder is as likely
# to be the punctuation the page sets differently as a line of the value.
_MIN_UNMATCHED_TAIL = 12


def _finish_what_the_match_left(  # pylint: disable=too-many-arguments
    annotated: JatsAnnotatedLayoutDocument,
    token_index: _TokenIndex,
    field_value: JatsFieldValue,
    config: AlignmentConfig,
    block_ranges: Sequence[Tuple[int, int]],
    search_end: Optional[int],
    masked_ranges: List[Tuple[int, int]],
    instance_id: int,
) -> int:
    """Look for the end of a value the match stopped short of.

    A page sets its abstract down one column and the last line of it under the
    column beside, so the lines are read in an order the abstract is not
    printed in: everything the page sets between them comes first, and the
    match settles for the run before the interruption.  What it stopped short
    of is still the value, printed where the page puts it.

    Over what nothing else holds, and within the front matter, so the words
    the body repeats are not mistaken for the end of the abstract.
    """
    needle = normalize_for_alignment(field_value.text)
    covered = sum(end - begin for begin, end in block_ranges)
    if covered >= len(needle) - _MIN_UNMATCHED_TAIL:
        return 0
    tail = needle[covered:].strip()
    if len(tail) < _MIN_UNMATCHED_TAIL:
        return 0
    return _label_repeated_matches(
        annotated, token_index,
        JatsFieldValue(
            text=tail,
            field_name=field_value.field_name,
            sub_field_name=field_value.sub_field_name,
        ),
        config,
        search_start=0,
        search_end=search_end,
        masked_ranges=masked_ranges,
        instance_id=instance_id,
        only_unclaimed=True,
    )


def _label_further_titles(  # pylint: disable=too-many-arguments
    annotated: JatsAnnotatedLayoutDocument,
    token_index: _TokenIndex,
    config: AlignmentConfig,
    title_values: Sequence[JatsFieldValue],
    search_end: Optional[int],
    masked_ranges: List[Tuple[int, int]],
    instance_id: int,
) -> None:
    """Label the title where the front matter prints it again.

    A preprint server sets the title on the page its deposit opens with and
    again above the abstract, and a reader asked for both.  As with the article's
    identifier and the names its correspondence block repeats, the second
    printing is the same value and carries the same label.

    After everything else and over what nothing else claimed, within the front
    matter and with the page's furniture masked: a journal that prints the title
    in every running head prints it there as furniture, not as the title again.
    """
    for field_value in title_values:
        instance_id += _label_repeated_matches(
            annotated, token_index, field_value, config,
            search_start=0,
            search_end=search_end,
            masked_ranges=masked_ranges,
            instance_id=instance_id,
            only_unclaimed=True,
        )


# How much of an affiliation a second printing of it has to carry.  A page
# that sets the institution again under an author drops what closes the
# address -- the state, the region -- and keeps the institution itself.
_AFFILIATION_REPEAT_COVERAGE = 0.8


def _label_further_affiliations(  # pylint: disable=too-many-arguments
    annotated: JatsAnnotatedLayoutDocument,
    token_index: _TokenIndex,
    config: AlignmentConfig,
    affiliation_values: Sequence[JatsFieldValue],
    search_end: Optional[int],
    masked_ranges: List[Tuple[int, int]],
    instance_id: int,
) -> None:
    """Label an affiliation where the front matter prints it again.

    A bilingual preprint lists its affiliations behind their markers on the
    side it is deposited in, and again under each name on the side it
    translates into.  The second list is the same institutions in the same
    words and carries the same label.

    A review panel does the same thing for a different reason: two of its
    reviewers work at the same institution, the deposit declares that
    institution against each of them and the panel prints it under each name.

    After everything else, because the front matter reaches as far as the
    second abstract and that is not known while the affiliations themselves
    are being placed: searched from the start of the document, within the
    front matter, and over what nothing else claimed.
    """
    for field_value in affiliation_values:
        instance_id += _label_repeated_matches(
            annotated, token_index,
            JatsFieldValue(
                text=_without_the_marker_it_opens_with(field_value.text),
                field_name=field_value.field_name,
                sub_field_name=field_value.sub_field_name,
            ),
            config,
            search_start=0,
            search_end=search_end,
            masked_ranges=masked_ranges,
            instance_id=instance_id,
            only_unclaimed=True,
            min_coverage=_AFFILIATION_REPEAT_COVERAGE,
        )


def _claimed_ranges(
    annotated: JatsAnnotatedLayoutDocument, token_index: _TokenIndex
) -> List[Tuple[int, int]]:
    """Where a value with a label of its own is holding the page.

    What a match spans and what it holds are not the same thing.  A value
    the page breaks across a column spans everything printed between its
    halves, and a review panel printed beside an abstract is inside that
    span without a single token of it being the abstract's.  A search over
    what nothing else holds has to read the tokens rather than the span.

    A note is not holding anything: it carries no label of its own and is
    matched so the region reads its lines as front matter.
    """
    return token_index.get_token_char_ranges({
        index for index, token in enumerate(token_index.tokens)
        if (annotated.get_token_field(token) or '') not in _UNLABELLED_NOTE_FIELDS
        and annotated.get_token_field(token) is not None
    })


def _author_name_ranges(
    annotated: JatsAnnotatedLayoutDocument, token_index: _TokenIndex
) -> List[Tuple[int, int]]:
    """Where an author's name has been labelled so far."""
    return token_index.get_token_char_ranges({
        index for index, token in enumerate(token_index.tokens)
        if annotated.get_token_field(token) == JatsFieldNames.AUTHOR
    })


def _name_words(text: str) -> List[str]:
    """The words of a name, with the punctuation between them dropped.

    A page breaks `Miranda-Soberón` into three tokens and the deposit writes it
    as one, so the hyphen cannot be part of the comparison.
    """
    return re.findall(r'\w+', normalize_for_alignment(text))


def _is_a_run_of(words: Sequence[str], name_words: Sequence[str]) -> bool:
    """Whether the page's run opens or closes a name the deposit declares.

    A deposit writes some of its names surname first and some given first, so
    the part a page keeps is at one end or the other.  Whole words either way,
    and at least one of more than a letter, so an initial on its own is not a
    name.
    """
    if not words or len(words) > len(name_words):
        return False
    if not any(len(word) > 1 for word in words):
        return False
    return (
        list(name_words[:len(words)]) == list(words)
        or list(name_words[-len(words):]) == list(words)
    )


def _longest_name_run_before(
    tokens: Sequence[LayoutToken],
    entries: Sequence[Optional[Tuple[str, Optional[str], int]]],
    index: int,
    declared: Sequence[Sequence[str]],
) -> List[int]:
    """The run before `index` that says the most of a name the deposit declares.

    By the words it reaches, not the tokens: the punctuation introducing the
    name adds no word, so taking it would widen the run without saying any more
    of the name.
    """
    longest: List[int] = []
    most_words = 0
    walked: List[int] = []
    position = index - 1
    while position >= 0 and entries[position] is None:
        walked.insert(0, position)
        words = _name_words(' '.join(tokens[at].text for at in walked))
        if len(words) > most_words and any(
            _is_a_run_of(words, name) for name in declared
        ):
            longest = list(walked)
            most_words = len(words)
        position -= 1
    return longest


def _give_an_identifier_the_name_before_it(
    annotated: JatsAnnotatedLayoutDocument,
    layout_document: LayoutDocument,
    author_values: Sequence[JatsFieldValue],
    instance_id: int,
) -> int:
    """Label the name a page sets in front of an author's identifier.

    A page lists its ORCIDs one per line as `Orcid: <name> <identifier>`, and
    the name it sets there is often only the surname, which the deposit never
    declares on its own.  The identifier is what says a name is in front of it,
    so the run is read from there rather than searched for: a bare surname is a
    word before it is a name, and looked for across the front matter it labels
    the local part of an email address and, on one page, the word "challenge".

    Only a run that is the tail of a name the deposit declares, so the
    "Orcid:" introducing it stays background, and only on the identifier's own
    line.
    """
    declared = [
        _name_words(field_value.fallback_text or field_value.text)
        for field_value in author_values
    ]
    if not declared:
        return 0
    found = 0
    for line in layout_document.iter_all_lines():
        tokens = line.tokens or []
        entries = [annotated.token_label_by_id.get(id(token)) for token in tokens]
        for index, entry in enumerate(entries):
            if entry is None or entry[0] != JatsFieldNames.ORCID:
                continue
            if index == 0:
                continue
            previous = entries[index - 1]
            if previous is not None and previous[0] == JatsFieldNames.ORCID:
                continue
            longest = _longest_name_run_before(tokens, entries, index, declared)
            if not longest:
                continue
            found += 1
            for at in longest:
                annotated.set_token_label(
                    tokens[at], JatsFieldNames.AUTHOR, None, instance_id + found
                )
    return found


def _label_further_author_names(  # pylint: disable=too-many-arguments
    annotated: JatsAnnotatedLayoutDocument,
    token_index: _TokenIndex,
    config: AlignmentConfig,
    author_values: Sequence[JatsFieldValue],
    search_end: Optional[int],
    masked_ranges: List[Tuple[int, int]],
    instance_id: int,
) -> None:
    """Label each author's name where the front matter prints it again.

    A correspondence block names the authors a second time, and GROBID labels
    that name as a byline of its own: 100 of its 835 header documents carry a
    `<docAuthor>` holding a name another one already holds, and the words
    introducing it -- "Contact", "Correspondence to" -- stay background.

    By the bare name rather than the byline's text, because the markers the
    byline carries are not printed again.  After everything else, and over what
    nothing else claimed: the copyright line names the first author, the
    citation names three of them and the contribution statement names them all,
    and each of those is a label of its own.

    And by the form a page shortens the name to, where it declares more than
    one given name: a line of ORCIDs sets `Mary J. Doe` where the
    deposit declares `Mary Jane Doe`, and GROBID gives that form a
    byline of its own.  Over what the name itself has not already taken, because
    the two forms share most of their characters and the shortened one would
    otherwise be found inside the byline the full one is holding.
    """
    for field_value in author_values:
        instance_id += _label_repeated_matches(
            annotated, token_index,
            JatsFieldValue(
                text=field_value.fallback_text or field_value.text,
                field_name=field_value.field_name,
                sub_field_name=field_value.sub_field_name,
            ),
            config,
            search_start=0,
            search_end=search_end,
            masked_ranges=masked_ranges,
            instance_id=instance_id,
            by_letters=True,
        )
    shortened = [
        field_value for field_value in author_values if field_value.shortened_texts
    ]
    if not shortened:
        return
    taken = sorted(masked_ranges + _author_name_ranges(annotated, token_index))
    for field_value in shortened:
        for shortened_text in field_value.shortened_texts:
            instance_id += _label_repeated_matches(
                annotated, token_index,
                JatsFieldValue(
                    text=shortened_text,
                    field_name=field_value.field_name,
                    sub_field_name=field_value.sub_field_name,
                ),
                config,
                search_start=0,
                search_end=search_end,
                masked_ranges=taken,
                instance_id=instance_id,
                only_unclaimed=True,
                by_letters=True,
            )


def _pre_anchor_indices(
    block_ranges: List[Tuple[int, int]]
) -> Optional[Set[int]]:
    """Return indices of non-anchor blocks tightly preceding the first anchor.

    Returns None when there are no anchor blocks at all (caller should label
    every block unconditionally).  Otherwise walks backward from the block
    just before the first anchor; stops when the gap exceeds
    _MAX_HAYSTACK_GAP_TO_FILL.  The result covers DOI-prefix segments
    ("10", ".", "1128", "/") that precede a longer segment but should still
    be labeled.
    """
    first_anchor_idx = next(
        (i for i, (bs, be) in enumerate(block_ranges) if be - bs >= _MIN_ANCHOR_BLOCK_SIZE),
        None,
    )
    if first_anchor_idx is None:
        return None
    result: Set[int] = set()
    prev_start = block_ranges[first_anchor_idx][0]
    for i in range(first_anchor_idx - 1, -1, -1):
        _, be = block_ranges[i]
        if prev_start - be <= _MAX_HAYSTACK_GAP_TO_FILL:
            result.add(i)
            prev_start = block_ranges[i][0]
        else:
            break
    return result


# What a token can open with ahead of a value: "<http://..." or "(doi:...".
_OPENING_PUNCTUATION = '<(["\''


def _is_haystack_token_start(token_index: _TokenIndex, pos: int) -> bool:
    """Return True if pos opens a layout token, or follows only its opening punctuation.

    A SW matching block may start mid-token when a single character in the tail of
    a longer token happens to match the first character of the needle (e.g. the
    final 'o' of "introdução" matching needle "o crescimento...").  Including such
    a block in the pre-anchor fill would cause tokens_in_range to return the preceding
    token and overwrite its label — typically a heading label with a paragraph label.
    """
    start = pos
    while (
        start > 0 and not token_index.is_token_start(start)
        and token_index.haystack[start - 1] in _OPENING_PUNCTUATION
    ):
        start -= 1
    return token_index.is_token_start(start)


def _extend_match_with_given_names_tail(
    match_range: '_MatchResult',
    original_text: str,
    fallback_text: str,
    token_index: '_TokenIndex',
) -> '_MatchResult':
    """After a surname-fallback match, try to extend it with the given-names portion.

    When the mid-token fallback preference selects the fallback (surname-only) match,
    the given-names initial (e.g. "T" from "Guardian T") is missing.  This function
    searches within _MAX_HAYSTACK_GAP_TO_FILL chars of the fallback match end for the
    first character of the given-names and extends the block list if found.
    """
    given_tail = normalize_for_alignment(original_text)[
        len(normalize_for_alignment(fallback_text)):
    ].lstrip()
    if not given_tail:
        return match_range
    fb_end = match_range[1]
    win = token_index.haystack[fb_end: fb_end + _MAX_HAYSTACK_GAP_TO_FILL + 1 + len(given_tail)]
    idx = win.find(given_tail[0])
    if idx == -1 or idx > _MAX_HAYSTACK_GAP_TO_FILL:
        return match_range
    abs_tail_start = fb_end + idx
    if not token_index.is_token_start(abs_tail_start):
        return match_range
    tail_end = _scan_tail_chars_at_token_starts(given_tail, abs_tail_start, token_index)
    if tail_end == abs_tail_start:
        return match_range
    return (
        match_range[0],
        max(match_range[1], tail_end),
        match_range[2] + [(abs_tail_start, tail_end)],
    )


def _open_the_match_where_the_value_opens(
    match_range: '_MatchResult',
    text: str,
    token_index: '_TokenIndex',
) -> '_MatchResult':
    """Take in the punctuation a value opens with, where the match left it out.

    A page sets a telephone number as `(99) 99999-9999` and the extraction
    makes a token of the bracket, so the haystack stands it a space away from
    the digits while the deposit writes it against them.  A local alignment
    pays for that space to gain one character and declines, which leaves the
    bracket to whatever is printed in front of the number.

    So where the haystack holds the value's own opening immediately in front
    of its match, the match begins there.  It has to be the value's: the
    characters are the ones the value opens with, they are a token of their
    own, and the match does not already cover them.
    """
    a_start, a_end, block_ranges = match_range
    opening = _PUNCTUATION_IN_FRONT.match(normalize_for_alignment(text))
    if not opening:
        return match_range
    wanted = opening.group()
    if token_index.haystack[a_start:a_start + len(wanted)] == wanted:
        return match_range
    in_front = token_index.haystack[:a_start]
    without_the_space = in_front.rstrip(' ')
    if len(in_front) - len(without_the_space) > _MAX_OPENING_GAP:
        return match_range
    if not without_the_space.endswith(wanted):
        return match_range
    begin = len(without_the_space) - len(wanted)
    if not token_index.is_token_start(begin):
        return match_range
    return (begin, a_end, [(begin, len(without_the_space))] + block_ranges)


def _has_mid_token_within_gap_blocks(
    block_ranges: List[Tuple[int, int]],
    token_index: '_TokenIndex',
) -> bool:
    """Return True if block_ranges contains a non-anchor within-gap block that starts mid-token.

    This identifies SW matches that achieved quality only by reaching into the middle of a
    word — e.g. 't' inside 'staff' when searching for author initial 'T'.  When a fallback
    needle (surname only) exists, the aligner can instead try the fallback to find the
    correct earlier occurrence.
    """
    prev_end: Optional[int] = None
    for block_start, block_end in block_ranges:
        is_anchor = (block_end - block_start) >= _MIN_ANCHOR_BLOCK_SIZE
        within_gap = (
            prev_end is not None
            and block_start - prev_end <= _MAX_HAYSTACK_GAP_TO_FILL
        )
        if within_gap and not is_anchor and not token_index.is_token_start(block_start):
            return True
        prev_end = block_end
    return False


def _outside(
    ranges: Sequence[Tuple[int, int]], start: int, end: int
) -> List[Tuple[int, int]]:
    """Everything in [start, end) that these ranges do not cover.

    Masking is how a search is kept out of somewhere; masking the complement is
    how it is kept inside.
    """
    outside: List[Tuple[int, int]] = []
    cursor = start
    for range_start, range_end in sorted(ranges):
        if range_end <= start or range_start >= end:
            continue
        if range_start > cursor:
            outside.append((cursor, range_start))
        cursor = max(cursor, range_end)
    if cursor < end:
        outside.append((cursor, end))
    return outside


def _overlaps(
    ranges: Sequence[Tuple[int, int]], block_start: int, block_end: int
) -> bool:
    """Whether a matched block reaches into any of these ranges at all."""
    return any(
        start < block_end and block_start < end
        for start, end in ranges
    )


def _lies_in_furniture(
    token_index: _TokenIndex, block_start: int, block_end: int
) -> bool:
    """Whether a matched block is inside the page's furniture.

    A value is not the running foot it is printed around, so a block that falls
    wholly inside one is a coincidence -- a few characters of a paragraph that
    happen to read like the journal's name.  The chain used to lose these along
    with everything after them; discounting the furniture from the gap keeps
    what follows, and this keeps the coincidence out.
    """
    return any(
        furniture_start <= block_start and block_end <= furniture_end
        for furniture_start, furniture_end in token_index.furniture_ranges
    )


def _spans_furniture(
    token_index: _TokenIndex, previous_end: int, block_start: int
) -> bool:
    """Whether the page's furniture prints between two pieces of one value."""
    return any(
        max(furniture_start, previous_end) < min(furniture_end, block_start)
        for furniture_start, furniture_end in token_index.furniture_ranges
    )


def _gap_between_blocks(
    token_index: _TokenIndex, previous_end: int, block_start: int
) -> int:
    """How far apart two pieces of one value are, ignoring the page's furniture.

    A running foot printed between two halves of a URL is not part of it, and
    not a gap in it either: the halves are adjacent as far as the value is
    concerned, which is how the match found them.  Counting the furniture here
    would break the chain and drop whatever follows it.
    """
    gap = block_start - previous_end
    for furniture_start, furniture_end in token_index.furniture_ranges:
        overlap_start = max(furniture_start, previous_end)
        overlap_end = min(furniture_end, block_start)
        if overlap_start < overlap_end:
            gap -= overlap_end - overlap_start
    return gap


def _iter_chain_cover(
    token_index: _TokenIndex,
    block_ranges: List[Tuple[int, int]],
    pre_anchor: Set[int],
    skip_side_columns: bool,
) -> Iterator[Tuple[int, int]]:
    """What the chain gives the value, as the haystack each of its blocks covers."""
    prev_included_end: Optional[int] = None
    for i, (block_start, block_end) in enumerate(block_ranges):
        if _lies_in_furniture(token_index, block_start, block_end):
            continue
        if skip_side_columns and _overlaps(
            token_index.side_column_ranges, block_start, block_end
        ):
            # A value that runs down the article's column is not the panel the
            # page sets beside it, so a few characters that read like its words
            # there are a coincidence, the way the running foot's are.
            continue
        is_anchor = (block_end - block_start) >= _MIN_ANCHOR_BLOCK_SIZE
        within_gap = (
            prev_included_end is not None
            and _gap_between_blocks(token_index, prev_included_end, block_start)
            <= _MAX_HAYSTACK_GAP_TO_FILL
        )
        if not is_anchor and not within_gap and i not in pre_anchor:
            continue
        if i in pre_anchor and not within_gap and not _is_haystack_token_start(
            token_index, block_start
        ):
            continue
        if within_gap and not is_anchor and not _is_haystack_token_start(
            token_index, block_start
        ):
            prev_included_end = block_end
            continue
        # Continuing across the furniture is not the same as labelling it: the
        # two halves of a title belong to the title and the running foot
        # between them does not, so the chain carries on but the fill starts at
        # the block.
        fill_start = (
            prev_included_end
            if within_gap and not _spans_furniture(
                token_index, prev_included_end or block_start, block_start
            )
            else block_start
        )
        assert fill_start is not None
        yield fill_start, block_end
        prev_included_end = block_end


def _shared_ends(first: str, second: str) -> int:
    """How much of two values' text is the same at their ends."""
    prefix = 0
    while prefix < min(len(first), len(second)) and first[prefix] == second[prefix]:
        prefix += 1
    suffix = 0
    while (
        suffix < min(len(first), len(second)) - prefix
        and first[-1 - suffix] == second[-1 - suffix]
    ):
        suffix += 1
    return prefix + suffix


def _reads_as_the_same_place(first: str, second: str) -> bool:
    """Whether two declared affiliations are too alike to tell apart in print.

    One printed inside another -- a department of the institute the next one
    names in full -- is one case.  Two that name the same institution and
    differ only in the degree they open with is the other, and a deposit that
    gives every author of a laboratory their own is full of them.  A search
    for either finds the other, so which printing belongs to whom is not
    something the page can be asked.
    """
    if not first or not second:
        return True
    if first in second or second in first:
        return True
    return _shared_ends(first, second) * 2 > min(len(first), len(second))


def _is_printed_once_per_author(
    fv: JatsFieldValue,
    declared_affiliations: Sequence[str],
) -> bool:
    """Whether every printing of this affiliation is this affiliation.

    A deposit that declares one affiliation for all of its authors says nothing
    about which printing belongs to whom, because they all do: the page sets
    the institution again under each name and every one of them is the value.
    So each printing is labelled, the way an address a correspondence block
    repeats is.

    A deposit that declares several says the same thing as long as they are
    separate institutions.  A bilingual preprint lists them once behind their
    markers and again under each name on the side it translates into, and the
    second list is the same institutions in the same words.

    What it does not say is which printing belongs to whom where one
    affiliation is printed inside another -- a department of the institute the
    next one names in full.  Then the per-author masking is the only answer,
    and labelling every printing of each would undo it.
    """
    if fv.sub_field_name is not None or fv.field_name != JatsFieldNames.AUTHOR_AFF:
        return False
    letters = [_letters_of(text) for text in declared_affiliations]
    return not any(
        _reads_as_the_same_place(first, second)
        for index, first in enumerate(letters)
        for second in letters[index + 1:]
    )


def _may_answer_in_pieces(
    fv: JatsFieldValue,
    anchor_match_end_by_field: Dict[str, int],
) -> bool:
    """Whether a value is offered an assembled answer straight away.

    A sub-field is read inside its parent's match and a verbatim value is
    verbatim, so neither is, ever.

    A variant of a value already placed is not offered one yet.  Taken first,
    an answer assembled out of runs the page sets apart stops the searches that
    would have looked for the value whole: a deposit that lifts its abstract
    out of its own body supplies sentences all down the paper, the pieces are
    taken from there, and the variant the page prints above is never looked
    for.  It is offered one last of all instead, which is how an abstract the
    page breaks across a column is still kept.
    """
    if fv.sub_field_name is not None or fv.exact_only:
        return False
    return not (
        fv.field_name in _ANCHOR_FIELDS
        and fv.field_name in anchor_match_end_by_field
    )


def _protected_fields(fv: JatsFieldValue) -> FrozenSet[str]:
    """What a value is refused, having matched where another one already is.

    An affiliation is refused the byline's marker: the two printings sit next
    to each other and open with the same digit.

    A body section title is refused the abstract.  A structured abstract opens
    with the heading of its first section, the deposit declares that heading
    again as the body's own, and the body's copy is found inside the abstract
    on a page that prints the abstract first.  Refused there, it takes nothing,
    which is what it was worth: the page sets that printing inside the
    abstract's own run.
    """
    if fv.field_name == JatsFieldNames.AUTHOR_AFF:
        return _BYLINE_FIELDS
    if fv.field_name == JatsFieldNames.BODY_SECTION_TITLE:
        return frozenset({JatsFieldNames.ABSTRACT})
    return frozenset()


def _label_tokens_for_blocks(  # pylint: disable=too-many-arguments
    annotated: JatsAnnotatedLayoutDocument,
    token_index: _TokenIndex,
    block_ranges: List[Tuple[int, int]],
    field_name: str,
    sub_field_name: Optional[str],
    instance_id: int,
    skip_side_columns: bool = False,
    protect_fields: FrozenSet[str] = frozenset(),
    only_unclaimed: bool = False,
) -> None:
    """Label tokens using anchor+chain strategy (see module constants for rationale).

    The forward anchor+chain is extended by a backward pre-anchor pass: non-anchor
    blocks that immediately precede the first anchor (tight gap ≤ _MAX_HAYSTACK_GAP_TO_FILL)
    are included, so dense sub-tokens like DOI segments ("10", ".", "1128", "/")
    that appear before the first long segment are not silently dropped.  Blocks with
    a larger gap before the first anchor (sidebar text, page headers) remain excluded.

    Pre-anchor blocks that start mid-token (tail characters of a longer token
    incidentally matching the needle start) are skipped to prevent overwriting labels
    already set by earlier field values on that token.
    """
    pre_anchor = _pre_anchor_indices(block_ranges)
    covered = (
        # No anchor blocks at all: label everything so short field values are
        # preserved.
        block_ranges if pre_anchor is None
        else _iter_chain_cover(
            token_index, block_ranges, pre_anchor, skip_side_columns
        )
    )
    for start, end in covered:
        for token in token_index.tokens_in_range(start, end):
            holder = annotated.get_token_field(token)
            if only_unclaimed and holder and holder not in _UNLABELLED_NOTE_FIELDS:
                # What another value is holding is that value.  A name the page
                # shortens is a few characters long and the front matter prints
                # those characters elsewhere: `Rodrigo Rocha` is inside
                # `rodrigo.rocha@example.org`, which is an email address and
                # not a second printing of the name.
                #
                # A note holds nothing: it carries no label of its own and is
                # matched so the region reads its lines as front matter.  It is
                # matched before the names are looked for again, so the block
                # naming who to write to is covered by one by the time the name
                # inside it is searched for.
                continue
            if annotated.get_token_field(token) in protect_fields:
                # The marker closing a byline is the author's: GROBID keeps it
                # inside the author on 434 of its 1,344 bylines and outside one
                # on 15.  An affiliation opens with the same digit, and the two
                # printings sit next to each other, so the one the byline has
                # already taken is not the one at the head of the block.
                continue
            annotated.set_token_label(token, field_name, sub_field_name, instance_id)


# How GROBID's citation corpus writes an identifier the page sets: a doi.org link
# as a web address, a bare DOI, an arXiv id or an ISSN with the prefix it carries.
_PRINTED_IDENTIFIER_RES: Sequence[Tuple[str, 're.Pattern[str]']] = (
    (JatsSubFieldNames.REFERENCE_WEB,
     re.compile(r'https?://(?:dx\.)?doi\.org/10\.\d{4,9}/\S+', re.IGNORECASE)),
    (JatsSubFieldNames.REFERENCE_DOI,
     re.compile(r'(?<![\w.])(?:doi:\s*)?10\.\d{4,9}/\S+', re.IGNORECASE)),
    (JatsSubFieldNames.REFERENCE_ARXIV, re.compile(r'arXiv:\s*\S+', re.IGNORECASE)),
    (JatsSubFieldNames.REFERENCE_ISSN, re.compile(r'ISSN:?\s*\d{4}-\d{3}[\dX]', re.IGNORECASE)),
)
# What a deposit's DOI is set behind on the page, which GROBID labels with it.
_DOI_LINK_RE = re.compile(r'<?https?://(?:dx\.)?doi\.org/', re.IGNORECASE)
_DOI_PREFIX_RE = re.compile(r'doi:', re.IGNORECASE)
_IDENTIFIER_TRAILING_PUNCTUATION = '.,;:)]>'
# A line ends inside an identifier where it breaks it after one of these.
_IDENTIFIER_CONTINUING_CHARACTERS = '-./_'


def _iter_reference_tokens_with_what_follows(
    annotated: JatsAnnotatedLayoutDocument,
) -> Iterable[Tuple[int, List[LayoutToken]]]:
    """Each reference's tokens, with the unlabelled ones after it on the same page,
    which is where a link or DOI the deposit does not give is set."""
    tokens_by_instance: Dict[int, List[LayoutToken]] = {}
    for page in annotated.layout_document.pages:
        instance: Optional[int] = None
        for block in page.blocks:
            for token in block.iter_all_tokens():
                entry = annotated.token_label_by_id.get(id(token))
                if entry is not None:
                    is_reference = entry[0] == JatsFieldNames.REFERENCE and bool(entry[2])
                    instance = entry[2] if is_reference else None
                if instance is not None:
                    tokens_by_instance.setdefault(instance, []).append(token)
    return tokens_by_instance.items()


def _label_the_identifiers_a_reference_sets(
    annotated: JatsAnnotatedLayoutDocument,
) -> None:
    """Label a DOI, arXiv id or ISSN a reference sets as GROBID does, including one
    no deposit value claimed."""
    line_end_ids = {
        id(line.tokens[-1])
        for line in annotated.layout_document.iter_all_lines() if line.tokens
    }
    for instance, reference_tokens in _iter_reference_tokens_with_what_follows(annotated):
        _extend_the_deposits_dois_over_what_they_are_set_behind(
            annotated, instance, reference_tokens
        )
        for sub_field_name, matched in _iter_identifiers_set_in(
            reference_tokens, line_end_ids
        ):
            if all(annotated.get_token_sub_field(token) is None for token in matched):
                for token in matched:
                    annotated.set_token_label(
                        token, JatsFieldNames.REFERENCE, sub_field_name, instance
                    )


def _extend_the_deposits_dois_over_what_they_are_set_behind(
    annotated: JatsAnnotatedLayoutDocument,
    instance: int,
    reference_tokens: List[LayoutToken],
) -> None:
    """A deposit DOI set in a doi.org link is that link, as a web address; one set
    after "doi:" keeps it."""
    sub_fields = [annotated.get_token_sub_field(token) for token in reference_tokens]
    for index, sub_field in enumerate(sub_fields):
        if sub_field != JatsSubFieldNames.REFERENCE_DOI or (
            index > 0 and sub_fields[index - 1] == JatsSubFieldNames.REFERENCE_DOI
        ):
            continue
        end = index
        while end < len(sub_fields) and sub_fields[end] == JatsSubFieldNames.REFERENCE_DOI:
            end += 1
        set_behind = _start_of_what_a_doi_is_set_behind(reference_tokens, sub_fields, index)
        if set_behind is None:
            continue
        sub_field_name, start = set_behind
        for token in reference_tokens[start:end]:
            annotated.set_token_label(token, JatsFieldNames.REFERENCE, sub_field_name, instance)


def _start_of_what_a_doi_is_set_behind(
    reference_tokens: List[LayoutToken],
    sub_fields: List[Optional[str]],
    doi_index: int,
) -> Optional[Tuple[str, int]]:
    """Where the doi.org link or "doi:" a DOI is set behind starts, if it is."""
    before = ''
    for start in range(doi_index - 1, max(-1, doi_index - 12), -1):
        if sub_fields[start] is not None:
            return None
        before = reference_tokens[start].text + before
        if _DOI_LINK_RE.fullmatch(before):
            return JatsSubFieldNames.REFERENCE_WEB, start
        if _DOI_PREFIX_RE.fullmatch(before):
            return JatsSubFieldNames.REFERENCE_DOI, start
    return None


def _iter_identifiers_set_in(
    reference_tokens: List[LayoutToken],
    line_end_ids: Set[int],
) -> Iterator[Tuple[str, List[LayoutToken]]]:
    """Each identifier the tokens set, with the tokens that set it."""
    text = ''
    offsets: List[Tuple[int, int]] = []
    for token in reference_tokens:
        offsets.append((len(text), len(text) + len(token.text)))
        breaks_inside = (
            id(token) in line_end_ids
            and token.text[-1:] in _IDENTIFIER_CONTINUING_CHARACTERS
        )
        text += token.text + ('' if breaks_inside else token.whitespace or '')
    claimed: List[Tuple[int, int]] = []
    for sub_field_name, pattern in _PRINTED_IDENTIFIER_RES:
        for match in pattern.finditer(text):
            start = match.start()
            end = start + len(match.group(0).rstrip(_IDENTIFIER_TRAILING_PUNCTUATION))
            if any(start < c_end and c_start < end for c_start, c_end in claimed):
                continue
            claimed.append((start, end))
            matched = [
                token for token, (t_start, t_end) in zip(reference_tokens, offsets)
                if t_start < end and start < t_end
                and not text[t_start:max(t_start, start)].strip(_OPENING_PUNCTUATION)
            ]
            if matched:
                yield sub_field_name, matched


def _fill_sub_field_gaps(
    annotated: JatsAnnotatedLayoutDocument,
    tokens: List[LayoutToken],
    field_name: str,
    sub_field_name: str,
) -> None:
    """Fill token gaps between consecutive sub_field spans of the same instance.

    When author names are aligned per-name, separator tokens (commas, semicolons,
    initials with periods) between consecutively matched names remain unlabeled.
    This merges them into a single contiguous span so that all author tokens end
    up in one <author> element — matching the grobid training data convention.

    Gaps wider than _MAX_AUTHOR_GAP_TOKENS tokens are left unfilled to avoid
    accidentally absorbing subsequent reference fields (title, year, etc.).
    """
    last_instance: Optional[int] = None
    pending: List[LayoutToken] = []

    for token in tokens:
        entry = annotated.token_label_by_id.get(id(token))
        if (
            entry is not None
            and entry[0] == field_name
            and entry[1] == sub_field_name
        ):
            if last_instance is not None and entry[2] == last_instance and pending:
                for pt in pending:
                    annotated.set_token_label(pt, field_name, sub_field_name, last_instance)
            last_instance = entry[2]
            pending = []
        elif last_instance is not None and (
            entry is None
            or (entry[0] == field_name and entry[2] == last_instance)
        ):
            # Include unlabeled tokens (entry is None) and same-instance reference tokens
            # in the gap between two author spans.  The parent bibl SW match does not cover
            # separators like "." between an initial and "et al.", so those tokens have no
            # label at this point.
            if len(pending) < _MAX_AUTHOR_GAP_TOKENS:
                pending.append(token)
            else:
                last_instance = None
                pending = []
        else:
            last_instance = None
            pending = []


def _attach_sub_field_trailing_separators(
    annotated: JatsAnnotatedLayoutDocument,
    tokens: List[LayoutToken],
    field_name: str,
    sub_field_name: str,
    separators: FrozenSet[str] = frozenset({'.'}),
) -> None:
    """Relabel a bare separator token that immediately follows a sub_field token.

    The PDF tokeniser splits 'D.' into 'D' and '.'.  The separator is not in the
    JATS text, so SW and gap-fill logic miss it.  This pass attaches it,
    mirroring reference_annotator.get_suffix_extended_token_tags in the old tool.

    The same shape ends a heading: a page printing `RESUMO:` sets the colon with
    the heading rather than with the abstract, which is where GROBID has it --
    none of the 880 abstracts its corpus carries opens with a colon and 46 of
    them open straight after one.
    """
    last_was_sub = False
    last_instance = 0

    for token in tokens:
        entry = annotated.token_label_by_id.get(id(token))
        if (
            entry is not None
            and entry[0] == field_name
            and entry[1] == sub_field_name
        ):
            last_was_sub = True
            last_instance = entry[2]
        elif (
            last_was_sub
            and (entry is None or entry[0] == field_name)
            and normalize_for_alignment(token.text or '') in separators
        ):
            annotated.set_token_label(token, field_name, sub_field_name, last_instance)
        else:
            last_was_sub = False


def _sort_reference_sub_fields_by_length(
    field_values: List[JatsFieldValue],
) -> List[JatsFieldValue]:
    """Within each reference's sub-field group, sort by descending normalized-needle length.

    Processing longer needles first means a short REFERENCE_LABEL "1" cannot claim a
    position that REFERENCE_YEAR "1987" should own: the year matches and masks first, so
    the label either lands on the true citation number or fails gracefully.  Authors and
    other sub-fields follow the same rule — within each group the longest needle wins the
    best position, and shorter needles fill remaining unmasked positions.
    """
    result: List[JatsFieldValue] = []
    pending: List[JatsFieldValue] = []

    def _flush() -> None:
        if pending:
            pending.sort(
                key=lambda fv: len(normalize_for_alignment(fv.text)),
                reverse=True,
            )
            result.extend(pending)
            pending.clear()

    for fv in field_values:
        if fv.sub_field_name is None:
            _flush()
            result.append(fv)
        else:
            pending.append(fv)
    _flush()
    return result


# A reference printed around an interruption cannot be matched whole against the
# document in reading order: the body text between its halves breaks the run and
# the better half wins, which leaves the rest of the reference claimed by nobody.
# The region the first pass derives holds the reference's own lines and not what
# interrupted them, so a second look there finds what the first could not.
PARTIAL_REFERENCE_MIN_COVERAGE = 0.9


def _label_unclaimed_tokens(
    annotated: JatsAnnotatedLayoutDocument,
    token_index: _TokenIndex,
    match_start: int,
    match_end: int,
    instance_id: int,
    region_token_ids: Set[int],
) -> int:
    """Give the instance the tokens of its match that no value claimed.

    Only unclaimed ones: a reference that took a word from its neighbour would
    move a boundary rather than complete one, which is the defect this is for.

    And only ones in the region.  A range maps back through `tokens_in_range`,
    which also hands back a skipped token following a matched one so an
    end-of-line hyphen keeps its word's label; the lines outside the region are
    skipped the same way, and the first word of the interrupting text would ride
    in on that.
    """
    labelled = 0
    for token in token_index.tokens_in_range(match_start, match_end):
        if id(token) not in region_token_ids:
            continue
        if id(token) in annotated.token_label_by_id:
            continue
        annotated.set_token_label(
            token, JatsFieldNames.REFERENCE, None, instance_id
        )
        labelled += 1
    return labelled


def _reaches_over_the_entries_after_it(
    fv: JatsFieldValue, a_start: int, a_end: int
) -> bool:
    """Whether a reference's match covers the entries printed after it.

    A reference is as long on the page as the deposit states it is, give or take
    what the page spells out and the deposit abbreviates.
    """
    if not _is_reference_parent(fv):
        return False
    return a_end - a_start > 2 * len(fv.text)


def extend_partial_reference_matches(  # pylint: disable=too-many-locals
    annotated: JatsAnnotatedLayoutDocument,
    layout_document: LayoutDocument,
    region_line_ids: Set[int],
    config: Optional[AlignmentConfig] = None,
    min_coverage: float = PARTIAL_REFERENCE_MIN_COVERAGE,
) -> List[int]:
    """Place the rest of each reference the first pass matched only part of.

    Returns the instances it added tokens to.
    """
    if not region_line_ids:
        return []
    config = config or AlignmentConfig()
    partial = [
        (instance_id, text)
        for instance_id, (text, matched_length) in sorted(
            annotated.reference_match_by_instance.items()
        )
        if matched_length < min_coverage * len(normalize_for_alignment(text))
    ]
    if not partial and not annotated.unmatched_reference_texts:
        return []
    token_index = _build_token_index(layout_document, keep_line_ids=region_line_ids)
    if not token_index.haystack:
        return []
    region_token_ids = {
        id(token)
        for line in layout_document.iter_all_lines()
        if id(line) in region_line_ids
        for token in line.tokens
    }
    extended: List[int] = []
    for instance_id, text in partial:
        field_value = JatsFieldValue(text=text, field_name=JatsFieldNames.REFERENCE)
        match = _fuzzy_match_field_value(
            token_index, field_value, config, search_start=0, skip_furniture=True
        )
        if match is None:
            continue
        match_start, match_end, _blocks = match
        if _reaches_over_the_entries_after_it(field_value, match_start, match_end):
            continue
        if _label_unclaimed_tokens(
            annotated, token_index, match_start, match_end, instance_id,
            region_token_ids,
        ):
            extended.append(instance_id)
    relaxed_config = AlignmentConfig(
        threshold=min(_REFERENCE_PARENT_MIN_THRESHOLD, config.threshold),
        max_window=config.max_window,
    )
    for instance_id, text in annotated.unmatched_reference_texts:
        field_value = JatsFieldValue(text=text, field_name=JatsFieldNames.REFERENCE)
        match = _fuzzy_match_field_value(
            token_index, field_value, relaxed_config, search_start=0,
            skip_furniture=True,
        )
        if match is None:
            LOGGER.debug('second pass: inst=%s nowhere text=%r', instance_id, text[:60])
            continue
        match_start, match_end, _blocks = match
        LOGGER.debug(
            'second pass: inst=%s span=%s..%s span_len=%s declared=%s text=%r hay=%r',
            instance_id, match_start, match_end, match_end - match_start,
            len(text), text[:60], token_index.haystack[match_start:match_end][:120],
        )
        if _reaches_over_the_entries_after_it(field_value, match_start, match_end):
            LOGGER.debug('second pass: inst=%s reaches over what follows', instance_id)
            continue
        if _label_unclaimed_tokens(
            annotated, token_index, match_start, match_end, instance_id,
            region_token_ids,
        ):
            annotated.reference_match_by_instance[instance_id] = (
                text, match_end - match_start
            )
            extended.append(instance_id)
    return extended


class LayoutDocumentJatsAligner:
    """Aligns JATS field values to LayoutDocument tokens via fuzzy text matching."""

    def __init__(self, config: Optional[AlignmentConfig] = None) -> None:
        self.config = config or AlignmentConfig()

    def align(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
        self,
        layout_document: LayoutDocument,
        field_values: List[JatsFieldValue],
    ) -> JatsAnnotatedLayoutDocument:
        annotated = JatsAnnotatedLayoutDocument(layout_document=layout_document)
        annotated.declared_reference_count = sum(
            1 for fv in field_values if _is_reference_parent(fv)
        )
        if not field_values:
            return annotated

        # Within each reference, longer sub-field needles are matched first.
        # This prevents short needles (e.g. REFERENCE_LABEL "1") from claiming a
        # position that a longer needle (e.g. REFERENCE_YEAR "1987") should own.
        field_values = _sort_reference_sub_fields_by_length(field_values)

        token_index = _build_token_index(layout_document)
        if not token_index.haystack:
            return annotated

        last_match_end = 0
        body_floor = 0
        body_content_end = 0
        availability_floor = 0
        front_matter_end = 0
        abstract_end = 0
        keywords_floor = 0
        reference_floor = 0
        reference_list_start = 0
        # Fields whose last reference parent was not placed.  The entry after one
        # of those has no placed entry behind it to reach back over.
        fields_with_an_unplaced_parent: Set[str] = set()
        parent_match_by_field: Dict[str, Tuple[int, int, int]] = {}
        missed_by_field: Dict[str, int] = {}
        matched_count = 0
        instance_by_field: Dict[str, int] = {}
        # Per-parent masked ranges: reset each time a new main-field match is
        # established so that sub-fields of one parent don't bleed into the next.
        sub_field_masked_ranges: Dict[str, List[Tuple[int, int]]] = {}
        # Furthest end of any DOI/PMID/PMCID match for the current reference instance.
        # Used to advance the backward-search floor past identifier URLs in the tail.
        ref_id_subfield_end: Dict[str, int] = {}
        # End of the previous match of each distinct post-body value text.
        post_body_text_end: Dict[str, int] = {}
        anchor_match_end_by_field: Dict[str, int] = {}
        # Where the references were placed, masked out of the post-body search.
        reference_match_ranges: List[Tuple[int, int]] = []
        # Where the byline was placed, masked out of the front-matter search for a
        # declaration: one that names the authors and nothing else matches the
        # byline as readily as it matches itself.
        byline_match_ranges: List[Tuple[int, int]] = []
        # Where the title was placed, masked out of the search for the citation
        # the renderer composes: the title is most of that line, and on a paper
        # with two authors the title alone satisfies it.
        title_match_ranges: List[Tuple[int, int]] = []
        # Every range a value was placed over, and the names the byline holds: a
        # name the front matter prints again is labelled last of all, over what
        # nothing else has claimed.
        matched_ranges: List[Tuple[int, int]] = []
        # Where a note was placed.  A note carries no label of its own -- it is
        # matched so that the region reads its lines as front matter -- so the
        # name the page prints inside one is still a name nothing has claimed.
        note_match_ranges: List[Tuple[int, int]] = []
        author_name_values: List[JatsFieldValue] = []
        # Where the panel last named a reviewer, which is where the
        # affiliation that came with them is looked for.
        reviewer_end = 0
        correspondence_ranges: List[Tuple[int, int]] = []
        title_values: List[JatsFieldValue] = []
        affiliation_values: List[JatsFieldValue] = []
        # Where each per-author field has been placed already.
        per_author_match_ranges: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        # What each anchor value answered, so that it can be asked again once
        # every other value has answered too.
        anchor_matches: List[_AnchorMatch] = []

        declared_affiliations = [
            field_value.text for field_value in field_values
            if field_value.sub_field_name is None
            and field_value.field_name == JatsFieldNames.AUTHOR_AFF
        ]
        expected_places = _expected_windows(token_index, field_values, self.config)
        expected_window = expected_places.windows
        for value_index, fv in enumerate(field_values):
            search_start, search_end = _search_range(
                fv, last_match_end, body_floor, body_content_end,
                front_matter_end, keywords_floor, reference_floor,
                parent_match_by_field, post_body_text_end,
                anchor_match_end_by_field, abstract_end,
            )
            window = expected_window.get(value_index)
            if window is not None:
                # Where the anchors either side say this value belongs.  A floor
                # describes where a value cannot have been, and the window is the
                # better question when the document's order and the page's
                # disagree, so it replaces one.  Containment is not a floor, and
                # there the window narrows the range rather than replacing it:
                # steered out of its own reference, a sub-field lands in a
                # neighbouring one, which writes an element that is not there.
                #
                # A reference's place in the list is not a floor either.  The
                # list is printed in the order the JATS declares, so a window
                # between two anchors narrows the reading-order range rather
                # than replacing it: widened, a reference whose opening words it
                # shares with its neighbours is matched before the one above it,
                # and its own printed text is left for the previous element to
                # swallow.  Its own anchor still replaces the range, being where
                # the reference was confirmed to be rather than where the order
                # says it cannot be -- a floor that overshoots by a hundred
                # characters is what the anchor is there to overrule.
                if (
                    is_contained_in_parent_match(fv, parent_match_by_field)
                    or (_is_reference_parent(fv) and not window.is_anchor)
                ):
                    search_start, search_end = narrow_search_range_to_window(
                        search_start, search_end, window
                    )
                elif search_end is not None and not window.is_anchor:
                    # A range that already has an end is a bound of the same
                    # kind, and the window may lower it but not raise it: the
                    # front matter is where an affiliation is, and a window that
                    # moved the end would let it match past the region it
                    # belongs to.  Its start is left alone, because inside a
                    # region the floors already place these and the window has
                    # no better evidence than they do.
                    search_end = min(search_end, window.end)
                else:
                    search_start = window[0]
                    search_end = window[1] if window[1] > window[0] + 1 else None
            if (
                fv.sub_field_name == JatsSubFieldNames.SELF_CITATION_SOURCE
                and fv.field_name not in parent_match_by_field
            ):
                # Where it appeared is what every page's running foot carries,
                # so it is taken from inside the citation or not at all.
                continue
            masked: Optional[List[Tuple[int, int]]]
            if fv.sub_field_name is not None:
                masked = sub_field_masked_ranges.get(fv.field_name)
            elif fv.field_name in _POST_BODY_FIELDS:
                # The reference list is not part of the peer review.  A post-body
                # value searches from a floor that reaches back into the last
                # reference, and an exact one carries no length floor, so a word
                # the two share -- a publisher, a surname -- is matched inside a
                # reference and takes the tokens it had already been given.
                masked = reference_match_ranges
            else:
                masked = None
            if fv.field_name == JatsFieldNames.SELF_CITATION:
                masked = (masked or []) + title_match_ranges
            if fv.sub_field_name is None and fv.field_name in _PER_AUTHOR_FIELDS:
                # Where this field already matched, because the page prints one
                # of these per author and the JATS declares one per author: the
                # second value saying what the first said is the second
                # printing, and an affiliation printed inside another author's
                # -- one department of the institute the first names in full --
                # belongs to the line under its own author's name.
                masked = (masked or []) + per_author_match_ranges[fv.field_name]
            if fv.field_name == JatsFieldNames.MANUSCRIPT_TYPE:
                # Over what nothing else has answered.  One publisher's whole
                # answer is "article", a word the abstract of almost any paper
                # also uses, and the page prints no display line for it to land
                # on; taken inside the abstract it labels a word out of the
                # middle of it as the kind of article this is.
                masked = (masked or []) + matched_ranges
            # The cover restates the article's title, its authors and its
            # identifier, and a value is matched once: matched there, the
            # article's own front matter is left with nothing to match it, and
            # the header region is cut away from the cover.  Nothing the JATS
            # declares is the cover's own, so no value is searched in it.
            if token_index.cover_ranges:
                masked = (masked or []) + token_index.cover_ranges
            # The box a revised article says what changed in is the publisher's,
            # and the article's own note is what it holds.  Everything else the
            # deposit declares is printed outside it: a name the amendment cites
            # is a citation rather than the byline a second time.
            if (
                token_index.amendments_ranges
                and fv.field_name != JatsFieldNames.ARTICLE_NOTES
            ):
                masked = (masked or []) + token_index.amendments_ranges
            # A pure-number reference label is printed immediately before the
            # reference's own text, so its parent's match start says which of
            # the numbers in range is the one on the page.
            prefer_before: Optional[int] = None
            if (
                fv.sub_field_name == JatsSubFieldNames.REFERENCE_LABEL
                and _is_pure_number(fv.text)
                and fv.field_name in parent_match_by_field
            ):
                prefer_before = parent_match_by_field[fv.field_name][0]
            # Which values are matched against a window the furniture has been
            # taken out of.  A reference and an abstract are both printed
            # through page breaks, and both are long enough that a running foot
            # inside them costs the match rather than merely blurring it.  Body
            # content is not on the list: it borders the furniture everywhere,
            # and a paragraph that may match across it reaches the line beyond
            # -- which is how `REVISED` left the header for the body.
            skip_furniture = (
                fv.field_name in _REFERENCE_FIELDS or fv.field_name in _ANCHOR_FIELDS
            )
            field_config = self.config
            if fv.field_name == JatsFieldNames.REVIEWER_AFF and reviewer_end:
                # Where the reviewer it belongs to was named: the panel sets
                # each entry as a name and then where they work, so the
                # affiliation is what follows the name it came with.
                search_start = max(search_start, reviewer_end)
            if fv.field_name in _CORRESP_FIELDS and correspondence_ranges:
                # Inside the block that declares it: the block locates itself,
                # and what it names is printed there rather than wherever the
                # same words appear again.
                masked = (masked or []) + _outside(
                    correspondence_ranges, 0, len(token_index.haystack)
                )
            if fv.field_name in _PANEL_FIELDS:
                # Inside the panel and nowhere else, and at the bar a value the
                # page prints parts of takes.
                masked = (masked or []) + _outside(
                    token_index.side_column_ranges, 0, len(token_index.haystack)
                )
                field_config = AlignmentConfig(
                    threshold=min(self.config.threshold, _PANEL_MIN_THRESHOLD),
                    max_window=self.config.max_window,
                )
            match_range = _fuzzy_match_field_value(
                token_index, fv, field_config,
                search_start=search_start, search_end=search_end,
                masked_ranges=masked,
                prefer_exact=fv.field_name in _POST_BODY_FIELDS,
                allow_pieces=_may_answer_in_pieces(
                    fv, anchor_match_end_by_field
                ),
                prefer_before=prefer_before,
                skip_furniture=skip_furniture,
            )
            # If primary match relied on a mid-token within-gap block (e.g. 't'
            # inside 'staff' matching the initial 'T' in "Guardian T"), the SW
            # found a false-positive at a later occurrence.  Try the fallback
            # (surname only) which ignores the ambiguous initial; if it lands
            # earlier, prefer it.
            if (
                match_range is not None
                and fv.sub_field_name is not None
                and fv.fallback_text
                and _has_mid_token_within_gap_blocks(match_range[2], token_index)
            ):
                _fallback_fv = JatsFieldValue(
                    text=fv.fallback_text,
                    field_name=fv.field_name,
                    sub_field_name=fv.sub_field_name,
                )
                _earlier_match = _fuzzy_match_field_value(
                    token_index, _fallback_fv, self.config,
                    search_start=search_start, search_end=search_end,
                    masked_ranges=masked,
                )
                if _earlier_match is not None and _earlier_match[0] < match_range[0]:
                    match_range = _earlier_match
                    # Extend surname-only fallback match with given-names initial
                    # (e.g. "T" from "Guardian T") found within gap of surname end.
                    assert fv.fallback_text is not None
                    match_range = _extend_match_with_given_names_tail(
                        match_range, fv.text, fv.fallback_text, token_index,
                    )
            # Front-matter region constraint is soft: if a field value (e.g. an
            # affiliation that appears near the end of the paper) is not found
            # within the preferred region, fall back to a global search.  Sub-field
            # containment (search_end set because sub_field_name is not None) is a
            # hard constraint and does not get this fallback.
            # A window is not relaxed this way: it says where the value belongs
            # rather than where it cannot have been, so widening it would undo
            # the only thing holding an ambiguous value in place.
            if (
                match_range is None
                and search_end is not None
                and fv.sub_field_name is None
                and window is None
                # Never the keywords.  This search is over the whole document
                # and over what every other value is already holding, and a
                # title says most of what its own keywords say: a page that
                # names its subject in its title has the line found there.
                # They have a search of their own, which takes neither.
                and fv.field_name not in _KEYWORDS_FIELDS
            ):
                # With the same mask the search it replaces was given.  The
                # cover is the one place that search deliberately refused, and
                # a value printed only there belongs to the publisher's deposit
                # page rather than to the article's own front matter.
                match_range = _fuzzy_match_field_value(
                    token_index, fv, self.config, search_start=0, search_end=None,
                    masked_ranges=masked,
                )
            # An anchor value searches from where its own field last landed, so
            # a document printed in two languages reaches the variant the page
            # sets after the one already matched and not the one it sets
            # before.  The deposit declares the variants in neither the page's
            # order nor a consistent one, so ask again over what the forward
            # search skipped -- and only there, since what lies after it has
            # just been looked through.
            if (
                match_range is None
                and fv.sub_field_name is None
                and fv.field_name in anchor_match_end_by_field
                and search_start > 0
                and window is None
            ):
                match_range = _fuzzy_match_field_value(
                    token_index, fv, self.config,
                    search_start=0, search_end=search_start,
                    masked_ranges=masked,
                    skip_furniture=skip_furniture,
                )
            # An answer assembled out of runs the page sets apart is the
            # weakest one there is, so a repeated anchor is offered it only
            # once it has been looked for whole, both where the order says and
            # behind there.  Taken first, it answers the search and stops the
            # others being asked: a deposit that lifts its abstract out of its
            # own body supplies sentences all down the paper, and the variant
            # the page prints above is never looked for at all.
            if (
                match_range is None
                and fv.sub_field_name is None
                and not fv.exact_only
                and not _may_answer_in_pieces(fv, anchor_match_end_by_field)
            ):
                match_range = _fuzzy_match_field_value(
                    token_index, fv, field_config,
                    search_start=search_start, search_end=search_end,
                    masked_ranges=masked,
                    allow_pieces=True,
                    prefer_before=prefer_before,
                    skip_furniture=skip_furniture,
                )
            # The keywords are looked for after the abstract, and a document
            # printed in two languages prints a keyword line per language, each
            # after its own abstract.  The floor is the furthest abstract, so
            # the line the page sets after the first one is behind it.  Over
            # what the floor skipped, and with every value already placed taken
            # out: a title shares most of its words with its own keywords, and
            # is what the line would otherwise be found in.
            if (
                match_range is None
                and fv.sub_field_name is None
                and fv.field_name in _KEYWORDS_FIELDS
                and search_start > 0
            ):
                match_range = _fuzzy_match_field_value(
                    token_index, fv, self.config,
                    search_start=0, search_end=search_start,
                    masked_ranges=(masked or []) + matched_ranges,
                )
            # Body-content incremental constraint is also soft: body_content_end
            # can jump forward when a nested sub-section (e.g. a mathematical
            # appendix) matches at a later PDF position than subsequent paragraphs
            # of the parent section.  Fall back to searching from body_floor
            # (end of abstract) so those paragraphs are not permanently blocked.
            retry_floor = max(body_floor, availability_floor) if (
                fv.field_name in _AVAILABILITY_FIELDS
            ) else body_floor
            if (
                match_range is None
                and fv.sub_field_name is None
                and fv.field_name in _BODY_CONTENT_FIELDS
                and search_start > retry_floor
                and window is None
            ):
                match_range = _fuzzy_match_field_value(
                    token_index, fv, self.config,
                    search_start=retry_floor, search_end=None,
                    # A declaration is looked for over what nothing else is
                    # holding, because this search runs to the end of the
                    # document and a page sets its declarations in the same
                    # words under one heading after another: `Declaration of
                    # X:` then `Declaration of Y:`, and the first is taken
                    # twice.  The body's own values share their text with each
                    # other -- a figure's caption is printed inside the
                    # paragraph that refers to it -- so they take the whole.
                    masked_ranges=(
                        (masked or []) + matched_ranges
                        if fv.field_name in _FRONT_PRINTED_STATEMENT_FIELDS
                        else None
                    ),
                )
            # A declaration the page prints among the front matter rather than
            # after the body is behind every floor there is -- the body, the
            # references and the peer review all come later -- so a search going
            # forward from any of them has already passed it.  Only where
            # nothing was found at all: a declaration that is printed after the
            # body has been found there, and this never sees it.
            if match_range is None and fv.field_name == JatsFieldNames.REVIEWER_AFF:
                # The panel sets a shortened form of it, so the forms are
                # tried and the one the page sets is the one that matches.
                for form in _iter_shortened_affiliations(fv.text):
                    # At the ordinary bar, not the panel's lower one: a form
                    # the page sets matches it outright, and a longer form that
                    # merely overlaps would otherwise be taken first and label
                    # only the part of itself the page carries.
                    match_range = _fuzzy_match_field_value(
                        token_index,
                        JatsFieldValue(text=form, field_name=fv.field_name),
                        self.config,
                        search_start=search_start, search_end=search_end,
                        masked_ranges=masked,
                    )
                    if match_range is not None:
                        break
            if (
                match_range is None
                and fv.sub_field_name is None
                and fv.field_name in _FRONT_PRINTED_STATEMENT_FIELDS
                and front_matter_end > 0
                and window is None
            ):
                match_range = _fuzzy_match_field_value(
                    token_index, fv, self.config,
                    search_start=0,
                    search_end=front_matter_end + _FRONT_MATTER_BUFFER,
                    masked_ranges=byline_match_ranges + token_index.cover_ranges,
                )
            if (
                match_range is None
                and _is_reference_parent(fv)
                and 0 < reference_list_start < search_start
            ):
                # A deposit states its entries in an order the page need not
                # print them in, so the floor can already have moved past one.
                # The list is read again behind the floor, with the entries
                # already placed masked out, and at the same threshold: where
                # the entry is matters, not how little of it has to match.
                match_range = _fuzzy_match_field_value(
                    token_index, fv, self.config,
                    search_start=reference_list_start, search_end=search_start,
                    masked_ranges=reference_match_ranges,
                    skip_furniture=skip_furniture,
                )
            matched_at_the_relaxed_bar = False
            # Parent REFERENCE fallback: retry with a relaxed threshold when the
            # full-text parent match just misses 0.8.  JATS may concatenate initials
            # ("CA") or order publisher/place differently from the PDF reference list,
            # reducing quality without indicating a wrong match.  Only applied to
            # parent matches (sub_field_name is None) of the REFERENCE field so that
            # sub-field containment and other fields keep the stricter threshold.
            if (
                match_range is None
                and fv.sub_field_name is None
                and fv.field_name in _REFERENCE_FIELDS
                and _REFERENCE_PARENT_MIN_THRESHOLD < self.config.threshold
            ):
                _relaxed_config = AlignmentConfig(
                    threshold=_REFERENCE_PARENT_MIN_THRESHOLD,
                    max_window=self.config.max_window,
                )
                match_range = _fuzzy_match_field_value(
                    token_index, fv, _relaxed_config,
                    search_start=search_start, search_end=search_end,
                    masked_ranges=masked,
                    skip_furniture=skip_furniture,
                )
                matched_at_the_relaxed_bar = match_range is not None
            # Fallback: retry with fallback_text when the primary JATS text
            # does not match the PDF text.  A name the page abbreviates is
            # looked for by its surname; an ORCID the page prints bare is
            # looked for without the resolver in front of it.
            if match_range is None and fv.fallback_text:
                fallback_fv = JatsFieldValue(
                    text=fv.fallback_text,
                    field_name=fv.field_name,
                    sub_field_name=fv.sub_field_name,
                )
                match_range = _fuzzy_match_field_value(
                    token_index, fallback_fv, self.config,
                    search_start=search_start, search_end=search_end,
                    masked_ranges=masked,
                    skip_furniture=skip_furniture,
                )
                if match_range is not None and fv.sub_field_name is not None:
                    # Extend surname-only match with given-names initial from
                    # the original needle (e.g. "Y.-H." after "HSIEH").
                    match_range = _extend_match_with_given_names_tail(
                        match_range, fv.text, fv.fallback_text, token_index,
                    )
            # Last of all, where the value's own confirmed match was dropped
            # for contradicting the order the rest of the document follows.
            # A deposit writes its two titles in one order and the page sets
            # them in the other, so one of the two has to go -- and what went
            # is still a place the whole value matched.  Asked only once
            # nothing else has found it, so it can add a match and never move
            # one.
            if (
                match_range is None
                and fv.sub_field_name is None
                # The fields a document printed in two languages prints twice,
                # which is where a deposit's order and the page's come apart.
                # A reference comes apart from it for another reason: a list
                # set in columns is handed over a column at a time, so the page
                # reads a later run of entries before an earlier one, and the
                # entries the order drops are a whole run of the list.
                and (fv.field_name in _ANCHOR_FIELDS or _is_reference_parent(fv))
                and value_index in expected_places.dropped
            ):
                dropped_at = expected_places.dropped[value_index]
                match_range = _fuzzy_match_field_value(
                    token_index, fv, self.config,
                    search_start=dropped_at,
                    search_end=dropped_at + _value_span(fv.text),
                    # Over what nothing else is holding, so that a declaration
                    # the page never prints cannot take the byline it reads
                    # like.
                    masked_ranges=(masked or []) + matched_ranges,
                    skip_furniture=skip_furniture,
                )
            if match_range is None:
                LOGGER.debug(
                    'unmatched: field=%s sub=%s range=%s..%s window=%s text=%r',
                    fv.field_name, fv.sub_field_name, search_start, search_end,
                    window, fv.text[:60],
                )
                if fv.sub_field_name is None:
                    missed_by_field[fv.field_name] = (
                        missed_by_field.get(fv.field_name, 0) + 1
                    )
                if _is_reference_parent(fv):
                    # The entry is one the deposit states, matched or not, so its
                    # parts keep an instance of their own rather than joining the
                    # entry above.
                    fields_with_an_unplaced_parent.add(fv.field_name)
                    instance_by_field[fv.field_name] = (
                        instance_by_field.get(fv.field_name, 0) + 1
                    )
                    annotated.unmatched_reference_texts.append(
                        (instance_by_field[fv.field_name], fv.text)
                    )
                continue
            matched_count += 1
            a_start, a_end, block_ranges = _open_the_match_where_the_value_opens(
                match_range, fv.text, token_index
            )
            if fv.field_name in _REFERENCE_FIELDS:
                LOGGER.debug(
                    'matched: field=%s sub=%s inst=%s span=%s..%s declared=%s'
                    ' relaxed=%s text=%r hay=%r',
                    fv.field_name, fv.sub_field_name,
                    instance_by_field.get(fv.field_name), a_start, a_end,
                    len(fv.text), matched_at_the_relaxed_bar, fv.text[:50],
                    token_index.haystack[a_start:a_end][:90],
                )
            if fv.field_name == JatsFieldNames.SELF_CITATION:
                LOGGER.debug(
                    'citation matched sub=%s at %s..%s: %r',
                    fv.sub_field_name, a_start, a_end,
                    token_index.haystack[max(0, a_start - 25):a_end + 25],
                )
            # A document written in more than one language prints a title and an
            # abstract once per language, and the JATS declares the variants in
            # neither the page's order nor a consistent one: one document prints
            # each language's title, abstract and keywords together, the next
            # prints both titles and then both abstracts.  The cursor only moves
            # forward, so whichever variant is read last puts the others out of
            # reach.  A repeated anchor leaves it where it is; the first one
            # still moves it, which is what places the front matter.
            is_repeated_anchor = (
                fv.sub_field_name is None
                and fv.field_name in _ANCHOR_FIELDS
                and fv.field_name in instance_by_field
            )
            if fv.sub_field_name is None and fv.field_name in _ANCHOR_FIELDS:
                anchor_match_end_by_field[fv.field_name] = max(
                    anchor_match_end_by_field.get(fv.field_name, 0), a_end
                )
            if not is_repeated_anchor:
                last_match_end = max(last_match_end, a_end)
            if fv.field_name in _POST_BODY_FIELDS:
                post_body_text_end[fv.text] = max(
                    post_body_text_end.get(fv.text, 0), a_end
                )
                if not fv.exact_only:
                    post_body_text_end[_WIDE_SEARCH_BUDGET_KEY] = (
                        post_body_text_end.get(_WIDE_SEARCH_BUDGET_KEY, 0) + 1
                    )
            # The value itself and not a fragment of it.  A sub-value is part of
            # what its parent has already placed, and the shortest of them -- the
            # word an abstract is headed with -- matches a word of the reference
            # list as readily as the heading it was taken from, which would put
            # the floor past the list the heading opens.  The reference floor
            # keeps its sub-values: a year or an author of an entry is what says
            # the list has been reached, and without them a year matched in the
            # argument reads as a list beginning on the opening page.
            if fv.sub_field_name is None and fv.field_name in _ANCHOR_FIELDS:
                body_floor = max(body_floor, a_end)
            if fv.field_name in _FRONT_MATTER_END_FIELDS:
                front_matter_end = max(front_matter_end, a_end)
            if fv.field_name in _ABSTRACT_END_FIELDS:
                abstract_end = max(abstract_end, a_end)
            if (
                fv.field_name in _KEYWORDS_SECTION_ANCHOR_FIELDS
                or fv.field_name in _KEYWORDS_FIELDS
            ):
                keywords_floor = max(keywords_floor, a_end)
            if fv.field_name in _BODY_CONTENT_FIELDS:
                body_content_end = max(body_content_end, a_end)
            if fv.field_name in _AVAILABILITY_FIELDS:
                availability_floor = max(availability_floor, a_start)
            if (
                fv.field_name in _REFERENCE_ANCHOR_FIELDS
                or fv.field_name in _REFERENCE_FIELDS
            ):
                reference_floor = max(reference_floor, a_end)
                if reference_list_start == 0:
                    reference_list_start = a_start
            if _is_reference_parent(fv):
                reference_match_ranges.append((a_start, a_end))
            if fv.field_name == JatsFieldNames.AUTHOR:
                byline_match_ranges.append((a_start, a_end))
            if fv.field_name == JatsFieldNames.REVIEWER:
                reviewer_end = a_end
            if fv.field_name == JatsFieldNames.CORRESPONDENCE:
                correspondence_ranges.append((a_start, a_end))
            if fv.field_name == JatsFieldNames.TITLE:
                title_match_ranges.append((a_start, a_end))
            matched_ranges.append((a_start, a_end))
            if fv.sub_field_name is None and fv.field_name in _UNLABELLED_NOTE_FIELDS:
                note_match_ranges.append((a_start, a_end))
            if fv.sub_field_name is None and fv.field_name in _PER_AUTHOR_FIELDS:
                per_author_match_ranges[fv.field_name].append((a_start, a_end))
            if fv.sub_field_name == JatsSubFieldNames.AUTHOR_NAME:
                author_name_values.append(fv)
            if fv.sub_field_name is None and fv.field_name == JatsFieldNames.TITLE:
                title_values.append(fv)
            if (
                _is_printed_once_per_author(fv, declared_affiliations)
                or (
                    fv.sub_field_name is None
                    and fv.field_name == JatsFieldNames.REVIEWER_AFF
                )
            ):
                affiliation_values.append(fv)
            if fv.sub_field_name is None:
                prev_parent_end = parent_match_by_field.get(fv.field_name, (0, 0, 0))[1]
                prev_id_end = ref_id_subfield_end.pop(fv.field_name, 0)
                # Advance the floor past identifier URLs (DOI/PMID/PMCID) that appear
                # in the tail of the previous reference, beyond its parent match.
                # Two-column guard: ignore either value if it falls at or after the
                # current reference's parent start (handles overlapping SW matches and
                # two-column layouts where the previous URL wraps past the current ref).
                if fv.field_name in fields_with_an_unplaced_parent:
                    # The entry between this one and the last one placed was not
                    # placed itself, and its text lies in between.  A sub-field
                    # reaches back only over an entry the aligner placed.
                    effective_prev_end = a_start
                    fields_with_an_unplaced_parent.discard(fv.field_name)
                else:
                    effective_prev_end = max(
                        prev_parent_end if prev_parent_end <= a_start else 0,
                        prev_id_end if prev_id_end <= a_start else 0,
                    )
                parent_match_by_field[fv.field_name] = (a_start, a_end, effective_prev_end)
                sub_field_masked_ranges[fv.field_name] = []
                instance_by_field[fv.field_name] = (
                    instance_by_field.get(fv.field_name, 0) + 1
                )
            else:
                sub_field_masked_ranges.setdefault(fv.field_name, []).append(
                    (a_start, a_end)
                )
                if fv.sub_field_name in _REFERENCE_IDENTIFIER_SUB_FIELDS:
                    ref_id_subfield_end[fv.field_name] = max(
                        ref_id_subfield_end.get(fv.field_name, 0), a_end
                    )
            instance_id = instance_by_field.get(fv.field_name, 0)
            if fv.sub_field_name is None and fv.field_name in _ANCHOR_FIELDS:
                anchor_matches.append(_AnchorMatch(
                    field_value=fv,
                    masked_ranges=list(masked or []),
                    own_range=(a_start, a_end),
                    instance_id=instance_id,
                ))
            if fv.sub_field_name is None and fv.field_name == JatsFieldNames.REFERENCE:
                annotated.reference_match_by_instance[instance_id] = (
                    fv.text, a_end - a_start
                )
            _label_tokens_for_blocks(
                annotated, token_index, block_ranges,
                fv.field_name,
                (
                    None if fv.sub_field_name in _SEARCH_ONLY_SUB_FIELDS
                    else fv.sub_field_name
                ),
                instance_id,
                skip_side_columns=fv.field_name in _ANCHOR_FIELDS,
                protect_fields=_protected_fields(fv),
                # A note carries no label of its own: it is matched so the
                # region reads its lines as front matter.  Labelled over what
                # another value holds it loses that value and gives nothing
                # back, which is how a correspondence block took the author's
                # name off the person it names.
                only_unclaimed=fv.field_name in _UNLABELLED_NOTE_FIELDS,
            )
            if fv.field_name == JatsFieldNames.ABSTRACT and fv.sub_field_name is None:
                # The page sets the last line of an abstract under the column
                # beside it, so the lines are read in an order the abstract is
                # not printed in and the match settles for the run before the
                # interruption.
                instance_by_field[fv.field_name] = (
                    instance_id + _finish_what_the_match_left(
                        annotated, token_index, fv, self.config, block_ranges,
                        search_end=(
                            front_matter_end + _FRONT_MATTER_BUFFER
                            if front_matter_end else None
                        ),
                        masked_ranges=(
                            (masked or []) + matched_ranges
                            + token_index.furniture_ranges
                        ),
                        instance_id=instance_id,
                    )
                )
            if (
                fv.field_name in _REPEATED_IN_FRONT_MATTER_FIELDS
                and fv.sub_field_name is None
            ) or _is_printed_once_per_author(fv, declared_affiliations):
                # From the start of the document rather than from this match,
                # with this match taken out: the page sets its Portuguese
                # keyword line above its English one and names the
                # correspondent above the byline, so the printing the deposit's
                # own value answered is as often the second as the first.
                instance_by_field[fv.field_name] = instance_id + _label_repeated_matches(
                    annotated, token_index, fv, self.config,
                    search_start=0,
                    search_end=(
                        front_matter_end + _FRONT_MATTER_BUFFER
                        if front_matter_end else None
                    ),
                    masked_ranges=(
                        (masked or []) + token_index.furniture_ranges
                        + [(a_start, a_end)]
                        # And over what nothing else is holding.  A title says
                        # most of what its own keywords say, and is where the
                        # line would otherwise be found.  A note is not on the
                        # list, because the block that names a correspondent
                        # is where their address is printed again.
                        + [
                            match_range for match_range in matched_ranges
                            if match_range not in note_match_ranges
                        ]
                    ),
                    instance_id=instance_id,
                )
            if fv.field_name in _REPEATED_FRONT_MATTER_FIELDS and fv.sub_field_name is None:
                # To the end of the document rather than to the end of the front
                # matter, which is the abstract and a buffer here and stops
                # short of the second page a preprint server's metadata runs
                # onto.  Every printed occurrence of the article's own
                # identifier is inside its header region -- 2 or 4 lines on each
                # of `ore`'s documents and no line of any other region -- and
                # the furniture is masked, which is where a journal that prints
                # it under every page would put it.
                instance_by_field[fv.field_name] = instance_id + _label_repeated_matches(
                    annotated, token_index, fv, self.config,
                    search_start=a_end, search_end=None,
                    masked_ranges=(masked or []) + token_index.furniture_ranges,
                    instance_id=instance_id,
                    exact=True,
                )

        _label_further_titles(
            annotated, token_index, self.config, title_values,
            search_end=(
                front_matter_end + _FRONT_MATTER_BUFFER if front_matter_end else None
            ),
            masked_ranges=(
                matched_ranges + token_index.cover_ranges
                + token_index.furniture_ranges + token_index.amendments_ranges
            ),
            instance_id=instance_by_field.get(JatsFieldNames.TITLE, 0),
        )

        _label_further_author_names(
            annotated, token_index, self.config, author_name_values,
            search_end=(
                front_matter_end + _FRONT_MATTER_BUFFER if front_matter_end else None
            ),
            masked_ranges=(
                # A note holds nothing, except the box a revised article says
                # what changed in: that one holds everything printed inside it,
                # and a name there is one the amendment cites.
                [
                    match_range for match_range in matched_ranges
                    if match_range not in note_match_ranges
                ]
                + token_index.cover_ranges + token_index.furniture_ranges
                + token_index.amendments_ranges
            ),
            instance_id=instance_by_field.get(JatsFieldNames.AUTHOR, 0),
        )
        _label_further_affiliations(
            annotated, token_index, self.config, affiliation_values,
            search_end=(
                front_matter_end + _FRONT_MATTER_BUFFER if front_matter_end else None
            ),
            masked_ranges=(
                _claimed_ranges(annotated, token_index)
                + token_index.cover_ranges + token_index.furniture_ranges
            ),
            instance_id=instance_by_field.get(JatsFieldNames.AUTHOR_AFF, 0),
        )

        instance_by_field[JatsFieldNames.AUTHOR] = (
            instance_by_field.get(JatsFieldNames.AUTHOR, 0)
            + _give_an_identifier_the_name_before_it(
                annotated, layout_document,
                # Every name the deposit declares, not only the ones that
                # answered elsewhere: a byline printed in the other order
                # leaves a name unmatched, and the page still sets it in front
                # of that author's identifier.
                [
                    field_value for field_value in field_values
                    if field_value.sub_field_name == JatsSubFieldNames.AUTHOR_NAME
                ],
                instance_by_field.get(JatsFieldNames.AUTHOR, 0),
            )
        )

        # Merge per-name REFERENCE_AUTHOR spans into a single <author> element.
        # Separator tokens (commas, semicolons, initials with periods) between
        # consecutively matched names remain unlabeled after per-name SW; these
        # two passes fill the gaps and attach trailing periods on abbreviations.
        _fill_sub_field_gaps(
            annotated, token_index.tokens,
            JatsFieldNames.REFERENCE, JatsSubFieldNames.REFERENCE_AUTHOR,
        )
        _attach_sub_field_trailing_separators(
            annotated, token_index.tokens,
            JatsFieldNames.REFERENCE, JatsSubFieldNames.REFERENCE_AUTHOR,
        )
        # The punctuation a heading is printed with belongs to the heading.
        _attach_sub_field_trailing_separators(
            annotated, token_index.tokens,
            JatsFieldNames.ABSTRACT, JatsSubFieldNames.ABSTRACT_TITLE,
            separators=_HEADING_SEPARATORS,
        )

        _label_the_identifiers_a_reference_sets(annotated)

        # Last of all, because it labels only what nothing has claimed: every
        # other pass has to have finished claiming before it can know that.
        _relabel_anchors_over_what_nothing_explains(
            annotated, token_index, self.config, anchor_matches, matched_ranges,
        )

        # An abstract is a block, so it has the whole of each line it runs down.
        _fill_abstract_lines(annotated, layout_document)
        _give_a_block_the_marker_it_opens_with(annotated, layout_document)
        _give_a_keyword_list_the_punctuation_it_is_printed_with(
            annotated, layout_document
        )
        _give_a_byline_the_marker_behind_it(annotated, layout_document)
        _give_an_affiliation_the_marker_before_it(annotated, layout_document)
        # After every pass that claims, because what it fills is what the page
        # prints inside a value and nothing else explains.
        _give_a_name_the_word_printed_inside_it(annotated, layout_document)
        _join_what_a_line_prints_inside_one_value(annotated, layout_document)
        _release_the_separator_a_value_opens_with(
            annotated, token_index, JatsFieldNames.REVIEWER_AFF
        )
        _release_the_separator_a_value_closes_with(
            annotated, token_index,
            frozenset({JatsFieldNames.AUTHOR_AFF, JatsFieldNames.REVIEWER_AFF}),
        )
        _release_the_words_introducing_what_follows(
            annotated, token_index,
            frozenset({JatsFieldNames.AUTHOR_AFF, JatsFieldNames.REVIEWER_AFF}),
        )
        for statement_field in sorted(_LEAD_IN_STATEMENT_FIELDS):
            _release_the_separator_a_value_opens_with(
                annotated, token_index, statement_field, _LEAD_IN_SEPARATORS
            )

        total = len(field_values)
        if missed_by_field:
            missed = sum(missed_by_field.values())
            LOGGER.warning(
                'Unmatched fields (%d/%d): %s',
                missed, total,
                ', '.join('%s:%d' % (k, v) for k, v in sorted(missed_by_field.items())),
            )
        else:
            LOGGER.info('Aligned all %d field values', total)

        return annotated
