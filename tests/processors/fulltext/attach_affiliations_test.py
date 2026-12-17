from typing import List, Optional

from sciencebeam_parser.document.layout_document import (
    LayoutBlock,
    LayoutPageCoordinates,
    LayoutToken
)
from sciencebeam_parser.document.semantic_document import (
    SemanticAffiliationAddress,
    SemanticAuthor,
    SemanticGivenName,
    SemanticInstitution,
    SemanticMarker,
    SemanticNote,
    SemanticSurname
)
from sciencebeam_parser.processors.fulltext.attach_affiliations import (
    AffiliationLinkRule,
    add_affiliation,
    assign,
    assign_by_sequence,
    attach_affiliations_for_front,
    compute_centroid,
    find_author_index_nearest_to_marker,
    get_affiliation_marker_text,
    get_surname_positions,
    is_marker_within_longer_run,
    match_persons_by_cluster,
    pre_link_by_preceding_author_cluster,
    remove_repeated_affiliations,
    split_by_name_separators
)


def _block(
    text: str,
    x: Optional[float] = None,
    y: Optional[float] = None,
    page: int = 1
) -> LayoutBlock:
    if x is None or y is None:
        return LayoutBlock.for_text(text)
    return LayoutBlock.for_text(
        text, coordinates=LayoutPageCoordinates(x=x, y=y, width=10, height=10, page_number=page)
    )


def _author(
    surname: str,
    given_name: str = '',
    markers: str = '',
    x: Optional[float] = None,
    y: Optional[float] = None
) -> SemanticAuthor:
    author = SemanticAuthor()
    if given_name:
        author.add_content(SemanticGivenName(layout_block=_block(given_name, x, y)))
    author.add_content(SemanticSurname(layout_block=_block(surname, x, y)))
    for marker in markers.split():
        author.add_content(SemanticMarker(layout_block=LayoutBlock.for_text(marker)))
    return author


def _affiliation(  # pylint: disable=too-many-arguments
    institution: str,
    marker: str = '',
    x: Optional[float] = None,
    y: Optional[float] = None,
    page: int = 1,
    other_text: str = ''
) -> SemanticAffiliationAddress:
    affiliation = SemanticAffiliationAddress(content_id=institution)
    if marker:
        affiliation.add_content(SemanticMarker(layout_block=LayoutBlock.for_text(marker)))
    affiliation.add_content(SemanticInstitution(layout_block=_block(institution, x, y, page)))
    if other_text:
        affiliation.add_content(SemanticNote(layout_block=LayoutBlock.for_text(other_text)))
    return affiliation


def _attached(authors: List[SemanticAuthor]) -> List[List[str]]:
    return [[aff.content_id or '' for aff in author.affiliations] for author in authors]


def _rules(authors: List[SemanticAuthor]) -> List[List[str]]:
    return [[link.rule for link in author.affiliation_links] for author in authors]


def _guesses(authors: List[SemanticAuthor]) -> List[List[bool]]:
    return [[link.is_guess for link in author.affiliation_links] for author in authors]


class TestGetAffiliationMarkerText:
    def test_should_keep_several_markers_as_one_string_as_grobid_does(self):
        assert get_affiliation_marker_text(_affiliation('Inst', marker='1, 2')) == '1, 2'

    def test_should_return_empty_string_without_marker(self):
        assert get_affiliation_marker_text(_affiliation('Inst')) == ''


class TestIsMarkerWithinLongerRun:
    def test_should_reject_a_digit_within_a_longer_number(self):
        assert is_marker_within_longer_run('Smith 12', '1', 6)
        assert is_marker_within_longer_run('Smith 21', '1', 7)
        assert not is_marker_within_longer_run('Smith 1,2', '1', 6)

    def test_should_reject_a_letter_within_a_word(self):
        assert is_marker_within_longer_run('Smith ab', 'a', 6)
        assert not is_marker_within_longer_run('Smith a,b', 'a', 6)

    def test_should_reject_an_asterisk_within_a_longer_run(self):
        assert is_marker_within_longer_run('Smith **', '*', 6)
        assert is_marker_within_longer_run('Smith ***', '**', 6)
        assert not is_marker_within_longer_run('Smith **', '**', 6)

    def test_should_check_the_character_right_before_a_marker_at_the_second_position(self):
        assert is_marker_within_longer_run('12 Smith', '2', 1)

    def test_should_accept_a_longer_marker_wherever_it_is(self):
        assert not is_marker_within_longer_run('Smith 112', '11', 6)


class TestGetSurnamePositions:
    def test_should_find_each_surname_after_the_one_before(self):
        text = 'l. wang 1 , j. wang 2'
        assert get_surname_positions([_author('Wang'), _author('Wang')], text) == [3, 15]

    def test_should_mark_a_surname_not_found(self):
        assert get_surname_positions([_author('Other'), _author('Smith')], 'john smith') == [-1, 5]


class TestFindAuthorIndexNearestToMarker:
    def test_should_pick_the_author_whose_surname_ends_nearest(self):
        text = 'John Smith 1 , Maria Madison 2'
        authors = [_author('Smith', 'John'), _author('Madison', 'Maria')]
        positions = get_surname_positions(authors, text.lower())
        assert find_author_index_nearest_to_marker(authors, positions, text.index('2'), set()) == 1
        assert find_author_index_nearest_to_marker(authors, positions, text.index('1'), set()) == 0

    def test_should_skip_an_author_already_given_the_affiliation(self):
        text = 'John Smith 1 , Maria Madison 1'
        authors = [_author('Smith', 'John'), _author('Madison', 'Maria')]
        positions = get_surname_positions(authors, text.lower())
        assert find_author_index_nearest_to_marker(authors, positions, text.index('1'), {0}) == 1

    def test_should_leave_out_a_surname_missing_from_the_text(self):
        text = 'John Smith 1'
        authors = [_author('Other'), _author('Smith', 'John')]
        positions = get_surname_positions(authors, text.lower())
        assert find_author_index_nearest_to_marker(authors, positions, text.index('1'), set()) == 1
        assert find_author_index_nearest_to_marker([_author('Other')], [-1], 11, set()) is None


class TestAssign:
    def test_should_give_a_lone_affiliation_to_every_author(self):
        authors = [_author('Smith'), _author('Madison')]
        assign(authors, [_affiliation('Inst1')], 'Smith Madison')
        assert _attached(authors) == [['Inst1'], ['Inst1']]

    def test_should_give_a_lone_author_every_affiliation(self):
        authors = [_author('Smith')]
        assign(authors, [_affiliation('Inst1'), _affiliation('Inst2')], 'Smith')
        assert _attached(authors) == [['Inst1', 'Inst2']]

    def test_should_keep_a_lone_author_linked_by_markers_to_those(self):
        authors = [_author('Smith', markers='1')]
        assign(authors, [_affiliation('Inst1', '1'), _affiliation('Inst2')], 'Smith 1')
        assert _attached(authors) == [['Inst1']]

    def test_should_attach_by_the_markers_recorded_on_the_authors_first(self):
        # the leading markers are recorded on the author before them, which the
        # direct marker matching reads as they are
        authors = [_author('Smith', 'John', markers='1'), _author('Madison', 'Maria', markers='2')]
        assign(
            authors,
            [_affiliation('Inst1', '1'), _affiliation('Inst2', '2')],
            'John Smith 1 , Maria Madison 2'
        )
        assert _attached(authors) == [['Inst1'], ['Inst2']]

    def test_should_attach_by_the_position_of_the_marker_in_the_author_text(self):
        # no author carries the marker the name model missed, so the text decides
        authors = [_author('Smith', 'John'), _author('Madison', 'Maria')]
        assign(
            authors,
            [_affiliation('Inst1', '1'), _affiliation('Inst2', '2')],
            'John Smith 2 , Maria Madison 1'
        )
        assert _attached(authors) == [['Inst2'], ['Inst1']]

    def test_should_attach_an_affiliation_to_each_author_carrying_its_marker(self):
        authors = [_author('Smith', 'John'), _author('Madison', 'Maria'), _author('Lee', 'Kim')]
        assign(
            authors,
            [_affiliation('Inst1', '1'), _affiliation('Inst2', '2')],
            'John Smith 1,2 , Maria Madison 1 , Kim Lee 2'
        )
        assert _attached(authors) == [['Inst1', 'Inst2'], ['Inst1'], ['Inst2']]

    def test_should_not_take_a_digit_of_a_longer_number_for_a_marker(self):
        authors = [_author('Smith', 'John'), _author('Madison', 'Maria')]
        assign(
            authors,
            [_affiliation('Inst1', '1'), _affiliation('Inst2', '12')],
            'John Smith 12 , Maria Madison 1'
        )
        assert _attached(authors) == [['Inst2'], ['Inst1']]

    def test_should_not_attach_the_same_affiliation_to_an_author_twice(self):
        authors = [_author('Smith', 'John', markers='1'), _author('Madison', 'Maria', markers='2')]
        assign(
            authors,
            [_affiliation('Inst1', '1'), _affiliation('Inst2', '2')],
            'John Smith 1 , Maria Madison 2'
        )
        assert _attached(authors) == [['Inst1'], ['Inst2']]

    def test_should_give_a_floating_author_the_nearest_unattached_affiliation_on_the_page(self):
        authors = [
            _author('Smith', 'John', markers='1', x=10, y=10),
            _author('Madison', 'Maria', x=200, y=10)
        ]
        assign(
            authors,
            [
                _affiliation('Inst1', '1', x=10, y=50),
                _affiliation('Inst2', x=200, y=50),
                _affiliation('Inst3', x=200, y=400)
            ],
            'John Smith 1 , Maria Madison'
        )
        assert _attached(authors) == [['Inst1'], ['Inst2']]

    def test_should_prefer_an_affiliation_on_the_same_page(self):
        authors = [
            _author('Smith', 'John', markers='1', x=10, y=10),
            _author('Madison', x=10, y=20)
        ]
        assign(
            authors,
            [
                _affiliation('Inst1', '1', x=10, y=50),
                _affiliation('Inst2', x=10, y=25, page=2),
                _affiliation('Inst3', x=500, y=700)
            ],
            'John Smith 1 , Madison'
        )
        assert _attached(authors)[1][0] == 'Inst3'

    def test_should_deal_the_remaining_affiliations_out_in_sequence_without_positions(self):
        authors = [_author('Smith'), _author('Madison')]
        assign(authors, [_affiliation('Inst1'), _affiliation('Inst2')], 'Smith Madison')
        assert _attached(authors) == [['Inst1'], ['Inst2']]

    def test_should_do_nothing_without_authors_or_affiliations(self):
        authors = [_author('Smith')]
        assign(authors, [], 'Smith')
        assign([], [_affiliation('Inst1')], '')
        assert _attached(authors) == [[]]


class TestAssignBySequence:
    def test_should_give_every_floating_author_all_affiliations_where_there_are_fewer(self):
        authors = [_author('Smith'), _author('Madison'), _author('Lee')]
        assign_by_sequence(authors, [_affiliation('Inst1'), _affiliation('Inst2')])
        assert _attached(authors) == [['Inst1', 'Inst2']] * 3

    def test_should_pair_them_in_order_otherwise(self):
        authors = [_author('Smith'), _author('Madison')]
        assign_by_sequence(
            authors, [_affiliation('Inst1'), _affiliation('Inst2'), _affiliation('Inst3')]
        )
        assert _attached(authors) == [['Inst1'], ['Inst2']]


class TestComputeCentroid:
    def test_should_average_the_positions_and_keep_the_first_page(self):
        tokens = [
            LayoutToken('a', coordinates=LayoutPageCoordinates(0, 10, 1, 1, page_number=2)),
            LayoutToken('b', coordinates=LayoutPageCoordinates(20, 30, 1, 1, page_number=3)),
            LayoutToken('c')
        ]
        assert compute_centroid(tokens) == (10.0, 20.0, 2)

    def test_should_return_none_without_positions(self):
        assert compute_centroid([LayoutToken('a')]) is None


class TestSplitByNameSeparators:
    def test_should_cut_at_a_comma_or_an_and(self):
        spans = split_by_name_separators(LayoutBlock.for_text('A. Smith, B. Jones and C. Lee'))
        assert [LayoutBlock.for_tokens(span).text for span in spans] == [
            'A. Smith', 'B. Jones', 'C. Lee'
        ]


class TestMatchPersonsByCluster:
    def test_should_match_the_author_whose_surname_runs_through_the_span(self):
        authors = [_author('Smith', 'John'), _author('Lin', 'Kim'), _author('Li', 'Wei')]
        tokens = list(LayoutBlock.for_text('Kim Lin').iter_all_tokens())
        assert match_persons_by_cluster(tokens, authors) == [authors[1]]

    def test_should_match_several_authors_named_without_a_separator_by_their_initials(self):
        authors = [_author('Atkinson', 'Mark'), _author('van Willigenburg', 'Stephanie')]
        tokens = list(LayoutBlock.for_text('M.D. Atkinson S.J. van Willigenburg').iter_all_tokens())
        assert match_persons_by_cluster(tokens, authors) == authors

    def test_should_tell_authors_sharing_a_surname_apart_by_the_leading_initial(self):
        authors = [_author('Wang', 'Li'), _author('Wang', 'Jun')]
        tokens = list(LayoutBlock.for_text('J. Wang').iter_all_tokens())
        assert match_persons_by_cluster(tokens, authors) == [authors[1]]

    def test_should_match_nobody_without_a_capitalised_word(self):
        assert match_persons_by_cluster(
            list(LayoutBlock.for_text('smith').iter_all_tokens()), [_author('Smith')]
        ) == []


class TestPreLinkByPrecedingAuthorCluster:
    def test_should_link_an_affiliation_to_the_authors_of_the_blocks_before_it(self):
        authors = [_author('Smith', 'John'), _author('Madison', 'Maria'), _author('Lee', 'Kim')]
        aff_1 = _affiliation('Inst1')
        aff_2 = _affiliation('Inst2')
        pre_link_by_preceding_author_cluster(authors, [aff_1, aff_2], [
            ('<author>', LayoutBlock.for_text('John Smith')),
            ('<author>', LayoutBlock.for_text('Maria Madison')),
            ('<affiliation>', aff_1.merged_block),
            ('other', LayoutBlock.for_text('Footnote')),
            ('<author>', LayoutBlock.for_text('Kim Lee')),
            ('<affiliation>', aff_2.merged_block)
        ])
        assert _attached(authors) == [['Inst1'], ['Inst1'], ['Inst2']]

    def test_should_stop_walking_back_at_a_cluster_that_is_not_an_author(self):
        authors = [_author('Smith', 'John')]
        aff_1 = _affiliation('Inst1')
        pre_link_by_preceding_author_cluster(authors, [aff_1], [
            ('<author>', LayoutBlock.for_text('John Smith')),
            ('other', LayoutBlock.for_text('Footnote')),
            ('<affiliation>', aff_1.merged_block)
        ])
        assert _attached(authors) == [[]]

    def test_should_do_nothing_where_any_marker_exists(self):
        authors = [_author('Smith', 'John', markers='1')]
        aff_1 = _affiliation('Inst1')
        pre_link_by_preceding_author_cluster(authors, [aff_1], [
            ('<author>', LayoutBlock.for_text('John Smith')),
            ('<affiliation>', aff_1.merged_block)
        ])
        assert _attached(authors) == [[]]


class TestAttachAffiliationsForFront:
    def test_should_attach_by_markers_before_the_pre_link(self):
        # with markers the pre-link stands aside, even where the header's blocks
        # would pair the affiliations the other way round
        authors = [_author('Smith', 'John', markers='2'), _author('Madison', 'Maria', markers='1')]
        aff_1 = _affiliation('Inst1', '1')
        aff_2 = _affiliation('Inst2', '2')
        attach_affiliations_for_front(authors, [aff_1, aff_2], 'John Smith 2\tMaria Madison 1', [
            ('<author>', LayoutBlock.for_text('John Smith')),
            ('<affiliation>', aff_1.merged_block),
            ('<author>', LayoutBlock.for_text('Maria Madison')),
            ('<affiliation>', aff_2.merged_block)
        ])
        assert _attached(authors) == [['Inst2'], ['Inst1']]

    def test_should_pre_link_without_markers(self):
        authors = [_author('Smith', 'John'), _author('Madison', 'Maria')]
        aff_1 = _affiliation('Inst1')
        aff_2 = _affiliation('Inst2')
        attach_affiliations_for_front(authors, [aff_1, aff_2], 'John Smith\tMaria Madison', [
            ('<author>', LayoutBlock.for_text('John Smith')),
            ('<affiliation>', aff_1.merged_block),
            ('<author>', LayoutBlock.for_text('Maria Madison')),
            ('<affiliation>', aff_2.merged_block)
        ])
        assert _attached(authors) == [['Inst1'], ['Inst2']]


class TestAddAffiliation:
    def test_should_take_the_guess_from_the_rule(self):
        author = _author('Smith')
        add_affiliation(author, _affiliation('Inst1'), AffiliationLinkRule.MARKER)
        add_affiliation(author, _affiliation('Inst2'), AffiliationLinkRule.PROXIMITY)
        assert _guesses([author]) == [[False, True]]

    def test_should_replace_a_guessed_link_by_a_confident_one(self):
        author = _author('Smith')
        affiliation = _affiliation('Inst1')
        add_affiliation(author, affiliation, AffiliationLinkRule.SEQUENCE)
        add_affiliation(author, affiliation, AffiliationLinkRule.LONE_AFFILIATION)
        assert _rules([author]) == [[AffiliationLinkRule.LONE_AFFILIATION]]
        assert _guesses([author]) == [[False]]

    def test_should_keep_a_confident_link_over_a_later_guess(self):
        author = _author('Smith')
        affiliation = _affiliation('Inst1')
        add_affiliation(author, affiliation, AffiliationLinkRule.MARKER)
        add_affiliation(author, affiliation, AffiliationLinkRule.SEQUENCE)
        assert _rules([author]) == [[AffiliationLinkRule.MARKER]]


class TestAffiliationLinkRules:
    def test_should_record_markers_as_confident(self):
        authors = [_author('Smith', 'John', markers='1'), _author('Madison', 'Maria')]
        assign(
            authors,
            [_affiliation('Inst1', '1'), _affiliation('Inst2', '2')],
            'John Smith 1 , Maria Madison 2'
        )
        assert _rules(authors) == [
            [AffiliationLinkRule.MARKER], [AffiliationLinkRule.MARKER_IN_AUTHOR_TEXT]
        ]
        assert _guesses(authors) == [[False], [False]]

    def test_should_record_a_lone_affiliation_as_confident(self):
        authors = [_author('Smith'), _author('Madison')]
        assign(authors, [_affiliation('Inst1')], 'Smith Madison')
        assert _rules(authors) == [[AffiliationLinkRule.LONE_AFFILIATION]] * 2
        assert _guesses(authors) == [[False], [False]]

    def test_should_record_a_lone_author_as_confident(self):
        authors = [_author('Smith')]
        assign(authors, [_affiliation('Inst1'), _affiliation('Inst2')], 'Smith')
        assert _rules(authors) == [[AffiliationLinkRule.LONE_AUTHOR] * 2]
        assert _guesses(authors) == [[False, False]]

    def test_should_record_a_sequence_as_a_guess(self):
        authors = [_author('Smith'), _author('Madison')]
        assign(authors, [_affiliation('Inst1'), _affiliation('Inst2')], 'Smith Madison')
        assert _rules(authors) == [[AffiliationLinkRule.SEQUENCE]] * 2
        assert _guesses(authors) == [[True], [True]]

    def test_should_record_proximity_as_a_guess_and_leave_the_rest_unlinked(self):
        authors = [
            _author('Smith', 'John', markers='1', x=10, y=10),
            _author('Madison', 'Maria', x=200, y=10)
        ]
        assign(
            authors,
            [
                _affiliation('Inst1', '1', x=10, y=50),
                _affiliation('Inst2', x=200, y=50),
                _affiliation('Inst3', x=200, y=400)
            ],
            'John Smith 1 , Maria Madison'
        )
        assert _rules(authors) == [[AffiliationLinkRule.MARKER], [AffiliationLinkRule.PROXIMITY]]
        assert _guesses(authors) == [[False], [True]]

    def test_should_not_use_proximity_where_all_authors_come_from_one_block(self):
        authors = [
            _author('Smith', 'John', markers='1', x=10, y=10),
            _author('Madison', 'Maria', x=200, y=10),
            _author('Lee', 'Kim', x=400, y=10)
        ]
        aff_1 = _affiliation('Inst1', '1', x=10, y=50)
        aff_2 = _affiliation('Inst2', x=200, y=60)
        aff_3 = _affiliation('Inst3', x=200, y=70)
        assign(
            authors,
            [aff_1, aff_2, aff_3],
            'John Smith 1 , Maria Madison , Kim Lee',
            [
                ('<author>', LayoutBlock.for_text('John Smith 1 , Maria Madison , Kim Lee')),
                ('<affiliation>', LayoutBlock.merge_blocks([
                    aff_1.merged_block, aff_2.merged_block, aff_3.merged_block
                ]))
            ]
        )
        assert _rules(authors)[1:] == [[AffiliationLinkRule.SEQUENCE]] * 2
        assert _attached(authors) == [['Inst1'], ['Inst2'], ['Inst3']]


class TestPreLinkGuesses:
    def test_should_record_one_affiliation_for_several_authors_as_confident(self):
        authors = [_author('Smith', 'John'), _author('Madison', 'Maria')]
        aff_1 = _affiliation('Inst1')
        pre_link_by_preceding_author_cluster(authors, [aff_1], [
            ('<author>', LayoutBlock.for_text('John Smith, Maria Madison')),
            ('<affiliation>', aff_1.merged_block)
        ])
        assert _rules(authors) == [[AffiliationLinkRule.PRE_LINK]] * 2
        assert _guesses(authors) == [[False], [False]]

    def test_should_record_several_affiliations_for_one_author_as_confident(self):
        authors = [_author('Smith', 'John')]
        aff_1 = _affiliation('Inst1')
        aff_2 = _affiliation('Inst2')
        pre_link_by_preceding_author_cluster(authors, [aff_1, aff_2], [
            ('<author>', LayoutBlock.for_text('John Smith')),
            ('<affiliation>', LayoutBlock.merge_blocks([aff_1.merged_block, aff_2.merged_block]))
        ])
        assert _guesses(authors) == [[False, False]]

    def test_should_record_several_affiliations_for_several_authors_as_guesses(self):
        authors = [_author('Smith', 'John'), _author('Madison', 'Maria')]
        aff_1 = _affiliation('Inst1')
        aff_2 = _affiliation('Inst2')
        pre_link_by_preceding_author_cluster(authors, [aff_1, aff_2], [
            ('<author>', LayoutBlock.for_text('John Smith, Maria Madison')),
            ('<affiliation>', LayoutBlock.merge_blocks([aff_1.merged_block, aff_2.merged_block]))
        ])
        assert _attached(authors) == [['Inst1', 'Inst2'], ['Inst1', 'Inst2']]
        assert _guesses(authors) == [[True, True], [True, True]]


class TestWithoutGuesses:
    def test_should_leave_affiliations_unlinked_that_only_a_sequence_would_link(self):
        authors = [_author('Smith'), _author('Madison')]
        assign(
            authors, [_affiliation('Inst1'), _affiliation('Inst2')], 'Smith Madison',
            link_guesses=False
        )
        assert _attached(authors) == [[], []]

    def test_should_leave_an_affiliation_unlinked_that_only_proximity_would_link(self):
        authors = [
            _author('Smith', 'John', markers='1', x=10, y=10),
            _author('Madison', 'Maria', x=200, y=10)
        ]
        assign(
            authors,
            [_affiliation('Inst1', '1', x=10, y=50), _affiliation('Inst2', x=200, y=50)],
            'John Smith 1 , Maria Madison',
            link_guesses=False
        )
        assert _attached(authors) == [['Inst1'], []]

    def test_should_keep_the_confident_links(self):
        authors = [_author('Smith'), _author('Madison')]
        assign(authors, [_affiliation('Inst1')], 'Smith Madison', link_guesses=False)
        assert _attached(authors) == [['Inst1'], ['Inst1']]

    def test_should_not_pre_link_several_affiliations_to_several_authors(self):
        authors = [_author('Smith', 'John'), _author('Madison', 'Maria')]
        aff_1 = _affiliation('Inst1')
        aff_2 = _affiliation('Inst2')
        pre_link_by_preceding_author_cluster(authors, [aff_1, aff_2], [
            ('<author>', LayoutBlock.for_text('John Smith, Maria Madison')),
            ('<affiliation>', LayoutBlock.merge_blocks([aff_1.merged_block, aff_2.merged_block]))
        ], link_guesses=False)
        assert _attached(authors) == [[], []]

    def test_should_still_pre_link_one_affiliation_to_several_authors(self):
        authors = [_author('Smith', 'John'), _author('Madison', 'Maria')]
        aff_1 = _affiliation('Inst1')
        pre_link_by_preceding_author_cluster(authors, [aff_1], [
            ('<author>', LayoutBlock.for_text('John Smith, Maria Madison')),
            ('<affiliation>', aff_1.merged_block)
        ], link_guesses=False)
        assert _attached(authors) == [['Inst1'], ['Inst1']]


class TestRemoveRepeatedAffiliations:
    def test_should_keep_one_link_of_an_author_to_two_copies_of_an_affiliation(self):
        author = _author('Smith')
        copy_1, copy_2 = _affiliation('Inst1', '1'), _affiliation('Inst1', '1')
        add_affiliation(author, copy_1, AffiliationLinkRule.MARKER)
        add_affiliation(author, copy_2, AffiliationLinkRule.MARKER)
        repeated = remove_repeated_affiliations([author], [copy_1, copy_2])
        assert author.affiliations == [copy_1]
        assert repeated == [copy_2]

    def test_should_keep_the_confident_link_over_a_guess(self):
        author = _author('Smith')
        copy_1, copy_2 = _affiliation('Inst1'), _affiliation('Inst1')
        add_affiliation(author, copy_1, AffiliationLinkRule.SEQUENCE)
        add_affiliation(author, copy_2, AffiliationLinkRule.MARKER)
        remove_repeated_affiliations([author], [copy_1, copy_2])
        assert author.affiliations == [copy_2]

    def test_should_remove_an_unlinked_copy_of_a_linked_affiliation(self):
        author = _author('Smith')
        linked, unlinked = _affiliation('Inst1', '1'), _affiliation('Inst1')
        add_affiliation(author, linked, AffiliationLinkRule.MARKER)
        assert remove_repeated_affiliations([author], [linked, unlinked]) == [unlinked]

    def test_should_remove_a_second_unlinked_copy(self):
        first, second = _affiliation('Inst1'), _affiliation('Inst1')
        assert remove_repeated_affiliations([_author('Smith')], [first, second]) == [second]

    def test_should_keep_copies_linked_to_different_authors(self):
        smith, madison = _author('Smith'), _author('Madison')
        copy_1, copy_2 = _affiliation('Inst1', '1'), _affiliation('Inst1', '2')
        add_affiliation(smith, copy_1, AffiliationLinkRule.MARKER)
        add_affiliation(madison, copy_2, AffiliationLinkRule.MARKER)
        assert not remove_repeated_affiliations([smith, madison], [copy_1, copy_2])
        assert [smith.affiliations, madison.affiliations] == [[copy_1], [copy_2]]

    def test_should_keep_affiliations_differing_only_in_a_number(self):
        author = _author('Smith')
        hospital_1, hospital_2 = _affiliation('Hospital No. 1'), _affiliation('Hospital No. 2')
        add_affiliation(author, hospital_1, AffiliationLinkRule.MARKER)
        add_affiliation(author, hospital_2, AffiliationLinkRule.MARKER)
        assert not remove_repeated_affiliations([author], [hospital_1, hospital_2])
        assert author.affiliations == [hospital_1, hospital_2]

    def test_should_keep_affiliations_of_the_same_text_under_different_markers(self):
        affiliation_a, affiliation_b = _affiliation('Inst1', 'a'), _affiliation('Inst1', 'b')
        assert not remove_repeated_affiliations(
            [_author('Smith')], [affiliation_a, affiliation_b]
        )

    def test_should_remove_an_unmarked_copy_of_a_marked_affiliation(self):
        author = _author('Smith')
        marked, unmarked = _affiliation('Inst1', '1'), _affiliation('Inst1')
        add_affiliation(author, marked, AffiliationLinkRule.MARKER)
        assert remove_repeated_affiliations([author], [marked, unmarked]) == [unmarked]

    def test_should_keep_marked_affiliations_after_an_unmarked_copy(self):
        unmarked, marked_a, marked_b = (
            _affiliation('Inst1'), _affiliation('Inst1', 'a'), _affiliation('Inst1', 'b')
        )
        assert remove_repeated_affiliations(
            [_author('Smith')], [unmarked, marked_a, marked_b]
        ) == [unmarked]

    def test_should_keep_an_authors_links_to_affiliations_under_different_markers(self):
        author = _author('Smith')
        unmarked, marked_a, marked_b = (
            _affiliation('Inst1'), _affiliation('Inst1', 'a'), _affiliation('Inst1', 'b')
        )
        add_affiliation(author, unmarked, AffiliationLinkRule.MARKER)
        add_affiliation(author, marked_a, AffiliationLinkRule.MARKER)
        add_affiliation(author, marked_b, AffiliationLinkRule.MARKER)
        remove_repeated_affiliations([author], [unmarked, marked_a, marked_b])
        assert author.affiliations == [marked_a, marked_b]

    def test_should_take_a_marker_whatever_its_punctuation(self):
        first, second = _affiliation('Inst1', '1'), _affiliation('Inst1', '1,')
        assert remove_repeated_affiliations([_author('Smith')], [first, second]) == [second]
