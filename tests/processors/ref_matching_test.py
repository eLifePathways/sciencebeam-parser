from sciencebeam_parser.processors.ref_matching import (
    get_normalized_key_text,
    get_token_prefix_normalized_key_text,
    SimpleContentIdMatcher,
    PartialContentIdMatcher,
    ChainedContentIdMatcher
)


CONTENT_ID_1 = 'id1'
CONTENT_ID_2 = 'id2'

TEXT_1 = 'Text 1'
OTHER_TEXT_1 = 'Other 1'


class TestGetNormalizedKeyText:
    def test_should_convert_to_lower_case(self):
        assert get_normalized_key_text('TeXt') == 'text'

    def test_should_remove_punctuation(self):
        assert get_normalized_key_text('text.,;:') == 'text'

    def test_should_remove_whitespace_characters(self):
        assert get_normalized_key_text('text\n\r\t ') == 'text'

    def test_should_not_remove_digits(self):
        assert get_normalized_key_text('text 123') == 'text123'


class TestGetTokenPrefixNormalizedKeyText:
    def test_should_only_include_initial_letters_of_each_token(self):
        assert get_token_prefix_normalized_key_text('figure 1') == 'f1'

    def test_should_only_include_specified_number_of_prefix_letters_of_each_token(self):
        assert get_token_prefix_normalized_key_text('figure 1', prefix_length=3) == 'fig1'

    def test_should_not_remove_digits(self):
        assert get_token_prefix_normalized_key_text('figure 123') == 'f123'

    def test_should_not_shorted_tokens_containing_digits(self):
        assert get_token_prefix_normalized_key_text('figure x123a') == 'fx123a'


class TestSimpleContentIdMatcher:
    def test_should_match_on_exact_match(self):
        matcher = SimpleContentIdMatcher({
            CONTENT_ID_1: 'Text 1',
            CONTENT_ID_2: OTHER_TEXT_1
        })
        assert matcher.get_id_by_text('Text 1') == CONTENT_ID_1

    def test_should_match_case_insensitive(self):
        matcher = SimpleContentIdMatcher({
            CONTENT_ID_1: 'TeXt 1',
            CONTENT_ID_2: OTHER_TEXT_1
        })
        assert matcher.get_id_by_text('tExt 1') == CONTENT_ID_1

    def test_should_ignore_punctuation(self):
        matcher = SimpleContentIdMatcher({
            CONTENT_ID_1: 'Text 1.',
            CONTENT_ID_2: OTHER_TEXT_1
        })
        assert matcher.get_id_by_text('Text 1:') == CONTENT_ID_1

    def test_should_ignore_whitespace(self):
        matcher = SimpleContentIdMatcher({
            CONTENT_ID_1: ' Text\n1 ',
            CONTENT_ID_2: OTHER_TEXT_1
        })
        assert matcher.get_id_by_text('\nText 1\n') == CONTENT_ID_1

    def test_should_match_on_prefix_and_number(self):
        matcher = SimpleContentIdMatcher({
            CONTENT_ID_1: 'Figure 1',
            CONTENT_ID_2: OTHER_TEXT_1
        })
        assert matcher.get_id_by_text('Fig 1') == CONTENT_ID_1

    def test_should_match_on_prefix_and_number_within_prefix_length(self):
        matcher = SimpleContentIdMatcher({
            CONTENT_ID_1: 'Figure 1',
            CONTENT_ID_2: OTHER_TEXT_1
        }, prefix_length=3)
        assert matcher.get_id_by_text('Fig 1') == CONTENT_ID_1

    def test_should_not_match_on_prefix_and_number_less_than_prefix_length(self):
        matcher = SimpleContentIdMatcher({
            CONTENT_ID_1: 'Figure 1',
            CONTENT_ID_2: OTHER_TEXT_1
        }, prefix_length=4)
        assert not matcher.get_id_by_text('Fig 1')


class TestPartialContentIdMatcher:
    def test_should_not_link_a_text_without_a_capitalised_word(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: 'Quill A. Lantern beetles. J Ent. 2010;1(2):3-9.',
            CONTENT_ID_2: 'Oduya C. Salt marsh. Fen Rev. 2015;12:201-212.'
        })
        assert matcher.get_id_by_text('1, 2 and 3') is None

    def test_should_match_case_insensitive(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: 'Text 1',
            CONTENT_ID_2: OTHER_TEXT_1
        })
        assert matcher.get_id_by_text('TEXT 1') == CONTENT_ID_1

    def test_should_not_count_et_al_as_a_shared_name(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: 'Smith J, Jones K. A title. 2010.',
            CONTENT_ID_2: 'Brown A, et al. Other title. 2012.'
        })
        assert matcher.get_id_by_text('Smith et al.') == CONTENT_ID_1

    def test_should_ignore_punctuation(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: 'Text 1.',
            CONTENT_ID_2: OTHER_TEXT_1
        })
        assert matcher.get_id_by_text('Text 1:') == CONTENT_ID_1

    def test_should_normalize_whitespace(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: ' Text\n1 ',
            CONTENT_ID_2: OTHER_TEXT_1
        })
        assert matcher.get_id_by_text('\nText 1\n') == CONTENT_ID_1

    def test_should_match_on_partial_text_match(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: 'The title, Smith, 1999',
            CONTENT_ID_2: 'Other title, 1999'
        })
        assert matcher.get_id_by_text('Smith 1999') == CONTENT_ID_1

    def test_should_reject_equal_match(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: 'The title, Smith, 1999',
            CONTENT_ID_2: 'Other title, Smith, 1999'
        })
        assert matcher.get_id_by_text('Smith 1999') is None

    def test_should_not_match_on_initial_characters_only(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: 'The title, Smooth',
            CONTENT_ID_2: 'Other title, X'
        })
        assert matcher.get_id_by_text('Smith') is None

    def test_should_not_count_punctuation_as_a_shared_word(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: 'Long, A., Short, B. A title, with commas. J Ex. 2001;3:4-5.',
            CONTENT_ID_2: 'Other title'
        })
        assert matcher.get_id_by_text('87,88') is None

    def test_should_pick_the_reference_sharing_most_words_not_the_first(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: 'Marsh reeds',
            CONTENT_ID_2: 'Marsh reeds sedges'
        })
        assert matcher.get_id_by_text('Marsh Reeds Sedges') == CONTENT_ID_2

    def test_should_reject_a_tie_between_the_top_two(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: 'Marsh',
            CONTENT_ID_2: 'Reeds sedges',
            'id3': 'Reeds sedges'
        })
        assert matcher.get_id_by_text('Reeds Sedges Marsh') is None

    def test_should_require_the_year_of_an_author_year_citation(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: 'Smith J. A title. 1999.',
            CONTENT_ID_2: 'Jones K. Other title. 2004.'
        })
        assert matcher.get_id_by_text('Smith 2004') is None

    def test_should_require_a_name_besides_the_year(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: 'Smith J. A title. 1999.',
            CONTENT_ID_2: 'Jones K. Other title. 2004.'
        })
        assert matcher.get_id_by_text('Treaty 2004') is None

    def test_should_prefer_the_reference_with_the_year_letter(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: 'Smith J. 2004a. A title.',
            CONTENT_ID_2: 'Smith J. 2004b. Other title.'
        })
        assert matcher.get_id_by_text('Smith 2004b') == CONTENT_ID_2

    def test_should_prefer_the_reference_the_first_name_leads(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: 'Jones K, Smith J. 2004. A title.',
            CONTENT_ID_2: 'Smith J, Jones K. 2004. Other title.'
        })
        assert matcher.get_id_by_text('Smith et al., 2004') == CONTENT_ID_2

    def test_should_prefer_the_reference_whose_authors_hold_the_name(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: 'Quill, A. & Marsh, B. (2011). Lantern beetles.',
            CONTENT_ID_2: 'Tal, E. (2011). Salt marsh drainage.'
        })
        assert matcher.get_id_by_text('Marsh 2011') == CONTENT_ID_1

    def test_should_prefer_the_first_author_after_a_capitalised_word_naming_no_one(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: 'Quill A, Oduya C. 2010. A title.',
            CONTENT_ID_2: 'Oduya C, Quill A. 2010. Other title.'
        })
        assert matcher.get_id_by_text('Recently Quill Oduya 2010') == CONTENT_ID_1

    def test_should_match_a_name_in_a_script_without_letter_case(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: '\u738b \u5c0f\u660e. 2019. A title.',
            CONTENT_ID_2: '\u674e \u534e. 2019. Other title.'
        })
        assert matcher.get_id_by_text('\u738b 2019') == CONTENT_ID_1

    def test_should_not_match_a_name_found_only_in_a_title(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: 'Quill A. (2010). Methods for counting beetles.',
            CONTENT_ID_2: 'Oduya C. (2012). Salt marsh.'
        })
        assert matcher.get_id_by_text('Methods 2010') is None

    def test_should_tell_a_name_from_the_same_name_without_accents(self):
        matcher = PartialContentIdMatcher({
            CONTENT_ID_1: 'G\u00e1sp\u00e1r I. (2017). A title.',
            CONTENT_ID_2: 'Gaspar I. (2017). Other title.'
        })
        assert matcher.get_id_by_text('G\u00e1sp\u00e1r 2017') == CONTENT_ID_1


class TestChainedContentIdMatcher:
    def test_should_prefer_first_content_id_matcher(self):
        matcher = ChainedContentIdMatcher([
            SimpleContentIdMatcher({
                CONTENT_ID_1: TEXT_1
            }),
            SimpleContentIdMatcher({
                CONTENT_ID_2: TEXT_1
            })
        ])
        assert matcher.get_id_by_text(TEXT_1) == CONTENT_ID_1

    def test_should_fallback_to_second_content_id_matcher(self):
        matcher = ChainedContentIdMatcher([
            SimpleContentIdMatcher({
                CONTENT_ID_1: OTHER_TEXT_1
            }),
            SimpleContentIdMatcher({
                CONTENT_ID_2: TEXT_1
            })
        ])
        assert matcher.get_id_by_text(TEXT_1) == CONTENT_ID_2

    def test_should_return_none_if_no_matcher_provides_content_id(self):
        matcher = ChainedContentIdMatcher([
            SimpleContentIdMatcher({
                CONTENT_ID_1: OTHER_TEXT_1
            }),
            SimpleContentIdMatcher({
                CONTENT_ID_2: OTHER_TEXT_1
            })
        ])
        assert matcher.get_id_by_text(TEXT_1) is None
