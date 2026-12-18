from __future__ import annotations

import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

from benchmarks.affiliation_linking import (
    AFFILIATION_LINKED_FIELD,
    LINKED_SCORING_METHOD,
    LINKED_SCORING_TYPE,
    AuthorAffiliations,
    count_links,
    count_right_links,
    extract_author_affiliations,
    score_linked_affiliations,
)


INSTITUTE_1 = "Institute of Biology, University One, City One, Country One"
INSTITUTE_2 = "Department of Physics, University Two, City Two, Country Two"


def _jats(contribs: str, affs: str = "") -> bytes:
    return f"""<article>
  <front>
    <article-meta>
      <contrib-group>{contribs}{affs}</contrib-group>
    </article-meta>
  </front>
</article>""".encode("utf-8")


def _jats_contrib(surname: str, given_names: str, rids: Sequence[str] = ()) -> str:
    xrefs = "".join(f'<xref ref-type="aff" rid="{rid}"/>' for rid in rids)
    return (
        '<contrib contrib-type="author">'
        f"<name><surname>{surname}</surname><given-names>{given_names}</given-names></name>"
        f"{xrefs}</contrib>"
    )


def _jats_aff(aff_id: str, text: str, label: Optional[str] = None) -> str:
    label_xml = f"<label>{label}</label>" if label else ""
    return f'<aff id="{aff_id}">{label_xml}{text}</aff>'


def _tei(authors: str) -> bytes:
    return f"""<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader><fileDesc><sourceDesc><biblStruct><analytic>
    {authors}
  </analytic></biblStruct></sourceDesc></fileDesc></teiHeader>
</TEI>""".encode("utf-8")


def _tei_raw_affiliation(text: str, label: Optional[str] = None) -> str:
    label_xml = f"<label>{label}</label> " if label else ""
    return (
        f'<affiliation><note type="raw_affiliation">{label_xml}{text}</note>'
        '<orgName type="institution">Parsed institution</orgName></affiliation>'
    )


def _tei_author(surname: str, forename: str, affiliations: Sequence[str] = ()) -> str:
    return (
        f'<author><persName><forename type="first">{forename}</forename>'
        f"<surname>{surname}</surname></persName>"
        + "".join(_tei_raw_affiliation(text) for text in affiliations)
        + "</author>"
    )


def _tei_dummy_author(affiliations: Sequence[str]) -> str:
    return (
        '<author><note type="dummy_author">Dummy author</note>'
        + "".join(_tei_raw_affiliation(text) for text in affiliations)
        + "</author>"
    )


def _extracted(xml: bytes) -> List[Tuple[str, List[str]]]:
    return [(author.name, author.affiliations) for author in extract_author_affiliations(xml)]


def _counts(gold_xml: bytes, predicted_xml: bytes) -> Dict[str, int]:
    (score,) = score_linked_affiliations(gold_xml, predicted_xml)
    return {
        key: score["match_score"][key]
        for key in ("true_positive", "false_positive", "false_negative")
    }


def _author(name: str, affiliations: Sequence[str] = ()) -> AuthorAffiliations:
    return AuthorAffiliations(name, list(affiliations))


GOLD_TWO_AUTHORS = _jats(
    _jats_contrib("Smith", "Jo", ["aff1"]) + _jats_contrib("Jones", "Al", ["aff2"]),
    _jats_aff("aff1", INSTITUTE_1) + _jats_aff("aff2", INSTITUTE_2),
)


class TestExtractAuthorAffiliationsFromJats:
    def test_should_follow_the_xref_of_an_author_to_its_affiliation(self):
        assert _extracted(GOLD_TWO_AUTHORS) == [
            ("Jo Smith", [INSTITUTE_1]),
            ("Al Jones", [INSTITUTE_2]),
        ]

    def test_should_follow_several_ids_in_one_xref(self):
        xml = _jats(
            '<contrib contrib-type="author"><name><surname>Smith</surname></name>'
            '<xref ref-type="aff" rid="aff1 aff2"/></contrib>',
            _jats_aff("aff1", INSTITUTE_1) + _jats_aff("aff2", INSTITUTE_2),
        )
        assert _extracted(xml) == [("Smith", [INSTITUTE_1, INSTITUTE_2])]

    def test_should_find_an_affiliation_outside_the_contrib_group(self):
        xml = b"""<article><front><article-meta>
          <contrib-group>
            <contrib contrib-type="author"><name><surname>Smith</surname></name>
              <xref ref-type="aff" rid="aff1"/></contrib>
          </contrib-group>
          <aff id="aff1">Institute 1</aff>
        </article-meta></front></article>"""
        assert _extracted(xml) == [("Smith", ["Institute 1"])]

    def test_should_fall_back_to_an_affiliation_nested_in_the_contrib(self):
        xml = _jats(
            '<contrib contrib-type="author"><name><surname>Smith</surname></name>'
            f"<aff>{INSTITUTE_1}</aff></contrib>"
        )
        assert _extracted(xml) == [("Smith", [INSTITUTE_1])]

    def test_should_leave_the_label_out_of_the_affiliation_text(self):
        xml = _jats(
            _jats_contrib("Smith", "Jo", ["aff1"]),
            _jats_aff("aff1", INSTITUTE_1, label="1"),
        )
        assert _extracted(xml) == [("Jo Smith", [INSTITUTE_1])]

    def test_should_take_the_original_institution_alone_where_the_gold_has_one(self):
        xml = _jats(
            _jats_contrib("Smith", "Jo", ["aff1"]),
            '<aff id="aff1"><institution content-type="original">'
            "Institute 1, City 1, Country 1</institution>"
            '<institution content-type="orgname">Institute 1</institution>'
            "<country>Country 1</country></aff>",
        )
        assert _extracted(xml) == [("Jo Smith", ["Institute 1, City 1, Country 1"])]

    def test_should_record_no_link_for_an_author_linked_by_position_only(self):
        xml = _jats(_jats_contrib("Smith", "Jo"), _jats_aff("aff1", INSTITUTE_1))
        assert _extracted(xml) == [("Jo Smith", [])]

    def test_should_ignore_an_xref_to_an_affiliation_that_is_not_there(self):
        xml = _jats(_jats_contrib("Smith", "Jo", ["missing"]))
        assert _extracted(xml) == [("Jo Smith", [])]

    def test_should_give_a_collaboration_no_name(self):
        xml = _jats(
            '<contrib contrib-type="author"><collab>The Consortium</collab>'
            '<xref ref-type="aff" rid="aff1"/></contrib>',
            _jats_aff("aff1", INSTITUTE_1),
        )
        assert _extracted(xml) == [("", [INSTITUTE_1])]


class TestExtractAuthorAffiliationsFromTei:
    def test_should_take_the_affiliations_nested_in_each_author(self):
        xml = _tei(
            _tei_author("Smith", "Jo", [INSTITUTE_1, INSTITUTE_2])
            + _tei_author("Jones", "Al")
        )
        assert _extracted(xml) == [
            ("Jo Smith", [INSTITUTE_1, INSTITUTE_2]),
            ("Al Jones", []),
        ]

    def test_should_leave_the_label_out_of_the_raw_affiliation(self):
        xml = _tei(
            "<author><persName><surname>Smith</surname></persName>"
            + _tei_raw_affiliation(INSTITUTE_1, label="1")
            + "</author>"
        )
        assert _extracted(xml) == [("Smith", [INSTITUTE_1])]

    def test_should_fall_back_to_the_parsed_fields_without_a_raw_affiliation(self):
        xml = _tei(
            "<author><persName><surname>Smith</surname></persName><affiliation>"
            '<orgName type="department">Department 1</orgName>'
            '<orgName type="institution">Institute 1</orgName>'
            "<address><settlement>City 1</settlement><country>Country 1</country></address>"
            "</affiliation></author>"
        )
        assert _extracted(xml) == [("Smith", ["Department 1 Institute 1 City 1 Country 1"])]

    def test_should_give_a_dummy_author_no_name(self):
        assert _extracted(_tei(_tei_dummy_author([INSTITUTE_1]))) == [("", [INSTITUTE_1])]

    def test_should_not_take_a_collaboration_as_an_affiliation(self):
        xml = _tei(
            "<author><persName><surname>Smith</surname></persName><affiliation>"
            '<orgName type="collaboration">The Consortium</orgName>'
            "</affiliation></author>"
        )
        assert _extracted(xml) == [("Smith", [])]


class TestCountRightLinks:
    def test_should_take_the_same_affiliation_in_another_order_and_case(self):
        gold = "Department of Physics, University Two"
        assert count_right_links(
            [gold], ["university two department of physics"], [INSTITUTE_1, gold]
        ) == 1

    def test_should_take_an_affiliation_cut_down_to_its_institution(self):
        assert count_right_links(
            ["University of Nowhere"],
            ["Professor of Invented Studies at the University of Nowhere"],
            ["University of Nowhere"],
        ) == 1

    def test_should_not_take_text_that_is_no_attempt_at_an_affiliation(self):
        assert count_right_links(
            ["University of Nowhere"], ["Jo Smith, Al Jones"], ["University of Nowhere"]
        ) == 0

    def test_should_not_take_an_attempt_at_another_affiliation_of_the_document(self):
        assert count_right_links([INSTITUTE_1], [INSTITUTE_2], [INSTITUTE_1, INSTITUTE_2]) == 0

    def test_should_count_each_gold_affiliation_once(self):
        assert count_right_links(
            [INSTITUTE_1], [INSTITUTE_1, INSTITUTE_1 + "."], [INSTITUTE_1]
        ) == 1

    def test_should_take_the_authors_own_where_two_affiliations_tie(self):
        own = "Department of Research, Invented Institute of Research and Cardiology"
        other = "Department of Cardiology, Invented Institute of Research and Cardiology"
        assert count_right_links([own], [own], [other, own]) == 1

    def test_should_take_the_authors_own_where_the_gold_adds_a_name_to_each_copy(self):
        own = "Jo Smith (Institute of Invented Studies, University One. Email: jo@one.example)"
        other = "Al Li (Institute of Invented Studies, University One. Email: al@one.example)"
        assert count_right_links(
            [own], ["Institute of Invented Studies, University One."], [other, own]
        ) == 1

    def test_should_take_the_part_of_the_authors_own_that_tells_it_apart(self):
        own = "Professor of Invented Studies at University One, senior fellow at Lab Two"
        other = "Junior fellow at Lab Two"
        assert count_right_links([own], ["senior fellow at Lab Two"], [other, own]) == 1

    def test_should_not_take_a_co_authors_affiliation_given_word_for_word(self):
        own = "Graduate Programme in Invented Studies, Faculty of Invention, University One"
        other = "Faculty of Invention, University One"
        assert count_right_links([own], [other], [other, own]) == 0

    def test_should_not_take_a_co_authors_affiliation_differing_only_in_a_number(self):
        own = "Invented Hospital No. 1, City One"
        other = "Invented Hospital No. 2, City One"
        assert count_right_links([own], [other], [other, own]) == 0

    def test_should_not_take_a_co_authors_affiliation_differing_only_in_a_leading_number(self):
        own = "12 Invented Road, Invented Institute, City One"
        other = "14 Invented Road, Invented Institute, City One"
        assert count_right_links([own], [other], [other, own]) == 0

    def test_should_not_take_a_co_authors_numbered_affiliation_cut_down(self):
        own = "Invented Laboratory 1, Invented Institute, City One"
        other = "Invented Laboratory 2, Invented Institute, City One"
        assert count_right_links(
            [own], ["Invented Laboratory 2, Invented Institute"], [other, own]
        ) == 0

    def test_should_take_the_same_affiliation_under_another_label(self):
        own = "4 Invented Institute, Department of Studies, City One"
        other = "5 Invented Institute, Department of Studies, City One"
        assert count_right_links(
            [own], ["Invented Institute, Department of Studies, City One"], [other, own]
        ) == 1

    def test_should_take_the_authors_own_where_copies_in_the_gold_tie(self):
        own = "Invented Faculty, University One, City One. Email: jo@one.example"
        other = "Invented Faculty, University One, City One. Email: al@one.example"
        predicted = ["Faculty of Invention at University One"]
        assert count_right_links([own], predicted, [other, own]) == 1
        assert count_right_links([own], predicted, [own, other]) == 1

    def test_should_not_take_a_sibling_department_of_the_same_institution(self):
        own = "Department of Plastic Surgery, Invented Hospital, City One"
        other = "Department of Endocrinology, Invented Hospital, City One"
        assert count_right_links([own], [other], [other, own]) == 0

    def test_should_not_take_a_fragment_of_the_authors_own(self):
        own = "Institute of Invented Studies, University One, Street One, City One, Country One"
        assert count_right_links([own], ["Country One"], [own]) == 0

    def test_should_not_depend_on_the_order_of_an_authors_affiliations_holding_its_words(self):
        alpha = "Department of Alpha, University One, City One"
        beta = "Department of Beta, University One, City One"
        predicted = ["Department of Alpha University One", "University One, City One"]
        assert count_right_links([alpha, beta], predicted, [alpha, beta]) == count_right_links(
            [beta, alpha], predicted, [beta, alpha]
        )

    def test_should_take_the_authors_own_where_an_accent_is_a_letter_and_a_combining_mark(self):
        own = (
            "Institut Inventé, Département de Biologie Cellulaire et Moléculaire,"
            " 25 rue Une, 75015 Ville Une, Pays Un"
        )
        other = "Département de Biologie, Université de Ville Deux"
        predicted = unicodedata.normalize("NFD", "Département de Biologie Cellulaire")
        assert count_right_links([own], [predicted], [own, other]) == 1

    def test_should_take_the_authors_own_where_a_ligature_is_one_character(self):
        own = (
            "Invented Institute, Department of Biology and Scientific Imaging,"
            " 25 Street One, 75015 City One, Country One"
        )
        other = "Department of Biology, University Two"
        predicted = "Department of Biology and Scienti\ufb01c"
        assert count_right_links([own], [predicted], [own, other]) == 1

    def test_should_not_depend_on_the_order_of_an_authors_affiliations(self):
        both = [INSTITUTE_1, INSTITUTE_2]
        assert count_right_links(both, [INSTITUTE_2, INSTITUTE_1], both) == 2


class TestCountRightLinksOfARepeatedAffiliation:
    def test_should_match_a_gold_affiliation_given_twice_to_two_predicted_copies(self):
        assert count_right_links(
            [INSTITUTE_1, INSTITUTE_1], [INSTITUTE_1, INSTITUTE_1], [INSTITUTE_1]
        ) == 2

    def test_should_match_a_gold_affiliation_given_twice_to_one_predicted_copy_once(self):
        assert count_right_links([INSTITUTE_1, INSTITUTE_1], [INSTITUTE_1], [INSTITUTE_1]) == 1

    def test_should_match_a_copy_of_two_affiliations_differing_only_in_punctuation(self):
        both = ["Institute One, City One", "Institute One; City One"]
        assert count_right_links(both, list(both), both) == 2

    def test_should_take_the_authors_own_copy_spelled_like_a_co_authors(self):
        own = "Institute One, City One"
        other = "Institute One; City One"
        assert count_right_links([own], [other], [other, own]) == 1


class TestCountLinks:
    def test_should_pair_authors_by_full_name_whatever_the_surname_convention(self):
        counts = count_links(
            [_author("Ana Lima Costa", ["a"])],
            [_author("Ana Lima Costa", ["a"])],
        )
        assert counts["true_positive"] == 1

    def test_should_pair_authors_whatever_their_order(self):
        counts = count_links(
            [_author("Jo Smith", [INSTITUTE_1]), _author("Al Jones", [INSTITUTE_2])],
            [_author("Al Jones", [INSTITUTE_2]), _author("Jo Smith", [INSTITUTE_1])],
        )
        assert counts == {"expected_count": 2, "predicted_count": 2, "true_positive": 2}

    def test_should_pair_names_whatever_their_word_order_and_case(self):
        counts = count_links(
            [_author("Lima Ana", [INSTITUTE_1]), _author("BRUNO SOUZA", [INSTITUTE_2])],
            [_author("Ana Lima", [INSTITUTE_1]), _author("Bruno Souza", [INSTITUTE_2])],
        )
        assert counts == {"expected_count": 2, "predicted_count": 2, "true_positive": 2}

    def test_should_pair_names_whatever_their_accents(self):
        counts = count_links(
            [_author("Ana Lima Conceição", [INSTITUTE_1])],
            [_author("Ana Lima Conceicao", [INSTITUTE_1])],
        )
        assert counts["true_positive"] == 1

    def test_should_not_pair_names_without_a_word_in_common(self):
        counts = count_links(
            [_author("Ana Lima", [INSTITUTE_1]), _author("Bruno Souza", [INSTITUTE_2])],
            [_author("Ana Lima", [INSTITUTE_1]), _author("Department of Physics", [INSTITUTE_2])],
        )
        assert counts == {"expected_count": 2, "predicted_count": 2, "true_positive": 1}

    def test_should_miss_every_link_of_an_author_without_a_partner(self):
        counts = count_links([_author("Jo Smith", [INSTITUTE_1, INSTITUTE_2])], [])
        assert counts == {"expected_count": 2, "predicted_count": 0, "true_positive": 0}

    def test_should_count_the_links_of_an_author_the_gold_does_not_have_as_wrong(self):
        counts = count_links(
            [_author("Jo Smith", [INSTITUTE_1])],
            [_author("Jo Smith", [INSTITUTE_1]), _author("Bo Brown", [INSTITUTE_2])],
        )
        assert counts == {"expected_count": 1, "predicted_count": 2, "true_positive": 1}

    def test_should_not_count_affiliations_linked_to_nobody(self):
        counts = count_links(
            [_author("Jo Smith", [INSTITUTE_1])],
            [_author("Jo Smith"), _author("", [INSTITUTE_1])],
        )
        assert counts == {"expected_count": 1, "predicted_count": 0, "true_positive": 0}

    def test_should_leave_out_an_author_whose_gold_link_is_not_explicit(self):
        counts = count_links(
            [_author("Jo Smith"), _author("Al Jones", [INSTITUTE_2])],
            [_author("Jo Smith", [INSTITUTE_1]), _author("Al Jones", [INSTITUTE_2])],
        )
        assert counts == {"expected_count": 1, "predicted_count": 1, "true_positive": 1}

    def test_should_count_a_predicted_affiliation_repeated_on_one_author_as_a_wrong_link(self):
        counts = count_links(
            [_author("Jo Smith", [INSTITUTE_1])],
            [_author("Jo Smith", [INSTITUTE_1, INSTITUTE_1])],
        )
        assert counts == {"expected_count": 1, "predicted_count": 2, "true_positive": 1}

    def test_should_score_nothing_where_the_gold_links_no_author(self):
        counts = count_links(
            [_author("Jo Smith")],
            [_author("Jo Smith", [INSTITUTE_1]), _author("Bo Brown", [INSTITUTE_2])],
        )
        assert counts == {"expected_count": 0, "predicted_count": 0, "true_positive": 0}

    def test_should_compare_with_affiliations_the_gold_links_to_nobody(self):
        unlinked = INSTITUTE_2 + ", Room 7"
        counts = count_links(
            [_author("Jo Smith", [INSTITUTE_1])],
            [_author("Jo Smith", [unlinked])],
            [INSTITUTE_1, unlinked],
        )
        assert counts["true_positive"] == 0

    def test_should_leave_out_a_collaboration(self):
        counts = count_links([_author("", [INSTITUTE_1])], [_author("", [INSTITUTE_1])])
        assert counts == {"expected_count": 0, "predicted_count": 0, "true_positive": 0}


class TestScoreLinkedAffiliations:
    def test_should_name_the_field_type_and_method(self):
        (score,) = score_linked_affiliations(GOLD_TWO_AUTHORS, GOLD_TWO_AUTHORS)
        assert (score["field_name"], score["scoring_type"], score["scoring_method"]) == (
            AFFILIATION_LINKED_FIELD, LINKED_SCORING_TYPE, LINKED_SCORING_METHOD,
        )

    def test_should_match_every_link_attached_to_the_right_author(self):
        predicted = _tei(
            _tei_author("Smith", "Jo", [INSTITUTE_1]) + _tei_author("Jones", "Al", [INSTITUTE_2])
        )
        assert _counts(GOLD_TWO_AUTHORS, predicted) == {
            "true_positive": 2, "false_positive": 0, "false_negative": 0,
        }

    def test_should_match_no_link_where_the_affiliations_are_swapped(self):
        # Every affiliation is extracted, so `affiliation_text` cannot tell this apart
        # from the document above.
        predicted = _tei(
            _tei_author("Smith", "Jo", [INSTITUTE_2]) + _tei_author("Jones", "Al", [INSTITUTE_1])
        )
        assert _counts(GOLD_TWO_AUTHORS, predicted) == {
            "true_positive": 0, "false_positive": 2, "false_negative": 2,
        }

    def test_should_miss_every_link_where_the_affiliations_were_attached_to_nobody(self):
        predicted = _tei(
            _tei_author("Smith", "Jo") + _tei_author("Jones", "Al")
            + _tei_dummy_author([INSTITUTE_1, INSTITUTE_2])
        )
        assert _counts(GOLD_TWO_AUTHORS, predicted) == {
            "true_positive": 0, "false_positive": 0, "false_negative": 2,
        }

    def test_should_score_a_jats_prediction_like_a_tei_one(self):
        assert _counts(GOLD_TWO_AUTHORS, GOLD_TWO_AUTHORS) == {
            "true_positive": 2, "false_positive": 0, "false_negative": 0,
        }

    def test_should_say_the_gold_records_nothing_where_no_link_is_explicit(self):
        gold = _jats(
            _jats_contrib("Smith", "Jo") + _jats_contrib("Jones", "Al"),
            _jats_aff("aff1", INSTITUTE_1),
        )
        predicted = _tei(
            _tei_author("Smith", "Jo", [INSTITUTE_1]) + _tei_author("Jones", "Al", [INSTITUTE_1])
        )
        (score,) = score_linked_affiliations(gold, predicted)
        assert score["match_score"]["expected_count"] == 0
        assert not score["match_score"]["expected_something"]
        assert _counts(gold, predicted) == {
            "true_positive": 0, "false_positive": 0, "false_negative": 0,
        }
