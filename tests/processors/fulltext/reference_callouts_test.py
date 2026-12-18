from typing import Optional, Sequence

from sciencebeam_parser.document.layout_document import LayoutBlock
from sciencebeam_parser.document.semantic_document import (
    SemanticAuthor,
    SemanticEditor,
    SemanticLabel,
    SemanticReference,
    SemanticSurname
)
from sciencebeam_parser.models.data import CalloutTypes
from sciencebeam_parser.processors.fulltext.reference_callouts import (
    get_reference_callouts
)


def _surname(text: str, value: Optional[str] = None) -> SemanticSurname:
    surname = SemanticSurname(layout_block=LayoutBlock.for_text(text))
    surname.value = value
    return surname


def _reference(
    label: Optional[str] = None,
    surnames: Sequence[str] = (),
    editor_surname: Optional[str] = None
) -> SemanticReference:
    reference = SemanticReference()
    if label is not None:
        reference.add_content(SemanticLabel(layout_block=LayoutBlock.for_text(label)))
    if editor_surname:
        editor = SemanticEditor()
        editor.add_content(_surname(editor_surname))
        reference.add_content(editor)
    for surname in surnames:
        author = SemanticAuthor()
        author.add_content(_surname(surname))
        reference.add_content(author)
    return reference


class TestGetReferenceCallouts:
    def test_should_know_nothing_without_references(self):
        callouts = get_reference_callouts([])
        assert callouts.known_texts == frozenset()
        assert callouts.callout_type == CalloutTypes.UNKNOWN

    def test_should_know_labels_without_brackets_or_dots(self):
        callouts = get_reference_callouts([
            _reference('[1]'), _reference('2.'), _reference('(3)'), _reference('4:')
        ])
        assert callouts.known_texts == {'1', '2', '3', '4'}

    def test_should_be_number_where_most_labels_are_numbers(self):
        callouts = get_reference_callouts([
            _reference('1'), _reference('2'), _reference('3-4'), _reference()
        ])
        assert callouts.callout_type == CalloutTypes.NUMBER

    def test_should_count_references_without_a_label_against_the_majority(self):
        callouts = get_reference_callouts([
            _reference('1'), _reference('2'), _reference(), _reference()
        ])
        assert callouts.callout_type == CalloutTypes.UNKNOWN

    def test_should_count_a_label_with_a_name_and_a_number_as_numbered_as_grobid_does(self):
        callouts = get_reference_callouts([
            _reference('Quill 2011'), _reference('Oduya 2015'), _reference('Tal 2020')
        ])
        assert callouts.callout_type == CalloutTypes.NUMBER

    def test_should_know_the_first_authors_surname_only(self):
        callouts = get_reference_callouts([
            _reference(surnames=['Quill', 'Marsh']),
            _reference(surnames=['Oduya'])
        ])
        assert callouts.known_texts == {'Quill', 'Oduya'}
        assert callouts.callout_type == CalloutTypes.UNKNOWN

    def test_should_know_the_capitalised_surname(self):
        reference = SemanticReference()
        author = SemanticAuthor()
        author.add_content(_surname('BRENNICK', value='Brennick'))
        reference.add_content(author)
        assert get_reference_callouts([reference]).known_texts == {'Brennick'}

    def test_should_not_take_an_editor_for_the_first_author(self):
        callouts = get_reference_callouts([
            _reference(editor_surname='Lantern', surnames=['Quill'])
        ])
        assert callouts.known_texts == {'Quill'}

    def test_should_keep_a_surname_of_several_words_whole(self):
        callouts = get_reference_callouts([_reference(surnames=['Van Der Reed'])])
        assert callouts.known_texts == {'Van Der Reed'}
