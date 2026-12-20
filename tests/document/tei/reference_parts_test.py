from typing import Sequence

from lxml import etree

from sciencebeam_parser.document.layout_document import (
    LayoutBlock,
    LayoutFont,
    LayoutLine
)
from sciencebeam_parser.document.semantic_document import (
    SemanticAuthor,
    SemanticAuthorList,
    SemanticContentWrapper,
    SemanticEditor,
    SemanticEditorList,
    SemanticExternalIdentifier,
    SemanticExternalIdentifierTypes,
    SemanticGivenName,
    SemanticJournal,
    SemanticLabel,
    SemanticNote,
    SemanticRawEditors,
    SemanticReference,
    SemanticSurname,
    SemanticTitle,
    SemanticVolume
)
from sciencebeam_parser.document.tei.reference_parts import get_tei_raw_reference_note_element
from sciencebeam_parser.models.citation.extract import (
    parse_date,
    parse_page_range,
    parse_pubnum
)


ITALIC = LayoutFont('italic', is_italics=True)


def _block(text: str) -> LayoutBlock:
    return LayoutBlock.for_text(text)


def _note(semantic_contents: Sequence[SemanticContentWrapper], raw_block: LayoutBlock) -> str:
    element = get_tei_raw_reference_note_element(
        SemanticReference(list(semantic_contents)), raw_block
    )
    return etree.tostring(element, encoding='unicode').replace(
        ' xmlns="http://www.tei-c.org/ns/1.0"', ''
    )


def _author(surname: str, given_name: str, *other: SemanticContentWrapper) -> SemanticAuthor:
    return SemanticAuthor([
        SemanticSurname(layout_block=_block(surname)),
        SemanticGivenName(layout_block=_block(given_name)),
        *other
    ])


class TestGetTeiRawReferenceNoteElement:
    def test_should_tag_each_part_where_the_reference_sets_it(self):
        note = _note([
            SemanticAuthorList([
                _author('KIRK', 'P'),
                SemanticNote(layout_block=_block(',')),
                _author('Long', 'J')
            ]),
            SemanticNote(layout_block=_block('.')),
            parse_date(_block('2001a')),
            SemanticNote(layout_block=_block('.')),
            SemanticTitle(layout_block=_block('Fungi of the north')),
            SemanticNote(layout_block=_block('.')),
            SemanticJournal(layout_block=_block('J Invented Mycol')),
            SemanticVolume(layout_block=_block('12')),
            SemanticNote(layout_block=_block(':')),
            parse_page_range(_block('1234-56')),
            SemanticNote(layout_block=_block('.')),
            parse_pubnum(_block('doi: 10.1234/abc'))
        ], _block(
            'KIRK P, Long J. 2001a. Fungi of the north. J Invented Mycol 12: 1234-56.'
            ' doi: 10.1234/abc'
        ))
        assert note == (
            '<note type="raw_reference">'
            '<seg type="authors">'
            '<seg type="name"><seg type="surname">KIRK</seg> <seg type="given-name">P</seg></seg>'
            ', <seg type="name"><seg type="surname">Long</seg> <seg type="given-name">J</seg>'
            '</seg></seg>. <seg type="date"><seg type="year">2001</seg>a</seg>.'
            ' <seg type="title">Fungi of the north</seg>.'
            ' <seg type="journal">J Invented Mycol</seg> <seg type="volume">12</seg>:'
            ' <seg type="pages"><seg type="from">1234</seg>-<seg type="to">56</seg></seg>.'
            ' doi: <seg type="doi">10.1234/abc</seg>'
            '</note>'
        )

    def test_should_end_a_name_at_its_last_part(self):
        note = _note([
            SemanticAuthorList([_author('KIRK', 'P', SemanticNote(layout_block=_block('.')))])
        ], _block('KIRK P.'))
        assert note == (
            '<note type="raw_reference"><seg type="authors"><seg type="name">'
            '<seg type="surname">KIRK</seg> <seg type="given-name">P</seg></seg>.'
            '</seg></note>'
        )

    def test_should_keep_text_of_the_author_list_outside_its_names(self):
        note = _note([
            SemanticAuthorList([
                _author('KIRK', 'P'),
                SemanticNote(layout_block=_block('et al.'))
            ])
        ], _block('KIRK P et al.'))
        assert note.endswith('</seg> et al.</seg></note>')
        assert note.startswith('<note type="raw_reference"><seg type="authors">')

    def test_should_tag_editors(self):
        note = _note([
            SemanticNote(layout_block=_block('In:')),
            SemanticEditorList([SemanticEditor([
                SemanticSurname(layout_block=_block('Ash')),
                SemanticGivenName(layout_block=_block('R'))
            ])])
        ], _block('In: Ash R'))
        assert note == (
            '<note type="raw_reference">In: <seg type="editors"><seg type="name">'
            '<seg type="surname">Ash</seg> <seg type="given-name">R</seg></seg></seg></note>'
        )

    def test_should_skip_punctuation_set_before_the_first_part(self):
        note = _note([
            SemanticTitle(layout_block=_block('Fungi'))
        ], _block('. Fungi'))
        assert note == '<note type="raw_reference">. <seg type="title">Fungi</seg></note>'

    def test_should_not_skip_punctuation_the_citation_model_keeps(self):
        note = _note([
            SemanticTitle(layout_block=_block('\u201cFungi\u201d')),
            SemanticNote(layout_block=_block('.')),
            SemanticVolume(layout_block=_block('12'))
        ], _block('. \u201cFungi\u201d. 12'))
        assert note == (
            '<note type="raw_reference">. <seg type="title">\u201cFungi\u201d</seg>.'
            ' <seg type="volume">12</seg></note>'
        )

    def test_should_tag_an_editor_span_whose_names_were_not_parsed(self):
        note = _note([
            SemanticNote(layout_block=_block('In:')),
            SemanticRawEditors(layout_block=_block('Ash R'))
        ], _block('In: Ash R'))
        assert note == '<note type="raw_reference">In: <seg type="editors">Ash R</seg></note>'

    def test_should_tag_parts_after_a_label_the_parts_leave_out(self):
        note = _note([
            SemanticLabel(layout_block=_block('[3]')),
            SemanticTitle(layout_block=_block('Fungi')),
            SemanticNote(layout_block=_block('.')),
            SemanticVolume(layout_block=_block('12'))
        ], _block('Fungi. 12'))
        assert note == (
            '<note type="raw_reference"><seg type="title">Fungi</seg>.'
            ' <seg type="volume">12</seg></note>'
        )

    def test_should_tag_parts_after_a_label_the_parts_include(self):
        note = _note([
            SemanticLabel(layout_block=_block('3.')),
            SemanticNote(layout_block=_block('3.')),
            SemanticTitle(layout_block=_block('Fungi')),
            SemanticNote(layout_block=_block('.')),
            SemanticVolume(layout_block=_block('12'))
        ], _block('Fungi. 12'))
        assert note == (
            '<note type="raw_reference"><seg type="title">Fungi</seg>.'
            ' <seg type="volume">12</seg></note>'
        )

    def test_should_tag_a_part_from_the_text_after_the_label_it_starts_with(self):
        note = _note([
            SemanticLabel(layout_block=_block('(')),
            SemanticTitle(layout_block=_block('(Fungi')),
            SemanticNote(layout_block=_block(').')),
        ], _block('Fungi).'))
        assert note == '<note type="raw_reference"><seg type="title">Fungi</seg>).</note>'

    def test_should_leave_a_part_not_in_the_text_untagged(self):
        note = _note([
            SemanticTitle(layout_block=_block('Fungi')),
            SemanticExternalIdentifier(
                layout_block=_block('Publisher Full Text'),
                value='10.1234/abc',
                external_identifier_type=SemanticExternalIdentifierTypes.DOI
            ),
            SemanticNote(layout_block=_block('.')),
            SemanticVolume(layout_block=_block('12'))
        ], _block('Fungi. 12'))
        assert note == (
            '<note type="raw_reference"><seg type="title">Fungi</seg>.'
            ' <seg type="volume">12</seg></note>'
        )

    def test_should_leave_a_part_not_where_the_one_before_it_ended_untagged(self):
        note = _note([
            SemanticVolume(layout_block=_block('12')),
            SemanticTitle(layout_block=_block('Fungi'))
        ], _block('Fungi 12'))
        assert note == '<note type="raw_reference"><seg type="title">Fungi</seg> 12</note>'

    def test_should_keep_whitespace_inside_a_doi_set_across_a_line_break(self):
        raw_block = LayoutBlock(lines=[
            LayoutLine.for_text('doi: 10.1234/', tail_whitespace='\n'),
            LayoutLine.for_text('abc')
        ])
        note = _note([parse_pubnum(raw_block)], raw_block)
        assert note == (
            '<note type="raw_reference">doi: <seg type="doi">10.1234/\nabc</seg></note>'
        )

    def test_should_tag_a_pmid_and_a_pmcid(self):
        note = _note([
            parse_pubnum(_block('PMID: 12345678')),
            SemanticNote(layout_block=_block(';')),
            parse_pubnum(_block('PMCID: PMC1234567'))
        ], _block('PMID: 12345678; PMCID: PMC1234567'))
        assert note == (
            '<note type="raw_reference">PMID: <seg type="pmid">12345678</seg>;'
            ' PMCID: <seg type="pmcid">PMC1234567</seg></note>'
        )

    def test_should_split_formatting_where_a_part_ends_inside_it(self):
        raw_block = LayoutBlock.merge_blocks([
            LayoutBlock.for_text('Fungi.', tail_whitespace=' '),
            LayoutBlock.for_text('Mycol, Ann', font=ITALIC)
        ])
        note = _note([
            SemanticTitle(layout_block=_block('Fungi')),
            SemanticNote(layout_block=_block('.')),
            SemanticJournal(layout_block=_block('Mycol'))
        ], raw_block)
        assert note == (
            '<note type="raw_reference"><seg type="title">Fungi</seg>. '
            '<seg type="journal"><hi rend="italic">Mycol</hi></seg>'
            '<hi rend="italic">, Ann</hi></note>'
        )

    def test_should_keep_a_note_without_parts_as_its_text(self):
        note = _note([], _block('Fungi of the north'))
        assert note == '<note type="raw_reference">Fungi of the north</note>'
