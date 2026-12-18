# pylint: disable=too-many-lines
import logging
import os
from pathlib import Path
from typing import Iterator, List, Optional
from unittest.mock import MagicMock, patch

import pytest

from sciencebeam_parser.document.layout_document import (
    LayoutBlock,
    LayoutDocument,
    LayoutGraphic,
    LayoutLineMeta,
    LayoutLink,
    LayoutPage,
    LayoutPageCoordinates,
    LayoutPageMeta
)
from sciencebeam_parser.document.semantic_document import (
    SemanticAffiliationAddress,
    SemanticAuthor,
    SemanticAuthorList,
    SemanticCaption,
    SemanticCountry,
    SemanticDocument,
    SemanticEditor,
    SemanticEditorList,
    SemanticExternalIdentifier,
    SemanticExternalIdentifierTypes,
    SemanticFigure,
    SemanticFigureCitation,
    SemanticGraphic,
    SemanticHeading,
    SemanticInstitution,
    SemanticInvalidReference,
    SemanticLabel,
    SemanticMarker,
    SemanticNote,
    SemanticRawReference,
    SemanticRawReferenceText,
    SemanticReference,
    SemanticReferenceCitation,
    SemanticReferenceList,
    SemanticSectionTypes,
    SemanticTable,
    SemanticTableCitation,
    SemanticTitle,
    iter_by_semantic_type_recursively
)
from sciencebeam_parser.document.tei_document import get_tei_for_semantic_document
from sciencebeam_parser.models.citation.extract import DEFAULT_REFERENCE_KEPT_BY_ANY_OF
from sciencebeam_parser.models.data import CalloutTypes, ReferenceCallouts
from sciencebeam_parser.processors.fulltext import processor as processor_module
from sciencebeam_parser.processors.fulltext.processor import (
    FullTextProcessor,
    FullTextProcessorConfig,
    FullTextProcessorDocumentContext
)
from sciencebeam_parser.processors.fulltext.config import (
    ExtractConfig,
    FrontConfig,
    ReferencesConfig
)
from sciencebeam_parser.processors.fulltext.reference_links import (
    give_fragment_link_dois_to_previous_references
)
from tests.processors.fulltext.model_mocks import MockFullTextModels
from tests.test_utils import log_on_exception


LOGGER = logging.getLogger(__name__)


PAGE_META_1 = LayoutPageMeta.for_coordinates(LayoutPageCoordinates(
    x=0,
    y=0,
    width=400,
    height=600,
    page_number=1
))


COORDINATES_1 = LayoutPageCoordinates(
    x=10,
    y=100,
    width=200,
    height=100,
    page_number=1
)


LINE_META_1 = LayoutLineMeta(
    line_id=1,
    page_meta=PAGE_META_1
)


@pytest.fixture(name='fulltext_models_mock')
def _fulltext_models() -> MockFullTextModels:
    return MockFullTextModels()


@pytest.fixture(name='get_cv_document_graphic_provider_mock')
def _get_cv_document_graphic_provider_mock() -> Iterator[MagicMock]:
    with patch.object(processor_module, 'get_cv_document_graphic_provider') as mock:
        yield mock


def _get_layout_block_for_text(
    text: str,
    coordinates: LayoutPageCoordinates
):
    page_meta = PAGE_META_1._replace(page_number=coordinates.page_number)
    line_meta = LINE_META_1._replace(page_meta=page_meta)
    return LayoutBlock.for_text(text, coordinates=coordinates, line_meta=line_meta)


# pylint: disable=too-many-locals
@log_on_exception
class TestFullTextProcessor:
    def test_should_not_fail_with_empty_document(
        self, fulltext_models_mock: MockFullTextModels
    ):
        fulltext_processor = FullTextProcessor(fulltext_models_mock)
        layout_document = LayoutDocument(pages=[])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document
        )
        assert semantic_document is not None

    def test_should_extract_from_document(
        self, fulltext_models_mock: MockFullTextModels
    ):
        fulltext_processor = FullTextProcessor(fulltext_models_mock)
        header_block = LayoutBlock.for_text('This is the header')
        body_block = LayoutBlock.for_text('This is the body')
        acknowledgment_block = LayoutBlock.for_text('Some acknowledgement')
        back_block = LayoutBlock.for_text('This is the back')

        segmentation_model_mock = fulltext_models_mock.segmentation_model_mock
        header_model_mock = fulltext_models_mock.header_model_mock
        fulltext_model_mock = fulltext_models_mock.fulltext_model_mock

        segmentation_model_mock.update_label_by_layout_block(
            header_block, '<header>'
        )
        segmentation_model_mock.update_label_by_layout_block(
            body_block, '<body>'
        )
        segmentation_model_mock.update_label_by_layout_block(
            acknowledgment_block, '<acknowledgement>'
        )
        segmentation_model_mock.update_label_by_layout_block(
            back_block, '<annex>'
        )

        header_model_mock.update_label_by_layout_block(
            header_block, '<title>'
        )

        fulltext_model_mock.update_label_by_layout_block(
            body_block, '<paragraph>'
        )
        fulltext_model_mock.update_label_by_layout_block(
            acknowledgment_block, '<paragraph>'
        )
        fulltext_model_mock.update_label_by_layout_block(
            back_block, '<paragraph>'
        )

        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[
            header_block,
            body_block,
            acknowledgment_block,
            back_block
        ])])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document
        )
        assert semantic_document is not None
        assert semantic_document.front.get_text() == header_block.text
        assert semantic_document.front.get_text_by_type(SemanticTitle) == header_block.text
        assert semantic_document.body_section.get_text() == body_block.text
        assert semantic_document.back_section.view_by_section_type(
            SemanticSectionTypes.OTHER
        ).get_text() == back_block.text
        assert semantic_document.back_section.view_by_section_type(
            SemanticSectionTypes.ACKNOWLEDGEMENT
        ).get_text() == acknowledgment_block.text

    def test_should_extract_acknowledgement_only(
        self, fulltext_models_mock: MockFullTextModels
    ):
        fulltext_processor = FullTextProcessor(fulltext_models_mock)
        acknowledgment_block = LayoutBlock.for_text('Some acknowledgement')

        segmentation_model_mock = fulltext_models_mock.segmentation_model_mock
        fulltext_model_mock = fulltext_models_mock.fulltext_model_mock

        segmentation_model_mock.update_label_by_layout_block(
            acknowledgment_block, '<acknowledgement>'
        )

        fulltext_model_mock.update_label_by_layout_block(
            acknowledgment_block, '<paragraph>'
        )

        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[
            acknowledgment_block
        ])])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document
        )
        assert semantic_document is not None
        assert semantic_document.back_section.view_by_section_type(
            SemanticSectionTypes.ACKNOWLEDGEMENT
        ).get_text() == acknowledgment_block.text

    def test_should_extract_author_names_from_document(
        self, fulltext_models_mock: MockFullTextModels
    ):
        given_name_block = LayoutBlock.for_text('Given name')
        surname_block = LayoutBlock.for_text('Surname')
        authors_block = LayoutBlock.merge_blocks([given_name_block, surname_block])
        fulltext_processor = FullTextProcessor(fulltext_models_mock)
        header_block = authors_block

        segmentation_model_mock = fulltext_models_mock.segmentation_model_mock
        header_model_mock = fulltext_models_mock.header_model_mock
        name_header_model_mock = fulltext_models_mock.name_header_model_mock

        segmentation_model_mock.update_label_by_layout_block(
            header_block, '<header>'
        )

        header_model_mock.update_label_by_layout_block(
            authors_block, '<author>'
        )

        name_header_model_mock.update_label_by_layout_block(
            given_name_block, '<forename>'
        )
        name_header_model_mock.update_label_by_layout_block(
            surname_block, '<surname>'
        )

        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[
            header_block
        ])])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document
        )
        assert semantic_document is not None
        assert semantic_document.front.get_text() == authors_block.text
        assert (
            semantic_document.front
            .view_by_type(SemanticAuthor).get_text()
        ) == authors_block.text
        authors = semantic_document.front.authors
        assert len(authors) == 1
        assert authors[0].given_name_text == given_name_block.text
        assert authors[0].surname_text == surname_block.text

    def test_should_extract_author_names_separated_by_another_tag(
        self, fulltext_models_mock: MockFullTextModels
    ):
        given_name_block = LayoutBlock.for_text('Given name')
        surname_block = LayoutBlock.for_text('Surname')
        other_block = LayoutBlock.for_text('Other')
        authors_block = LayoutBlock.merge_blocks([
            given_name_block, other_block, surname_block
        ])
        fulltext_processor = FullTextProcessor(
            fulltext_models_mock,
            config=FullTextProcessorConfig(front=FrontConfig(merge_author_blocks=True))
        )
        header_block = authors_block

        segmentation_model_mock = fulltext_models_mock.segmentation_model_mock
        header_model_mock = fulltext_models_mock.header_model_mock
        name_header_model_mock = fulltext_models_mock.name_header_model_mock

        segmentation_model_mock.update_label_by_layout_block(
            header_block, '<header>'
        )

        header_model_mock.update_label_by_layout_block(
            given_name_block, '<author>'
        )
        header_model_mock.update_label_by_layout_block(
            surname_block, '<author>'
        )

        name_header_model_mock.update_label_by_layout_block(
            given_name_block, '<forename>'
        )
        name_header_model_mock.update_label_by_layout_block(
            surname_block, '<surname>'
        )

        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[
            header_block
        ])])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document
        )
        assert semantic_document is not None
        authors = semantic_document.front.authors
        assert len(authors) == 1
        assert authors[0].given_name_text == given_name_block.text
        assert authors[0].surname_text == surname_block.text

    def _setup_author_blocks(
        self,
        fulltext_models_mock: MockFullTextModels,
        given_name_block: LayoutBlock,
        surname_block: LayoutBlock
    ):
        fulltext_models_mock.name_header_model_mock.update_label_by_layout_block(
            given_name_block, '<forename>'
        )
        fulltext_models_mock.name_header_model_mock.update_label_by_layout_block(
            surname_block, '<surname>'
        )

    def test_should_deduplicate_exact_author_from_second_raw_authors_span(
        self, fulltext_models_mock: MockFullTextModels
    ):
        # Main author list: "Richard Coward"
        given1 = LayoutBlock.for_text('Richard')
        sur1 = LayoutBlock.for_text('Coward')
        authors_block = LayoutBlock.merge_blocks([given1, sur1])
        # Correspondence section: same "Richard Coward" (separate tokens)
        given2 = LayoutBlock.for_text('Richard')
        sur2 = LayoutBlock.for_text('Coward')
        corresp_block = LayoutBlock.merge_blocks([given2, sur2])

        fulltext_models_mock.segmentation_model_mock.update_label_by_layout_block(
            LayoutBlock.merge_blocks([authors_block, corresp_block]), '<header>'
        )
        fulltext_models_mock.header_model_mock.update_label_by_layout_block(
            authors_block, '<author>'
        )
        fulltext_models_mock.header_model_mock.update_label_by_layout_block(
            corresp_block, '<author>'
        )
        self._setup_author_blocks(fulltext_models_mock, given1, sur1)
        self._setup_author_blocks(fulltext_models_mock, given2, sur2)

        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[
            LayoutBlock.merge_blocks([authors_block, corresp_block])
        ])])
        semantic_document = FullTextProcessor(
            fulltext_models_mock
        ).get_semantic_document_for_layout_document(layout_document=layout_document)
        authors = semantic_document.front.authors
        assert len(authors) == 1
        assert authors[0].given_name_text == 'Richard'
        assert authors[0].surname_text == 'Coward'
        notes = list(semantic_document.front.iter_by_type(SemanticNote))
        assert len(notes) == 1
        assert notes[0].note_type == 'raw_authors'

    def test_should_keep_second_span_when_not_a_duplicate(
        self, fulltext_models_mock: MockFullTextModels
    ):
        given1 = LayoutBlock.for_text('Alice')
        sur1 = LayoutBlock.for_text('Smith')
        authors_block = LayoutBlock.merge_blocks([given1, sur1])
        given2 = LayoutBlock.for_text('Bob')
        sur2 = LayoutBlock.for_text('Jones')
        corresp_block = LayoutBlock.merge_blocks([given2, sur2])

        fulltext_models_mock.segmentation_model_mock.update_label_by_layout_block(
            LayoutBlock.merge_blocks([authors_block, corresp_block]), '<header>'
        )
        fulltext_models_mock.header_model_mock.update_label_by_layout_block(
            authors_block, '<author>'
        )
        fulltext_models_mock.header_model_mock.update_label_by_layout_block(
            corresp_block, '<author>'
        )
        self._setup_author_blocks(fulltext_models_mock, given1, sur1)
        self._setup_author_blocks(fulltext_models_mock, given2, sur2)

        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[
            LayoutBlock.merge_blocks([authors_block, corresp_block])
        ])])
        semantic_document = FullTextProcessor(
            fulltext_models_mock
        ).get_semantic_document_for_layout_document(layout_document=layout_document)
        authors = semantic_document.front.authors
        assert len(authors) == 2
        notes = list(semantic_document.front.iter_by_type(SemanticNote))
        assert len(notes) == 0

    def test_should_deduplicate_only_duplicate_authors_in_mixed_block(
        self, fulltext_models_mock: MockFullTextModels
    ):
        # Block 1: Alice Smith
        given1 = LayoutBlock.for_text('Alice')
        sur1 = LayoutBlock.for_text('Smith')
        authors_block = LayoutBlock.merge_blocks([given1, sur1])
        # Block 2: Alice Smith (duplicate) + Bob Jones (new)
        given2a = LayoutBlock.for_text('Alice')
        sur2a = LayoutBlock.for_text('Smith')
        given2b = LayoutBlock.for_text('Bob')
        sur2b = LayoutBlock.for_text('Jones')
        corresp_block = LayoutBlock.merge_blocks([given2a, sur2a, given2b, sur2b])

        fulltext_models_mock.segmentation_model_mock.update_label_by_layout_block(
            LayoutBlock.merge_blocks([authors_block, corresp_block]), '<header>'
        )
        fulltext_models_mock.header_model_mock.update_label_by_layout_block(
            authors_block, '<author>'
        )
        fulltext_models_mock.header_model_mock.update_label_by_layout_block(
            corresp_block, '<author>'
        )
        self._setup_author_blocks(fulltext_models_mock, given1, sur1)
        self._setup_author_blocks(fulltext_models_mock, given2a, sur2a)
        self._setup_author_blocks(fulltext_models_mock, given2b, sur2b)

        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[
            LayoutBlock.merge_blocks([authors_block, corresp_block])
        ])])
        semantic_document = FullTextProcessor(
            fulltext_models_mock
        ).get_semantic_document_for_layout_document(layout_document=layout_document)
        authors = semantic_document.front.authors
        assert len(authors) == 2
        assert authors[0].given_name_text == 'Alice'
        assert authors[1].given_name_text == 'Bob'
        notes = list(semantic_document.front.iter_by_type(SemanticNote))
        assert len(notes) == 1
        assert notes[0].note_type == 'raw_authors'

    def test_should_not_deduplicate_when_disabled(
        self, fulltext_models_mock: MockFullTextModels
    ):
        given1 = LayoutBlock.for_text('Richard')
        sur1 = LayoutBlock.for_text('Coward')
        authors_block = LayoutBlock.merge_blocks([given1, sur1])
        given2 = LayoutBlock.for_text('Richard')
        sur2 = LayoutBlock.for_text('Coward')
        corresp_block = LayoutBlock.merge_blocks([given2, sur2])

        fulltext_models_mock.segmentation_model_mock.update_label_by_layout_block(
            LayoutBlock.merge_blocks([authors_block, corresp_block]), '<header>'
        )
        fulltext_models_mock.header_model_mock.update_label_by_layout_block(
            authors_block, '<author>'
        )
        fulltext_models_mock.header_model_mock.update_label_by_layout_block(
            corresp_block, '<author>'
        )
        self._setup_author_blocks(fulltext_models_mock, given1, sur1)
        self._setup_author_blocks(fulltext_models_mock, given2, sur2)

        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[
            LayoutBlock.merge_blocks([authors_block, corresp_block])
        ])])
        semantic_document = FullTextProcessor(
            fulltext_models_mock,
            config=FullTextProcessorConfig(front=FrontConfig(deduplicate_authors=False))
        ).get_semantic_document_for_layout_document(layout_document=layout_document)
        authors = semantic_document.front.authors
        assert len(authors) == 2

    def test_should_deduplicate_when_raw_authors_are_merged(
        self, fulltext_models_mock: MockFullTextModels
    ):
        # GROBID labels the header's author blocks as one sequence and then
        # deduplicates, so merging them is no reason to skip it
        given1 = LayoutBlock.for_text('Richard')
        sur1 = LayoutBlock.for_text('Coward')
        authors_block = LayoutBlock.merge_blocks([given1, sur1])
        given2 = LayoutBlock.for_text('Richard')
        sur2 = LayoutBlock.for_text('Coward')
        corresp_block = LayoutBlock.merge_blocks([given2, sur2])

        fulltext_models_mock.segmentation_model_mock.update_label_by_layout_block(
            LayoutBlock.merge_blocks([authors_block, corresp_block]), '<header>'
        )
        fulltext_models_mock.header_model_mock.update_label_by_layout_block(
            authors_block, '<author>'
        )
        fulltext_models_mock.header_model_mock.update_label_by_layout_block(
            corresp_block, '<author>'
        )
        self._setup_author_blocks(fulltext_models_mock, given1, sur1)
        self._setup_author_blocks(fulltext_models_mock, given2, sur2)

        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[
            LayoutBlock.merge_blocks([authors_block, corresp_block])
        ])])
        semantic_document = FullTextProcessor(
            fulltext_models_mock,
            config=FullTextProcessorConfig(front=FrontConfig(merge_author_blocks=True))
        ).get_semantic_document_for_layout_document(layout_document=layout_document)
        authors = semantic_document.front.authors
        assert len(authors) == 1

    def test_should_merge_a_later_mention_labelled_with_a_middle_name_and_marker(
        self, fulltext_models_mock: MockFullTextModels
    ):
        # "Wanga Zembe" in the author list, then "1. Wanga Zembe" further down,
        # where the name model labels the forename after the marker a middle name
        given1 = LayoutBlock.for_text('Wanga')
        sur1 = LayoutBlock.for_text('Zembe')
        authors_block = LayoutBlock.merge_blocks([given1, sur1])
        marker2 = LayoutBlock.for_text('1')
        middle2 = LayoutBlock.for_text('Wanga')
        sur2 = LayoutBlock.for_text('Zembe')
        later_block = LayoutBlock.merge_blocks([marker2, middle2, sur2])

        fulltext_models_mock.segmentation_model_mock.update_label_by_layout_block(
            LayoutBlock.merge_blocks([authors_block, later_block]), '<header>'
        )
        fulltext_models_mock.header_model_mock.update_label_by_layout_block(
            authors_block, '<author>'
        )
        fulltext_models_mock.header_model_mock.update_label_by_layout_block(
            later_block, '<author>'
        )
        self._setup_author_blocks(fulltext_models_mock, given1, sur1)
        name_model_mock = fulltext_models_mock.name_header_model_mock
        name_model_mock.update_label_by_layout_block(marker2, '<marker>')
        name_model_mock.update_label_by_layout_block(middle2, '<middlename>')
        name_model_mock.update_label_by_layout_block(sur2, '<surname>')

        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[
            LayoutBlock.merge_blocks([authors_block, later_block])
        ])])
        semantic_document = FullTextProcessor(
            fulltext_models_mock
        ).get_semantic_document_for_layout_document(layout_document=layout_document)
        authors = semantic_document.front.authors
        assert [
            (author.given_name_text, author.surname_text) for author in authors
        ] == [('Wanga', 'Zembe')]
        assert authors[0].view_by_type(SemanticMarker).get_text_list() == ['1']


class TestFullTextProcessorAffiliation:
    def test_should_extract_affiliation_address_from_document(
        self, fulltext_models_mock: MockFullTextModels
    ):
        marker_block = LayoutBlock.for_text('1')
        institution_block = LayoutBlock.for_text('Institution1')
        country_block = LayoutBlock.for_text('Country1')
        aff_block = LayoutBlock.merge_blocks([marker_block, institution_block])
        address_block = LayoutBlock.merge_blocks([country_block])
        aff_address_block = LayoutBlock.merge_blocks([aff_block, address_block])
        fulltext_processor = FullTextProcessor(fulltext_models_mock)
        header_block = aff_address_block

        segmentation_model_mock = fulltext_models_mock.segmentation_model_mock
        header_model_mock = fulltext_models_mock.header_model_mock
        affiliation_address_model_mock = fulltext_models_mock.affiliation_address_model_mock

        segmentation_model_mock.update_label_by_layout_block(
            header_block, '<header>'
        )

        header_model_mock.update_label_by_layout_block(
            aff_block, '<affiliation>'
        )
        header_model_mock.update_label_by_layout_block(
            address_block, '<address>'
        )

        affiliation_address_model_mock.update_label_by_layout_block(
            marker_block, '<marker>'
        )
        affiliation_address_model_mock.update_label_by_layout_block(
            institution_block, '<institution>'
        )
        affiliation_address_model_mock.update_label_by_layout_block(
            country_block, '<country>'
        )

        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[
            header_block
        ])])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document
        )
        assert semantic_document is not None
        assert semantic_document.front.get_text() == aff_address_block.text
        assert (
            semantic_document.front
            .view_by_type(SemanticAffiliationAddress).get_text()
        ) == aff_address_block.text
        affiliations = list(semantic_document.front.iter_by_type(SemanticAffiliationAddress))
        assert len(affiliations) == 1
        assert affiliations[0].get_text_by_type(SemanticMarker) == marker_block.text
        assert affiliations[0].get_text_by_type(SemanticInstitution) == institution_block.text
        assert affiliations[0].get_text_by_type(SemanticCountry) == country_block.text
        assert affiliations[0].content_id == 'aff0'

    def test_should_not_merge_separate_raw_affiliations(
        self, fulltext_models_mock: MockFullTextModels
    ):
        aff_suffix_texts = ['1', '2']
        institution_blocks = [
            LayoutBlock.for_text(f'Institution{t}')
            for t in aff_suffix_texts
        ]
        aff_blocks = institution_blocks
        aff_address_blocks = aff_blocks
        fulltext_processor = FullTextProcessor(fulltext_models_mock)
        header_block = LayoutBlock.merge_blocks(aff_address_blocks)

        segmentation_model_mock = fulltext_models_mock.segmentation_model_mock
        header_model_mock = fulltext_models_mock.header_model_mock
        affiliation_address_model_mock = fulltext_models_mock.affiliation_address_model_mock

        segmentation_model_mock.update_label_by_layout_block(
            header_block, '<header>'
        )

        for aff_block in aff_blocks:
            header_model_mock.update_label_by_layout_block(
                aff_block, '<affiliation>'
            )

        for institution_block in institution_blocks:
            affiliation_address_model_mock.update_label_by_layout_block(
                institution_block, '<institution>'
            )

        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[
            header_block
        ])])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document
        )
        assert semantic_document is not None
        affiliations = list(semantic_document.front.iter_by_type(SemanticAffiliationAddress))
        LOGGER.debug('affiliations: %r', affiliations)
        assert (
            [aff.get_text() for aff in affiliations]
            == [aff_block.text for aff_block in aff_blocks]
        )
        assert (
            [aff.content_id for aff in affiliations]
            == ['aff0', 'aff1']
        )

    def test_should_extract_raw_references_from_document(
        self, fulltext_models_mock: MockFullTextModels
    ):
        label_block = LayoutBlock.for_text('1')
        ref_text_block = LayoutBlock.for_text('Reference 1')
        ref_block = LayoutBlock.merge_blocks([label_block, ref_text_block])
        fulltext_processor = FullTextProcessor(
            fulltext_models_mock,
            FullTextProcessorConfig(extract=ExtractConfig(reference_fields=False))
        )

        segmentation_model_mock = fulltext_models_mock.segmentation_model_mock
        reference_segmenter_model_mock = fulltext_models_mock.reference_segmenter_model_mock

        segmentation_model_mock.update_label_by_layout_block(
            ref_block, '<references>'
        )

        reference_segmenter_model_mock.update_label_by_layout_block(
            label_block, '<label>'
        )
        reference_segmenter_model_mock.update_label_by_layout_block(
            ref_text_block, '<reference>'
        )

        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[
            ref_block
        ])])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document
        )
        LOGGER.debug('semantic_document: %s', semantic_document)
        assert semantic_document is not None
        assert semantic_document.back_section.get_text() == ref_block.text
        reference_list = list(semantic_document.back_section.iter_by_type(SemanticReferenceList))
        assert len(reference_list) == 1
        references = list(reference_list[0].iter_by_type(SemanticRawReference))
        assert len(references) == 1
        ref = references[0]
        assert ref.get_text_by_type(SemanticLabel) == label_block.text
        assert ref.get_text_by_type(SemanticRawReferenceText) == ref_text_block.text
        assert ref.content_id == 'b0'

    def test_should_extract_references_fields_from_document(
        self, fulltext_models_mock: MockFullTextModels
    ):
        other_body = LayoutBlock.for_text('the body')
        citation_block = LayoutBlock.for_text('1')
        body_block = LayoutBlock.merge_blocks([other_body, citation_block])
        label_block = LayoutBlock.for_text('1')
        ref_title_block = LayoutBlock.for_text('Reference Title 1')
        ref_text_block = LayoutBlock.merge_blocks([
            ref_title_block
        ])
        ref_block = LayoutBlock.merge_blocks([label_block, ref_text_block])
        fulltext_processor = FullTextProcessor(
            fulltext_models_mock,
            FullTextProcessorConfig(extract=ExtractConfig(reference_fields=True))
        )

        segmentation_model_mock = fulltext_models_mock.segmentation_model_mock
        fulltext_model_mock = fulltext_models_mock.fulltext_model_mock
        reference_segmenter_model_mock = fulltext_models_mock.reference_segmenter_model_mock
        citation_model_mock = fulltext_models_mock.citation_model_mock

        segmentation_model_mock.update_label_by_layout_block(
            body_block, '<body>'
        )
        segmentation_model_mock.update_label_by_layout_block(
            ref_block, '<references>'
        )

        fulltext_model_mock.update_label_by_layout_block(
            other_body, '<section>'
        )
        fulltext_model_mock.update_label_by_layout_block(
            citation_block, '<citation_marker>'
        )

        reference_segmenter_model_mock.update_label_by_layout_block(
            label_block, '<label>'
        )
        reference_segmenter_model_mock.update_label_by_layout_block(
            ref_text_block, '<reference>'
        )

        citation_model_mock.update_label_by_layout_block(
            ref_title_block, '<title>'
        )

        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[
            body_block,
            ref_block
        ])])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document
        )
        LOGGER.debug('semantic_document: %s', semantic_document)
        assert semantic_document is not None
        reference_list = list(semantic_document.back_section.iter_by_type(SemanticReferenceList))
        assert len(reference_list) == 1
        references = list(reference_list[0].iter_by_type(SemanticReference))
        assert len(references) == 1
        ref = references[0]
        assert ref.get_text_by_type(SemanticTitle) == ref_title_block.text
        assert ref.get_text_by_type(SemanticLabel) == label_block.text
        assert ref.get_text_by_type(SemanticRawReferenceText) == ref_text_block.text
        assert ref.content_id == 'b0'
        ref_citations = list(
            semantic_document.iter_by_type_recursively(SemanticReferenceCitation)
        )
        assert len(ref_citations) == 1
        assert ref_citations[0].target_content_ids == ['b0']

    def test_should_give_the_fulltext_model_the_callouts_the_references_know(
        self, fulltext_models_mock: MockFullTextModels
    ):
        body_block = LayoutBlock.for_text('Quill found beetles 1')
        label_block = LayoutBlock.for_text('[1]')
        ref_title_block = LayoutBlock.for_text('Lantern beetles')
        ref_text_block = LayoutBlock.merge_blocks([ref_title_block])
        ref_block = LayoutBlock.merge_blocks([label_block, ref_text_block])
        fulltext_processor = FullTextProcessor(
            fulltext_models_mock,
            FullTextProcessorConfig(extract=ExtractConfig(reference_fields=True))
        )
        fulltext_models_mock.segmentation_model_mock.update_label_by_layout_block(
            body_block, '<body>'
        )
        fulltext_models_mock.segmentation_model_mock.update_label_by_layout_block(
            ref_block, '<references>'
        )
        fulltext_models_mock.reference_segmenter_model_mock.update_label_by_layout_block(
            label_block, '<label>'
        )
        fulltext_models_mock.reference_segmenter_model_mock.update_label_by_layout_block(
            ref_text_block, '<reference>'
        )
        fulltext_models_mock.citation_model_mock.update_label_by_layout_block(
            ref_title_block, '<title>'
        )
        fulltext_model = fulltext_models_mock.fulltext_model
        with patch.object(
            fulltext_model,
            'predict_labels_for_layout_document',
            wraps=fulltext_model.predict_labels_for_layout_document
        ) as predict_mock:
            fulltext_processor.get_semantic_document_for_layout_document(
                layout_document=LayoutDocument(pages=[LayoutPage(blocks=[
                    body_block, ref_block
                ])])
            )
        reference_callouts = (
            predict_mock.call_args.kwargs['document_features_context'].reference_callouts
        )
        assert reference_callouts == ReferenceCallouts(
            known_texts=frozenset({'1'}),
            callout_type=CalloutTypes.NUMBER
        )

    def test_should_take_the_reference_doi_from_a_link_over_it(
        self, fulltext_models_mock: MockFullTextModels
    ):
        label_block = LayoutBlock.for_text('1')
        ref_title_block = _get_layout_block_for_text('Reference Title 1', COORDINATES_1)
        ref_block = LayoutBlock.merge_blocks([label_block, ref_title_block])
        fulltext_processor = FullTextProcessor(
            fulltext_models_mock,
            FullTextProcessorConfig(extract=ExtractConfig(reference_fields=True))
        )
        fulltext_models_mock.segmentation_model_mock.update_label_by_layout_block(
            ref_block, '<references>'
        )
        reference_segmenter_model_mock = fulltext_models_mock.reference_segmenter_model_mock
        reference_segmenter_model_mock.update_label_by_layout_block(label_block, '<label>')
        reference_segmenter_model_mock.update_label_by_layout_block(
            ref_title_block, '<reference>'
        )
        fulltext_models_mock.citation_model_mock.update_label_by_layout_block(
            ref_title_block, '<title>'
        )
        layout_document = LayoutDocument(pages=[LayoutPage(
            blocks=[ref_block],
            links=[LayoutLink(
                uri='https://doi.org/10.12345/fern.2001', coordinates_list=[COORDINATES_1]
            )]
        )])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document
        )
        ref = next(iter(semantic_document.iter_by_type_recursively(SemanticReference)))
        assert [
            identifier.value for identifier in ref.iter_by_type(SemanticExternalIdentifier)
        ] == ['10.12345/fern.2001']

    @pytest.mark.parametrize('fragment_link_doi,reference_kept_by_any_of,expected_dois', [
        ('previous_reference', ['title', 'doi'], [['10.12345/fern.2001']]),
        ('previous_reference', list(DEFAULT_REFERENCE_KEPT_BY_ANY_OF), [['10.12345/fern.2001']]),
        ('own_reference', ['title', 'doi'], [[], ['10.12345/fern.2001']])
    ])
    def test_should_place_the_doi_of_a_link_that_is_all_a_reference_has(
        self,
        fulltext_models_mock: MockFullTextModels,
        fragment_link_doi: str,
        reference_kept_by_any_of: List[str],
        expected_dois: List[List[str]]
    ):
        label_block = LayoutBlock.for_text('1')
        ref_title_block = _get_layout_block_for_text(
            'Ferns of the north', COORDINATES_1._replace(y=400)
        )
        fragment_block = _get_layout_block_for_text('Publisher Full Text', COORDINATES_1)
        ref_block = LayoutBlock.merge_blocks([label_block, ref_title_block, fragment_block])
        fulltext_processor = FullTextProcessor(
            fulltext_models_mock,
            FullTextProcessorConfig(
                extract=ExtractConfig(reference_fields=True),
                references=ReferencesConfig(
                    kept_by_any_of=reference_kept_by_any_of,
                    fragment_link_doi=fragment_link_doi
                )
            )
        )
        fulltext_models_mock.segmentation_model_mock.update_label_by_layout_block(
            ref_block, '<references>'
        )
        reference_segmenter_model_mock = fulltext_models_mock.reference_segmenter_model_mock
        reference_segmenter_model_mock.update_label_by_layout_block(label_block, '<label>')
        reference_segmenter_model_mock.update_label_by_layout_block(ref_title_block, '<reference>')
        reference_segmenter_model_mock.update_label_by_layout_block(fragment_block, '<reference>')
        citation_model_mock = fulltext_models_mock.citation_model_mock
        citation_model_mock.update_label_by_layout_block(ref_title_block, '<title>')
        citation_model_mock.update_label_by_layout_block(fragment_block, '<publisher>')
        layout_document = LayoutDocument(pages=[LayoutPage(
            blocks=[ref_block],
            links=[LayoutLink(
                uri='https://doi.org/10.12345/fern.2001', coordinates_list=[COORDINATES_1]
            )]
        )])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document
        )
        assert [
            [identifier.value for identifier in ref.iter_by_type(SemanticExternalIdentifier)]
            for ref in semantic_document.iter_by_type_recursively(SemanticReference)
        ] == expected_dois

    def test_should_extract_invalid_reference_from_document(
        self, fulltext_models_mock: MockFullTextModels
    ):
        other_body = LayoutBlock.for_text('the body')
        citation_block = LayoutBlock.for_text('1')
        body_block = LayoutBlock.merge_blocks([other_body, citation_block])
        invalid_reference_block = LayoutBlock.for_text('This is an invalid reference 1')
        ref_text_block = invalid_reference_block
        ref_block = ref_text_block
        fulltext_processor = FullTextProcessor(
            fulltext_models_mock,
            FullTextProcessorConfig(extract=ExtractConfig(reference_fields=True))
        )

        segmentation_model_mock = fulltext_models_mock.segmentation_model_mock
        fulltext_model_mock = fulltext_models_mock.fulltext_model_mock
        reference_segmenter_model_mock = fulltext_models_mock.reference_segmenter_model_mock
        citation_model_mock = fulltext_models_mock.citation_model_mock

        segmentation_model_mock.update_label_by_layout_block(
            body_block, '<body>'
        )
        segmentation_model_mock.update_label_by_layout_block(
            ref_block, '<references>'
        )

        fulltext_model_mock.update_label_by_layout_block(
            other_body, '<section>'
        )
        fulltext_model_mock.update_label_by_layout_block(
            citation_block, '<citation_marker>'
        )

        reference_segmenter_model_mock.update_label_by_layout_block(
            ref_text_block, '<reference>'
        )

        citation_model_mock.update_label_by_layout_block(
            invalid_reference_block, 'O'
        )

        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[
            body_block,
            ref_block
        ])])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document
        )
        LOGGER.debug('semantic_document: %s', semantic_document)
        assert semantic_document is not None
        reference_list = list(semantic_document.back_section.iter_by_type(SemanticReferenceList))
        assert len(reference_list) == 1
        references = list(reference_list[0].iter_by_type(SemanticInvalidReference))
        assert len(references) == 1
        assert references[0].get_text() == invalid_reference_block.text

    def test_should_extract_author_names_from_references_fields(
        self, fulltext_models_mock: MockFullTextModels
    ):
        given_name_block = LayoutBlock.for_text('Given name')
        surname_block = LayoutBlock.for_text('Surname')
        other_block = LayoutBlock.for_text('Other')
        authors_block = LayoutBlock.merge_blocks([
            given_name_block, other_block, surname_block
        ])
        ref_text_block = LayoutBlock.merge_blocks([
            authors_block
        ])
        ref_block = LayoutBlock.merge_blocks([ref_text_block])
        fulltext_processor = FullTextProcessor(
            fulltext_models_mock,
            FullTextProcessorConfig(extract=ExtractConfig(reference_fields=True))
        )

        segmentation_model_mock = fulltext_models_mock.segmentation_model_mock
        reference_segmenter_model_mock = fulltext_models_mock.reference_segmenter_model_mock
        citation_model_mock = fulltext_models_mock.citation_model_mock
        name_citation_model_mock = fulltext_models_mock.name_citation_model_mock

        segmentation_model_mock.update_label_by_layout_block(
            ref_block, '<references>'
        )

        reference_segmenter_model_mock.update_label_by_layout_block(
            ref_text_block, '<reference>'
        )

        citation_model_mock.update_label_by_layout_block(
            authors_block, '<author>'
        )

        name_citation_model_mock.update_label_by_layout_block(
            given_name_block, '<forename>'
        )
        name_citation_model_mock.update_label_by_layout_block(
            surname_block, '<surname>'
        )

        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[
            ref_block
        ])])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document
        )
        LOGGER.debug('semantic_document: %s', semantic_document)
        assert semantic_document is not None
        reference_list = list(semantic_document.back_section.iter_by_type(SemanticReferenceList))
        assert len(reference_list) == 1
        references = list(reference_list[0].iter_by_type(SemanticReference))
        assert len(references) == 1
        ref = references[0]
        author_lists = list(ref.iter_by_type(SemanticAuthorList))
        assert len(author_lists) == 1
        authors = list(author_lists[0].iter_by_type(SemanticAuthor))
        assert len(authors) == 1
        assert authors[0].given_name_text == given_name_block.text
        assert authors[0].surname_text == surname_block.text

    def test_should_not_parse_names_from_et_al_on(
        self, fulltext_models_mock: MockFullTextModels
    ):
        authors_tokens = list(LayoutBlock.for_text('Ada Fernley, et al. ').iter_all_tokens())
        given_name_block = LayoutBlock.for_tokens(authors_tokens[:1])
        surname_block = LayoutBlock.for_tokens(authors_tokens[1:2])
        et_al_block = LayoutBlock.for_tokens(authors_tokens[3:])
        authors_block = LayoutBlock.for_tokens(authors_tokens)
        title_block = LayoutBlock.for_text('Ferns of the north ')
        later_authors_block = LayoutBlock.for_text('Bo Mossby')
        ref_text_block = LayoutBlock.merge_blocks([
            authors_block, title_block, later_authors_block
        ])
        ref_block = LayoutBlock.merge_blocks([ref_text_block])
        fulltext_processor = FullTextProcessor(
            fulltext_models_mock,
            FullTextProcessorConfig(extract=ExtractConfig(reference_fields=True))
        )
        fulltext_models_mock.segmentation_model_mock.update_label_by_layout_block(
            ref_block, '<references>'
        )
        fulltext_models_mock.reference_segmenter_model_mock.update_label_by_layout_block(
            ref_text_block, '<reference>'
        )
        citation_model_mock = fulltext_models_mock.citation_model_mock
        citation_model_mock.update_label_by_layout_block(authors_block, '<author>')
        citation_model_mock.update_label_by_layout_block(title_block, '<title>')
        citation_model_mock.update_label_by_layout_block(later_authors_block, '<author>')
        name_citation_model_mock = fulltext_models_mock.name_citation_model_mock
        name_citation_model_mock.update_label_by_layout_block(given_name_block, '<forename>')
        name_citation_model_mock.update_label_by_layout_block(surname_block, '<surname>')
        name_citation_model_mock.update_label_by_layout_block(et_al_block, '<surname>')
        name_citation_model_mock.update_label_by_layout_block(later_authors_block, '<surname>')

        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=LayoutDocument(pages=[LayoutPage(blocks=[ref_block])])
        )
        assert semantic_document is not None
        ref = next(iter(
            semantic_document.back_section.iter_by_type_recursively(SemanticReference)
        ))
        authors = list(ref.iter_by_type_recursively(SemanticAuthor))
        assert [author.surname_text for author in authors] == ['Fernley']
        assert 'et al.' in ref.get_text()
        assert 'Bo Mossby' in ref.get_text()

    @pytest.mark.parametrize(
        'reference_kept_by_any_of,expected_type',
        [(['title', 'url'], SemanticReference), (['title'], SemanticInvalidReference)]
    )
    def test_should_keep_reference_only_with_a_configured_field(
        self,
        fulltext_models_mock: MockFullTextModels,
        reference_kept_by_any_of: List[str],
        expected_type: type
    ):
        url_block = LayoutBlock.for_text('https://ferns.test/map')
        fulltext_processor = FullTextProcessor(
            fulltext_models_mock,
            FullTextProcessorConfig(
                extract=ExtractConfig(reference_fields=True),
                references=ReferencesConfig(kept_by_any_of=reference_kept_by_any_of)
            )
        )
        fulltext_models_mock.segmentation_model_mock.update_label_by_layout_block(
            url_block, '<references>'
        )
        fulltext_models_mock.reference_segmenter_model_mock.update_label_by_layout_block(
            url_block, '<reference>'
        )
        fulltext_models_mock.citation_model_mock.update_label_by_layout_block(
            url_block, '<web>'
        )
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=LayoutDocument(pages=[LayoutPage(blocks=[url_block])])
        )
        reference_list = list(semantic_document.back_section.iter_by_type(SemanticReferenceList))
        assert [
            type(ref) for ref in reference_list[0]
            if isinstance(ref, (SemanticReference, SemanticInvalidReference))
        ] == [expected_type]

    def test_should_extract_editor_names_from_references_fields(
        self, fulltext_models_mock: MockFullTextModels
    ):
        given_name_block = LayoutBlock.for_text('Given name')
        surname_block = LayoutBlock.for_text('Surname')
        other_block = LayoutBlock.for_text('Other')
        editors_block = LayoutBlock.merge_blocks([
            given_name_block, other_block, surname_block
        ])
        ref_text_block = LayoutBlock.merge_blocks([
            editors_block
        ])
        ref_block = LayoutBlock.merge_blocks([ref_text_block])
        fulltext_processor = FullTextProcessor(
            fulltext_models_mock,
            FullTextProcessorConfig(
                extract=ExtractConfig(
                    reference_fields=True,
                    reference_authors=False,
                    reference_editors=True
                )
            )
        )

        segmentation_model_mock = fulltext_models_mock.segmentation_model_mock
        reference_segmenter_model_mock = fulltext_models_mock.reference_segmenter_model_mock
        citation_model_mock = fulltext_models_mock.citation_model_mock
        name_citation_model_mock = fulltext_models_mock.name_citation_model_mock

        segmentation_model_mock.update_label_by_layout_block(
            ref_block, '<references>'
        )

        reference_segmenter_model_mock.update_label_by_layout_block(
            ref_text_block, '<reference>'
        )

        citation_model_mock.update_label_by_layout_block(
            editors_block, '<editor>'
        )

        name_citation_model_mock.update_label_by_layout_block(
            given_name_block, '<forename>'
        )
        name_citation_model_mock.update_label_by_layout_block(
            surname_block, '<surname>'
        )

        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[
            ref_block
        ])])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document
        )
        LOGGER.debug('semantic_document: %s', semantic_document)
        assert semantic_document is not None
        reference_list = list(semantic_document.back_section.iter_by_type(SemanticReferenceList))
        assert len(reference_list) == 1
        references = list(reference_list[0].iter_by_type(SemanticReference))
        assert len(references) == 1
        ref = references[0]
        editor_lists = list(ref.iter_by_type(SemanticEditorList))
        assert len(editor_lists) == 1
        editors = list(editor_lists[0].iter_by_type(SemanticEditor))
        assert len(editors) == 1
        assert editors[0].given_name_text == given_name_block.text
        assert editors[0].surname_text == surname_block.text

    @pytest.mark.parametrize(
        'segmentation_label',
        ['<body>', '<annex>']
    )
    def test_should_extract_figure_label_caption_and_graphic(
        self, fulltext_models_mock: MockFullTextModels,
        segmentation_label: str
    ):
        citation_block = LayoutBlock.for_text('Figure 1')
        _coordinates = COORDINATES_1
        graphic_local_file_path = '/path/to/graphic1.svg'
        graphic = LayoutGraphic(
            coordinates=_coordinates,
            local_file_path=graphic_local_file_path,
            page_meta=PAGE_META_1
        )
        _coordinates = _coordinates.move_by(dy=110)
        label_block = _get_layout_block_for_text('Figure 1', coordinates=_coordinates)
        _coordinates = _coordinates.move_by(dy=10)
        caption_block = _get_layout_block_for_text('Caption 1', coordinates=_coordinates)
        other_block = LayoutBlock.for_text('Other')
        figure_block = LayoutBlock.merge_blocks([
            label_block, other_block, caption_block
        ])
        fulltext_block = LayoutBlock.merge_blocks([citation_block, figure_block])
        fulltext_processor = FullTextProcessor(
            fulltext_models_mock,
            FullTextProcessorConfig(
                extract=ExtractConfig(
                    figure_fields=True,
                    graphics=True,
                    graphic_assets=True
                )
            )
        )

        segmentation_model_mock = fulltext_models_mock.segmentation_model_mock
        fulltext_model_mock = fulltext_models_mock.fulltext_model_mock
        figure_model_mock = fulltext_models_mock.figure_model_mock

        segmentation_model_mock.update_label_by_layout_block(
            fulltext_block, segmentation_label
        )

        fulltext_model_mock.update_label_by_layout_block(
            citation_block, '<figure_marker>'
        )
        fulltext_model_mock.update_label_by_layout_block(
            figure_block, '<figure>'
        )

        figure_model_mock.update_label_by_layout_block(
            label_block, '<label>'
        )
        figure_model_mock.update_label_by_layout_block(
            caption_block, '<figDesc>'
        )

        layout_document = LayoutDocument(pages=[LayoutPage(
            blocks=[fulltext_block],
            graphics=[graphic]
        )])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document
        )
        LOGGER.debug('semantic_document: %s', semantic_document)
        assert semantic_document is not None
        figure_list = list(iter_by_semantic_type_recursively(
            [semantic_document.body_section, semantic_document.back_section],
            SemanticFigure
        ))
        assert len(figure_list) == 1
        figure = figure_list[0]
        assert figure.get_text_by_type(SemanticLabel) == label_block.text
        assert figure.get_text_by_type(SemanticCaption) == caption_block.text
        assert figure.content_id == 'fig_0'
        figure_citation_list = list(
            semantic_document.iter_by_type_recursively(SemanticFigureCitation)
        )
        assert len(figure_citation_list) == 1
        assert figure_citation_list[0].get_text() == citation_block.text
        assert figure_citation_list[0].target_content_ids == ['fig_0']
        semantic_graphic_list = list(figure.iter_by_type(SemanticGraphic))
        assert semantic_graphic_list
        assert semantic_graphic_list[0].layout_graphic == graphic
        assert semantic_graphic_list[0].relative_path == os.path.basename(
            graphic_local_file_path
        )

    @pytest.mark.parametrize(
        'segmentation_label',
        ['<body>', '<annex>']
    )
    def test_should_detect_and_extract_figure_graphic(
        self, fulltext_models_mock: MockFullTextModels,
        tmp_path: Path,
        get_cv_document_graphic_provider_mock: MagicMock,
        segmentation_label: str
    ):
        _coordinates = COORDINATES_1
        graphic_local_file_path = '/path/to/graphic1.svg'
        graphic = LayoutGraphic(
            coordinates=_coordinates,
            local_file_path=graphic_local_file_path,
            page_meta=PAGE_META_1
        )
        iter_semantic_graphic_for_layout_document_mock = (
            get_cv_document_graphic_provider_mock
            .return_value
            .iter_semantic_graphic_for_layout_document
        )
        iter_semantic_graphic_for_layout_document_mock.return_value = [SemanticGraphic(
            layout_graphic=graphic,
            relative_path=os.path.basename(graphic_local_file_path)
        )]
        _coordinates = _coordinates.move_by(dy=110)
        label_block = _get_layout_block_for_text('Figure 1', coordinates=_coordinates)
        _coordinates = _coordinates.move_by(dy=10)
        caption_block = _get_layout_block_for_text('Caption 1', coordinates=_coordinates)
        other_block = LayoutBlock.for_text('Other')
        figure_block = LayoutBlock.merge_blocks([
            label_block, other_block, caption_block
        ])
        fulltext_block = LayoutBlock.merge_blocks([figure_block])
        fulltext_processor = FullTextProcessor(
            fulltext_models_mock,
            FullTextProcessorConfig(
                extract=ExtractConfig(
                    figure_fields=True,
                    graphics=True,
                    graphic_assets=True
                ),
                use_cv_model=True
            )
        )
        processor_document_context = FullTextProcessorDocumentContext(
            pdf_path=str(tmp_path / 'test.pdf'),
            temp_dir=str(tmp_path)
        )

        segmentation_model_mock = fulltext_models_mock.segmentation_model_mock
        fulltext_model_mock = fulltext_models_mock.fulltext_model_mock
        figure_model_mock = fulltext_models_mock.figure_model_mock

        segmentation_model_mock.update_label_by_layout_block(
            fulltext_block, segmentation_label
        )

        fulltext_model_mock.update_label_by_layout_block(
            figure_block, '<figure>'
        )

        figure_model_mock.update_label_by_layout_block(
            label_block, '<label>'
        )
        figure_model_mock.update_label_by_layout_block(
            caption_block, '<figDesc>'
        )

        layout_document = LayoutDocument(pages=[LayoutPage(
            blocks=[fulltext_block]
        )])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document,
            context=processor_document_context
        )
        LOGGER.debug('semantic_document: %s', semantic_document)
        assert semantic_document is not None
        figure_list = list(iter_by_semantic_type_recursively(
            [semantic_document.body_section, semantic_document.back_section],
            SemanticFigure
        ))
        assert len(figure_list) == 1
        figure = figure_list[0]
        assert figure.get_text_by_type(SemanticLabel) == label_block.text
        assert figure.get_text_by_type(SemanticCaption) == caption_block.text
        semantic_graphic_list = list(figure.iter_by_type(SemanticGraphic))
        assert semantic_graphic_list
        assert semantic_graphic_list[0].layout_graphic == graphic
        assert semantic_graphic_list[0].relative_path == os.path.basename(
            graphic_local_file_path
        )
        assert get_cv_document_graphic_provider_mock.call_args[1]['page_numbers'] == [
            _coordinates.page_number
        ]

    @pytest.mark.parametrize(
        'segmentation_label',
        ['<body>', '<annex>']
    )
    def test_should_extract_table_label_caption(
        self, fulltext_models_mock: MockFullTextModels,
        segmentation_label: str
    ):
        citation_block = LayoutBlock.for_text('Table 1')
        label_block = LayoutBlock.for_text('Table 1')
        caption_block = LayoutBlock.for_text('Caption 1')
        other_block = LayoutBlock.for_text('Other')
        figure_block = LayoutBlock.merge_blocks([
            label_block, other_block, caption_block
        ])
        fulltext_block = LayoutBlock.merge_blocks([citation_block, figure_block])
        fulltext_processor = FullTextProcessor(
            fulltext_models_mock,
            FullTextProcessorConfig(extract=ExtractConfig(table_fields=True))
        )

        segmentation_model_mock = fulltext_models_mock.segmentation_model_mock
        fulltext_model_mock = fulltext_models_mock.fulltext_model_mock
        table_model_mock = fulltext_models_mock.table_model_mock

        segmentation_model_mock.update_label_by_layout_block(
            fulltext_block, segmentation_label
        )

        fulltext_model_mock.update_label_by_layout_block(
            citation_block, '<table_marker>'
        )
        fulltext_model_mock.update_label_by_layout_block(
            figure_block, '<table>'
        )

        table_model_mock.update_label_by_layout_block(
            label_block, '<label>'
        )
        table_model_mock.update_label_by_layout_block(
            caption_block, '<figDesc>'
        )

        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[
            fulltext_block
        ])])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document
        )
        LOGGER.debug('semantic_document: %s', semantic_document)
        assert semantic_document is not None
        table_list = list(iter_by_semantic_type_recursively(
            [semantic_document.body_section, semantic_document.back_section],
            SemanticTable
        ))
        assert len(table_list) == 1
        table = table_list[0]
        assert table.get_text_by_type(SemanticLabel) == label_block.text
        assert table.get_text_by_type(SemanticCaption) == caption_block.text
        assert table.content_id == 'tab_0'
        table_citation_list = list(
            semantic_document.iter_by_type_recursively(SemanticTableCitation)
        )
        assert len(table_citation_list) == 1
        assert table_citation_list[0].get_text() == citation_block.text
        assert table_citation_list[0].target_content_ids == ['tab_0']

    def test_should_keep_a_file_for_every_graphic_when_extracting_assets(
        self, fulltext_models_mock: MockFullTextModels,
        tmp_path: Path
    ):
        page_graphics = [
            LayoutGraphic(
                coordinates=COORDINATES_1._replace(x=10 + index * 205),
                local_file_path='/path/to/graphic%d.png' % index,
                graphic_type='image',
                page_meta=PAGE_META_1
            )
            for index in range(2)
        ]
        _coordinates = COORDINATES_1.move_by(dy=110)
        label_block = _get_layout_block_for_text('Figure 1', coordinates=_coordinates)
        _coordinates = _coordinates.move_by(dy=10)
        caption_block = _get_layout_block_for_text('Caption 1', coordinates=_coordinates)
        figure_block = LayoutBlock.merge_blocks([label_block, caption_block])
        fulltext_processor = FullTextProcessor(
            fulltext_models_mock,
            FullTextProcessorConfig(
                extract=ExtractConfig(
                    figure_fields=True,
                    graphics=True,
                    graphic_assets=True
                )
            )
        )
        segmentation_model_mock = fulltext_models_mock.segmentation_model_mock
        fulltext_model_mock = fulltext_models_mock.fulltext_model_mock
        figure_model_mock = fulltext_models_mock.figure_model_mock
        segmentation_model_mock.update_label_by_layout_block(figure_block, '<body>')
        fulltext_model_mock.update_label_by_layout_block(figure_block, '<figure>')
        figure_model_mock.update_label_by_layout_block(label_block, '<label>')
        figure_model_mock.update_label_by_layout_block(caption_block, '<figDesc>')
        layout_document = LayoutDocument(pages=[LayoutPage(
            blocks=[figure_block],
            graphics=page_graphics,
            meta=PAGE_META_1
        )])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document,
            context=FullTextProcessorDocumentContext(
                pdf_path=str(tmp_path / 'test.pdf'), temp_dir=str(tmp_path)
            )
        )
        semantic_graphic_list = list(semantic_document.iter_by_type_recursively(
            SemanticGraphic
        ))
        assert semantic_graphic_list
        for semantic_graphic in semantic_graphic_list:
            assert semantic_graphic.relative_path
            assert semantic_graphic.layout_graphic
            assert semantic_graphic.layout_graphic.local_file_path

    @pytest.mark.parametrize(
        'segmentation_label',
        ['<body>', '<annex>']
    )
    def test_should_detect_and_extract_table_graphic(
        self, fulltext_models_mock: MockFullTextModels,
        tmp_path: Path,
        get_cv_document_graphic_provider_mock: MagicMock,
        segmentation_label: str
    ):
        _coordinates = COORDINATES_1
        graphic_local_file_path = '/path/to/graphic1.svg'
        graphic = LayoutGraphic(
            coordinates=_coordinates,
            local_file_path=graphic_local_file_path,
            page_meta=PAGE_META_1
        )
        iter_semantic_graphic_for_layout_document_mock = (
            get_cv_document_graphic_provider_mock
            .return_value
            .iter_semantic_graphic_for_layout_document
        )
        iter_semantic_graphic_for_layout_document_mock.return_value = [SemanticGraphic(
            layout_graphic=graphic,
            relative_path=os.path.basename(graphic_local_file_path)
        )]
        _coordinates = _coordinates.move_by(dy=110)
        label_block = _get_layout_block_for_text('Table 1', coordinates=_coordinates)
        _coordinates = _coordinates.move_by(dy=10)
        caption_block = _get_layout_block_for_text('Caption 1', coordinates=_coordinates)
        other_block = LayoutBlock.for_text('Other')
        table_block = LayoutBlock.merge_blocks([
            label_block, other_block, caption_block
        ])

        fulltext_block = LayoutBlock.merge_blocks([table_block])
        fulltext_processor = FullTextProcessor(
            fulltext_models_mock,
            FullTextProcessorConfig(
                extract=ExtractConfig(
                    figure_fields=True,
                    graphics=True,
                    graphic_assets=True
                ),
                use_cv_model=True
            )
        )
        processor_document_context = FullTextProcessorDocumentContext(
            pdf_path=str(tmp_path / 'test.pdf'),
            temp_dir=str(tmp_path)
        )

        segmentation_model_mock = fulltext_models_mock.segmentation_model_mock
        fulltext_model_mock = fulltext_models_mock.fulltext_model_mock
        table_model_mock = fulltext_models_mock.table_model_mock

        segmentation_model_mock.update_label_by_layout_block(
            fulltext_block, segmentation_label
        )

        fulltext_model_mock.update_label_by_layout_block(
            table_block, '<table>'
        )

        table_model_mock.update_label_by_layout_block(
            label_block, '<label>'
        )
        table_model_mock.update_label_by_layout_block(
            caption_block, '<figDesc>'
        )

        layout_document = LayoutDocument(pages=[LayoutPage(
            blocks=[fulltext_block]
        )])
        semantic_document = fulltext_processor.get_semantic_document_for_layout_document(
            layout_document=layout_document,
            context=processor_document_context
        )
        LOGGER.debug('semantic_document: %s', semantic_document)
        assert semantic_document is not None
        table_list = list(iter_by_semantic_type_recursively(
            [semantic_document.body_section, semantic_document.back_section],
            SemanticTable
        ))
        assert len(table_list) == 1
        table = table_list[0]
        assert table.get_text_by_type(SemanticLabel) == label_block.text
        assert table.get_text_by_type(SemanticCaption) == caption_block.text
        semantic_graphic_list = list(table.iter_by_type(SemanticGraphic))
        assert semantic_graphic_list
        assert semantic_graphic_list[0].layout_graphic == graphic
        assert semantic_graphic_list[0].relative_path == os.path.basename(
            graphic_local_file_path
        )
        assert get_cv_document_graphic_provider_mock.call_args[1]['page_numbers'] == [
            _coordinates.page_number
        ]


FERN_DOI = '10.12345/fern.2001'


def _raw_reference(text: str, y: float, label: str = '') -> SemanticRawReference:
    block = _get_layout_block_for_text(text, COORDINATES_1._replace(y=y))
    raw_reference = SemanticRawReference([SemanticRawReferenceText(layout_block=block)])
    if label:
        raw_reference.add_content(SemanticLabel(layout_block=LayoutBlock.for_text(label)))
    return raw_reference


def _dois(ref: SemanticReference) -> List[str]:
    return [
        str(identifier.value) for identifier in ref.iter_by_type(SemanticExternalIdentifier)
    ]


class TestFullTextProcessorFragmentLinkDoiConfig:
    def test_should_refuse_an_unknown_place_for_a_link_doi(self):
        with pytest.raises(ValueError, match='own-reference'):
            FullTextProcessor(
                MockFullTextModels(),
                FullTextProcessorConfig(
                    references=ReferencesConfig(fragment_link_doi='own-reference')
                )
            )


class TestGiveFragmentLinkDoisToPreviousReferences:
    FRAGMENT_LINKS = [LayoutLink(
        uri=f'https://doi.org/{FERN_DOI}', coordinates_list=[COORDINATES_1._replace(y=300)]
    )]

    def test_should_give_the_doi_to_the_reference_just_before(self):
        previous = SemanticReference()
        give_fragment_link_dois_to_previous_references([
            (_raw_reference('Ferns of the north', y=100), previous),
            (_raw_reference('Publisher Full Text', y=300), SemanticInvalidReference())
        ], self.FRAGMENT_LINKS)
        assert _dois(previous) == [FERN_DOI]

    def test_should_not_give_the_doi_past_another_dropped_reference(self):
        previous = SemanticReference()
        give_fragment_link_dois_to_previous_references([
            (_raw_reference('Ferns of the north', y=100), previous),
            (_raw_reference('Page 12', y=200), SemanticInvalidReference()),
            (_raw_reference('Publisher Full Text', y=300), SemanticInvalidReference())
        ], self.FRAGMENT_LINKS)
        assert not _dois(previous)

    def test_should_give_the_doi_past_another_split_off_line(self):
        previous = SemanticReference()
        give_fragment_link_dois_to_previous_references([
            (_raw_reference('Ferns of the north', y=100), previous),
            (_raw_reference('PubMed Abstract', y=200), SemanticInvalidReference()),
            (_raw_reference('Publisher Full Text', y=300), SemanticInvalidReference())
        ], self.FRAGMENT_LINKS)
        assert _dois(previous) == [FERN_DOI]

    def test_should_not_give_the_doi_across_a_heading(self):
        previous = SemanticReference()
        give_fragment_link_dois_to_previous_references([
            (_raw_reference('Ferns of the north', y=100), previous),
            SemanticHeading(layout_block=LayoutBlock.for_text('Further reading')),
            (_raw_reference('Publisher Full Text', y=300), SemanticInvalidReference())
        ], self.FRAGMENT_LINKS)
        assert not _dois(previous)

    def test_should_give_the_doi_past_a_note(self):
        previous = SemanticReference()
        give_fragment_link_dois_to_previous_references([
            (_raw_reference('Ferns of the north', y=100), previous),
            SemanticNote(layout_block=LayoutBlock.for_text('Page 12'), note_type='other'),
            (_raw_reference('Publisher Full Text', y=300), SemanticInvalidReference())
        ], self.FRAGMENT_LINKS)
        assert _dois(previous) == [FERN_DOI]

    def test_should_keep_the_doi_the_previous_reference_has(self):
        previous = SemanticReference([SemanticExternalIdentifier(
            value='10.5678/moss',
            external_identifier_type=SemanticExternalIdentifierTypes.DOI
        )])
        give_fragment_link_dois_to_previous_references([
            (_raw_reference('Ferns of the north', y=100), previous),
            (_raw_reference('Publisher Full Text', y=300), SemanticInvalidReference())
        ], self.FRAGMENT_LINKS)
        assert _dois(previous) == ['10.5678/moss']

    def test_should_not_give_away_the_doi_of_a_reference_with_a_year(self):
        previous = SemanticReference()
        give_fragment_link_dois_to_previous_references([
            (_raw_reference('Ferns of the north', y=100), previous),
            (_raw_reference('Mossby B. 2020. Moss of the south', y=300), SemanticInvalidReference())
        ], self.FRAGMENT_LINKS)
        assert not _dois(previous)

    def test_should_not_give_away_the_doi_of_a_numbered_reference(self):
        previous = SemanticReference()
        give_fragment_link_dois_to_previous_references([
            (_raw_reference('Ferns of the north', y=100), previous),
            (_raw_reference('Mossby of the south', y=300, label='2'), SemanticInvalidReference())
        ], self.FRAGMENT_LINKS)
        assert not _dois(previous)


class TestFullTextProcessorAffiliationAttachment:
    """Affiliations are attached to authors the way GROBID attaches them."""

    def _setup_author(
        self,
        fulltext_models_mock: MockFullTextModels,
        given_name_block: LayoutBlock,
        surname_block: LayoutBlock,
        marker_block: Optional[LayoutBlock] = None
    ) -> LayoutBlock:
        fulltext_models_mock.name_header_model_mock.update_label_by_layout_block(
            given_name_block, '<forename>'
        )
        fulltext_models_mock.name_header_model_mock.update_label_by_layout_block(
            surname_block, '<surname>'
        )
        blocks = [given_name_block, surname_block]
        if marker_block is not None:
            fulltext_models_mock.name_header_model_mock.update_label_by_layout_block(
                marker_block, '<marker>'
            )
            blocks.append(marker_block)
        return LayoutBlock.merge_blocks(blocks)

    def _setup_affiliation(
        self,
        fulltext_models_mock: MockFullTextModels,
        institution_block: LayoutBlock,
        marker_block: Optional[LayoutBlock] = None
    ) -> LayoutBlock:
        fulltext_models_mock.affiliation_address_model_mock.update_label_by_layout_block(
            institution_block, '<institution>'
        )
        blocks = [institution_block]
        if marker_block is not None:
            fulltext_models_mock.affiliation_address_model_mock.update_label_by_layout_block(
                marker_block, '<marker>'
            )
            blocks = [marker_block, institution_block]
        return LayoutBlock.merge_blocks(blocks)

    def _get_semantic_document(
        self,
        fulltext_models_mock: MockFullTextModels,
        author_blocks: List[LayoutBlock],
        affiliation_blocks: List[LayoutBlock],
        config: FullTextProcessorConfig = FullTextProcessorConfig()
    ) -> SemanticDocument:
        header_block = LayoutBlock.merge_blocks(author_blocks + affiliation_blocks)
        fulltext_models_mock.segmentation_model_mock.update_label_by_layout_block(
            header_block, '<header>'
        )
        for author_block in author_blocks:
            if author_block.text == 'Title':
                continue
            fulltext_models_mock.header_model_mock.update_label_by_layout_block(
                author_block, '<author>'
            )
        for affiliation_block in affiliation_blocks:
            fulltext_models_mock.header_model_mock.update_label_by_layout_block(
                affiliation_block, '<affiliation>'
            )
        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[header_block])])
        return FullTextProcessor(
            fulltext_models_mock, config=config
        ).get_semantic_document_for_layout_document(layout_document=layout_document)

    def test_should_keep_one_of_two_affiliations_with_the_same_text(
        self, fulltext_models_mock: MockFullTextModels
    ):
        author_block = self._setup_author(
            fulltext_models_mock, LayoutBlock.for_text('John'), LayoutBlock.for_text('Smith')
        )
        affiliation_block_1 = self._setup_affiliation(
            fulltext_models_mock, LayoutBlock.for_text('Institution1')
        )
        affiliation_block_2 = self._setup_affiliation(
            fulltext_models_mock, LayoutBlock.for_text('Institution1')
        )
        semantic_document = self._get_semantic_document(
            fulltext_models_mock, [author_block], [affiliation_block_1, affiliation_block_2]
        )
        (author,) = semantic_document.front.authors
        assert len(author.affiliations) == 1
        assert list(
            semantic_document.front.iter_by_type(SemanticAffiliationAddress)
        ) == author.affiliations

    def test_should_give_a_lone_affiliation_to_every_author(
        self, fulltext_models_mock: MockFullTextModels
    ):
        author_block = LayoutBlock.merge_blocks([
            self._setup_author(
                fulltext_models_mock, LayoutBlock.for_text('John'), LayoutBlock.for_text('Smith')
            ),
            self._setup_author(
                fulltext_models_mock, LayoutBlock.for_text('Maria'), LayoutBlock.for_text('Madison')
            )
        ])
        affiliation_block = self._setup_affiliation(
            fulltext_models_mock, LayoutBlock.for_text('Institution1')
        )
        semantic_document = self._get_semantic_document(
            fulltext_models_mock, [author_block], [affiliation_block]
        )
        authors = semantic_document.front.authors
        assert [author.surname_text for author in authors] == ['Smith', 'Madison']
        assert [
            [aff.content_id for aff in author.affiliations]
            for author in authors
        ] == [['aff0'], ['aff0']]

    def test_should_attach_affiliations_by_their_markers(
        self, fulltext_models_mock: MockFullTextModels
    ):
        author_block = LayoutBlock.merge_blocks([
            self._setup_author(
                fulltext_models_mock,
                LayoutBlock.for_text('John'),
                LayoutBlock.for_text('Smith'),
                LayoutBlock.for_text('2')
            ),
            self._setup_author(
                fulltext_models_mock,
                LayoutBlock.for_text('Maria'),
                LayoutBlock.for_text('Madison'),
                LayoutBlock.for_text('1')
            )
        ])
        affiliation_block_1 = self._setup_affiliation(
            fulltext_models_mock, LayoutBlock.for_text('Institution1'), LayoutBlock.for_text('1')
        )
        affiliation_block_2 = self._setup_affiliation(
            fulltext_models_mock, LayoutBlock.for_text('Institution2'), LayoutBlock.for_text('2')
        )
        semantic_document = self._get_semantic_document(
            fulltext_models_mock, [author_block], [affiliation_block_1, affiliation_block_2]
        )
        authors = semantic_document.front.authors
        assert [author.surname_text for author in authors] == ['Smith', 'Madison']
        assert [
            [aff.get_text_by_type(SemanticInstitution) for aff in author.affiliations]
            for author in authors
        ] == [['Institution2'], ['Institution1']]

    def test_should_link_an_affiliation_block_to_the_author_block_before_it(
        self, fulltext_models_mock: MockFullTextModels
    ):
        # GROBID 0.9.1's pre-link by the preceding author cluster, with no marker
        author_block_1 = self._setup_author(
            fulltext_models_mock, LayoutBlock.for_text('John'), LayoutBlock.for_text('Smith')
        )
        affiliation_block_1 = self._setup_affiliation(
            fulltext_models_mock, LayoutBlock.for_text('Institution1')
        )
        author_block_2 = self._setup_author(
            fulltext_models_mock, LayoutBlock.for_text('Maria'), LayoutBlock.for_text('Madison')
        )
        affiliation_block_2 = self._setup_affiliation(
            fulltext_models_mock, LayoutBlock.for_text('Institution2')
        )
        header_block = LayoutBlock.merge_blocks([
            author_block_1, affiliation_block_1, author_block_2, affiliation_block_2
        ])
        fulltext_models_mock.segmentation_model_mock.update_label_by_layout_block(
            header_block, '<header>'
        )
        for author_block in [author_block_1, author_block_2]:
            fulltext_models_mock.header_model_mock.update_label_by_layout_block(
                author_block, '<author>'
            )
        for affiliation_block in [affiliation_block_1, affiliation_block_2]:
            fulltext_models_mock.header_model_mock.update_label_by_layout_block(
                affiliation_block, '<affiliation>'
            )
        layout_document = LayoutDocument(pages=[LayoutPage(blocks=[header_block])])
        semantic_document = FullTextProcessor(
            fulltext_models_mock
        ).get_semantic_document_for_layout_document(layout_document=layout_document)
        authors = semantic_document.front.authors
        assert [author.surname_text for author in authors] == ['Smith', 'Madison']
        assert [
            [aff.get_text_by_type(SemanticInstitution) for aff in author.affiliations]
            for author in authors
        ] == [['Institution1'], ['Institution2']]

    def test_should_pre_link_the_authors_before_an_affiliation_and_leave_the_rest_unlinked(
        self, fulltext_models_mock: MockFullTextModels
    ):
        # the second affiliation block follows an affiliation, not an author block
        author_block = LayoutBlock.merge_blocks([
            self._setup_author(
                fulltext_models_mock, LayoutBlock.for_text('John'), LayoutBlock.for_text('Smith')
            ),
            self._setup_author(
                fulltext_models_mock, LayoutBlock.for_text('Maria'), LayoutBlock.for_text('Madison')
            )
        ])
        affiliation_block_1 = self._setup_affiliation(
            fulltext_models_mock, LayoutBlock.for_text('Institution1')
        )
        affiliation_block_2 = self._setup_affiliation(
            fulltext_models_mock, LayoutBlock.for_text('Institution2')
        )
        semantic_document = self._get_semantic_document(
            fulltext_models_mock, [author_block], [affiliation_block_1, affiliation_block_2]
        )
        authors = semantic_document.front.authors
        assert [
            [aff.get_text_by_type(SemanticInstitution) for aff in author.affiliations]
            for author in authors
        ] == [['Institution1'], ['Institution1']]
        tei_document = get_tei_for_semantic_document(semantic_document)
        assert tei_document.get_xpath_text_content_list(
            '//tei:author[tei:note[@type="dummy_author"]]/tei:affiliation/tei:orgName'
        ) == ['Institution2']

    def test_should_deal_affiliations_out_in_sequence_where_guesses_are_linked(
        self, fulltext_models_mock: MockFullTextModels
    ):
        # with another block between the authors and the affiliations, nothing is
        # pre-linked, and without markers or positions the affiliations are dealt
        # out one per author
        author_block = LayoutBlock.merge_blocks([
            self._setup_author(
                fulltext_models_mock, LayoutBlock.for_text('John'), LayoutBlock.for_text('Smith')
            ),
            self._setup_author(
                fulltext_models_mock, LayoutBlock.for_text('Maria'), LayoutBlock.for_text('Madison')
            )
        ])
        title_block = LayoutBlock.for_text('Title')
        fulltext_models_mock.header_model_mock.update_label_by_layout_block(
            title_block, '<title>'
        )
        affiliation_block_1 = self._setup_affiliation(
            fulltext_models_mock, LayoutBlock.for_text('Institution1')
        )
        affiliation_block_2 = self._setup_affiliation(
            fulltext_models_mock, LayoutBlock.for_text('Institution2')
        )
        semantic_document = self._get_semantic_document(
            fulltext_models_mock,
            [author_block, title_block],
            [affiliation_block_1, affiliation_block_2],
            config=FullTextProcessorConfig(front=FrontConfig(link_guessed_affiliations=True))
        )
        authors = semantic_document.front.authors
        assert [
            [aff.get_text_by_type(SemanticInstitution) for aff in author.affiliations]
            for author in authors
        ] == [['Institution1'], ['Institution2']]

    def test_should_leave_affiliations_unlinked_without_markers_or_positions_by_default(
        self, fulltext_models_mock: MockFullTextModels
    ):
        # nothing but their order relates these authors and affiliations
        author_block = LayoutBlock.merge_blocks([
            self._setup_author(
                fulltext_models_mock, LayoutBlock.for_text('John'), LayoutBlock.for_text('Smith')
            ),
            self._setup_author(
                fulltext_models_mock, LayoutBlock.for_text('Maria'), LayoutBlock.for_text('Madison')
            )
        ])
        title_block = LayoutBlock.for_text('Title')
        fulltext_models_mock.header_model_mock.update_label_by_layout_block(
            title_block, '<title>'
        )
        affiliation_block_1 = self._setup_affiliation(
            fulltext_models_mock, LayoutBlock.for_text('Institution1')
        )
        affiliation_block_2 = self._setup_affiliation(
            fulltext_models_mock, LayoutBlock.for_text('Institution2')
        )
        semantic_document = self._get_semantic_document(
            fulltext_models_mock,
            [author_block, title_block],
            [affiliation_block_1, affiliation_block_2]
        )
        authors = semantic_document.front.authors
        assert [
            [aff.get_text_by_type(SemanticInstitution) for aff in author.affiliations]
            for author in authors
        ] == [[], []]
