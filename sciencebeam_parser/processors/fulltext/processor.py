# pylint: disable=too-many-lines
import logging
from typing import (
    Iterable,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union
)

from sciencebeam_parser.models.data import (
    AppFeaturesContext,
    DEFAULT_APP_FEATURES_CONTEXT,
    DocumentFeaturesContext
)
from sciencebeam_parser.models.model import (
    LayoutDocumentLabelResult,
    Model,
    get_layout_document_label_result_with_relabelled_lines,
)
from sciencebeam_parser.cv_models.cv_model import ComputerVisionModel
from sciencebeam_parser.processors.fulltext.attach_affiliations import (
    HeaderCluster,
    attach_affiliations_for_front,
    get_header_clusters,
    remove_repeated_affiliations
)
from sciencebeam_parser.processors.fulltext.models import FullTextModels
from sciencebeam_parser.utils.misc import iter_ids

from sciencebeam_parser.document.semantic_document import (
    SemanticAffiliationAddress,
    SemanticAuthor,
    SemanticAuthorList,
    SemanticCitation,
    SemanticContentWrapper,
    SemanticDocument,
    SemanticEditor,
    SemanticEditorList,
    SemanticFigure,
    SemanticFigureCitation,
    SemanticGraphic,
    SemanticInvalidReference,
    SemanticLabel,
    SemanticMixedContentWrapper,
    SemanticMixedNote,
    SemanticNote,
    SemanticRawAffiliationAddress,
    SemanticRawAuthors,
    SemanticNameList,
    SemanticRawEditors,
    SemanticRawFigure,
    SemanticRawReference,
    SemanticRawReferenceText,
    SemanticRawTable,
    SemanticReference,
    SemanticReferenceList,
    SemanticSection,
    SemanticSectionTypes,
    SemanticTable,
    SemanticTableCitation,
    T_SemanticContentWrapper,
    T_SemanticName,
    T_SemanticRawNameList
)
from sciencebeam_parser.document.tei_document import TeiDocument, get_tei_for_semantic_document
from sciencebeam_parser.document.dehyphenation import get_dehyphenate_block
from sciencebeam_parser.document.layout_document import (
    LayoutBlock,
    LayoutDocument,
    LayoutLink,
    LayoutToken
)
from sciencebeam_parser.document.layout_noise_filter import (
    NOISE_ACTION_RELABEL,
    LayoutNoiseFilterConfig,
    TaggedNoiseBlock,
    get_noise_blocks,
    remove_noise_blocks,
)
from sciencebeam_parser.models.segmentation.model import SegmentationModel
from sciencebeam_parser.models.header.model import HeaderModel
from sciencebeam_parser.models.name.model import NameModel
from sciencebeam_parser.models.name.deduplicate import get_deduplicated_authors
from sciencebeam_parser.models.name.extract import split_name_lists_at_et_al
from sciencebeam_parser.models.affiliation_address.model import AffiliationAddressModel
from sciencebeam_parser.models.fulltext.model import FullTextModel
from sciencebeam_parser.models.figure.model import FigureModel
from sciencebeam_parser.models.table.model import TableModel
from sciencebeam_parser.models.reference_segmenter.model import (
    ReferenceSegmenterModel,
    iter_reference_entity_blocks
)
from sciencebeam_parser.models.citation.model import CitationModel
from sciencebeam_parser.models.citation.extract import (
    FragmentLinkDoi,
    validate_fragment_link_doi
)
from sciencebeam_parser.processors.fulltext.reference_links import (
    give_fragment_link_dois_to_previous_references
)
from sciencebeam_parser.processors.fulltext.reference_callouts import get_reference_callouts
from sciencebeam_parser.processors.fulltext.reference_citations import (
    ReferenceCitationLinker,
    link_reference_citations
)
from sciencebeam_parser.processors.ref_matching import (
    ContentIdMatcher,
    SimpleContentIdMatcher
)
from sciencebeam_parser.processors.document_page_image import (
    iter_pdf_document_page_images
)
from sciencebeam_parser.processors.graphic_matching import (
    BoundingBoxDistanceGraphicMatcher,
    ChainedGraphicMatcher,
    GraphicMatcher,
    GraphicRelatedBlockTextGraphicMatcher,
    OpticalCharacterRecognitionGraphicMatcher
)
from sciencebeam_parser.external.pdfium.renderer import PdfRenderWorkerPool
from sciencebeam_parser.processors.graphic_regions import (
    get_layout_document_with_graphic_regions
)
from sciencebeam_parser.processors.graphic_provider import (
    DocumentGraphicProvider,
    SimpleDocumentGraphicProvider,
    get_graphic_matching_candidate_page_numbers_for_semantic_content_list,
    get_layout_document_with_graphics_replaced_by_graphics,
    get_layout_document_with_text_and_graphics_replaced_by_graphics,
    get_page_numbers_with_mostly_bitmap_graphics,
    get_page_numbers_with_uncommon_page_dimension
)
from sciencebeam_parser.processors.fulltext.config import (
    FullTextProcessorConfig
)


LOGGER = logging.getLogger(__name__)


def _as_name_list(
    name_list_type: Type[SemanticNameList],
    content_list: List[SemanticContentWrapper]
) -> List[SemanticContentWrapper]:
    return [name_list_type(content_list)] if content_list else []


# The segmentation label given to a filtered block under NOISE_ACTION_RELABEL.
# No region the processor asks for uses it, so the block reaches no field.
NOISE_SEGMENTATION_LABEL = '<page>'


class FullTextProcessorDocumentContext(NamedTuple):
    pdf_path: Optional[str] = None
    temp_dir: Optional[str] = None
    render_worker_pool: Optional[PdfRenderWorkerPool] = None


def get_cv_document_graphic_provider(
    cv_model: ComputerVisionModel,
    context: FullTextProcessorDocumentContext,
    page_numbers: Optional[Sequence[int]],
    cv_render_dpi: float
) -> DocumentGraphicProvider:
    from sciencebeam_parser.processors.cv_graphic_provider import (  # noqa pylint: disable=import-outside-toplevel
        ComputerVisionDocumentGraphicProvider
    )
    assert context.pdf_path
    assert context.temp_dir
    assert context.render_worker_pool is not None
    return ComputerVisionDocumentGraphicProvider(
        cv_model,
        iter_pdf_document_page_images(
            pdf_path=context.pdf_path,
            output_dir=context.temp_dir,
            page_numbers=page_numbers,
            dpi=cv_render_dpi,
            pool=context.render_worker_pool
        ),
        temp_dir=context.temp_dir
    )


class FullTextProcessor:
    def __init__(
        self,
        fulltext_models: FullTextModels,
        config: Optional[FullTextProcessorConfig] = None,
        app_features_context: AppFeaturesContext = DEFAULT_APP_FEATURES_CONTEXT
    ) -> None:
        self.fulltext_models = fulltext_models
        self.document_features_context = DocumentFeaturesContext(
            app_features_context=app_features_context
        )
        if not config:
            config = FullTextProcessorConfig()
        validate_fragment_link_doi(
            config.references.fragment_link_doi, config.references.kept_by_any_of
        )
        self.config = config

    @property
    def segmentation_model(self) -> SegmentationModel:
        return self.fulltext_models.segmentation_model

    @property
    def header_model(self) -> HeaderModel:
        return self.fulltext_models.header_model

    @property
    def affiliation_address_model(self) -> AffiliationAddressModel:
        return self.fulltext_models.affiliation_address_model

    @property
    def name_header_model(self) -> NameModel:
        return self.fulltext_models.name_header_model

    @property
    def name_citation_model(self) -> NameModel:
        return self.fulltext_models.name_citation_model

    @property
    def fulltext_model(self) -> FullTextModel:
        return self.fulltext_models.fulltext_model

    @property
    def figure_model(self) -> FigureModel:
        return self.fulltext_models.figure_model

    @property
    def table_model(self) -> TableModel:
        return self.fulltext_models.table_model

    @property
    def reference_segmenter_model(self) -> ReferenceSegmenterModel:
        return self.fulltext_models.reference_segmenter_model

    @property
    def citation_model(self) -> CitationModel:
        return self.fulltext_models.citation_model

    def _get_segmentation_label_result(
        self,
        layout_document: LayoutDocument,
        noise_blocks: Sequence[TaggedNoiseBlock],
        noise_filter_config: LayoutNoiseFilterConfig
    ) -> LayoutDocumentLabelResult:
        if noise_filter_config.action == NOISE_ACTION_RELABEL:
            return get_layout_document_label_result_with_relabelled_lines(
                self.segmentation_model.get_label_layout_document_result(
                    layout_document,
                    document_features_context=self.document_features_context
                ),
                [line for noise_block in noise_blocks for line in noise_block.block.lines],
                NOISE_SEGMENTATION_LABEL
            )
        return self.segmentation_model.get_label_layout_document_result(
            remove_noise_blocks(layout_document, noise_blocks),
            document_features_context=self.document_features_context
        )

    def get_semantic_document_for_layout_document(
        self,
        layout_document: LayoutDocument,
        context: Optional[FullTextProcessorDocumentContext] = None
    ) -> SemanticDocument:
        if context is None:
            context = FullTextProcessorDocumentContext()
        layout_document = self._preprocess_layout_graphics(
            layout_document,
            context=context
        )
        noise_filter_config = self.config.noise_filter
        noise_blocks = get_noise_blocks(layout_document, noise_filter_config)
        segmentation_label_result = self._get_segmentation_label_result(
            layout_document,
            noise_blocks=noise_blocks,
            noise_filter_config=noise_filter_config
        )
        header_layout_document = segmentation_label_result.get_filtered_document_by_label(
            '<header>'
        ).remove_empty_blocks()
        document = SemanticDocument()
        if self.config.extract.front:
            self._process_header_layout_document(
                header_layout_document=header_layout_document,
                semantic_document=document,
                layout_document=layout_document
            )

        reference_lists = self.get_reference_lists(
            segmentation_label_result,
            links=list(layout_document.iter_all_links())
        )
        self._update_sections_using_fulltext_model(
            document,
            segmentation_label_result,
            self._get_document_features_context_for_reference_lists(reference_lists)
        )
        document.back_section.mixed_content.extend(reference_lists)
        if self.config.extract.reference_fields:
            references = list(document.iter_by_type_recursively(SemanticReference))
            self._assign_content_ids(references, iter(iter_ids('b')))
            link_reference_citations(document, ReferenceCitationLinker(
                self._get_semantic_content_text_by_content_id(references, SemanticLabel),
                self._get_semantic_content_text_by_content_id(
                    references, SemanticRawReferenceText
                )
            ))
        if self.config.extract.figure_fields:
            self._extract_figure_fields_from_raw_figures(semantic_document=document)
            figures = list(document.iter_by_type_recursively(SemanticFigure))
            figure_citations = list(document.iter_by_type_recursively(SemanticFigureCitation))
            self._assign_content_ids(figures, iter(iter_ids('fig_')))
            self._assign_target_content_ids(figure_citations, SimpleContentIdMatcher(
                self._get_semantic_content_text_by_content_id(figures, SemanticLabel)
            ))
        if self.config.extract.table_fields:
            self._extract_table_fields_from_raw_tables(semantic_document=document)
            tables = list(document.iter_by_type_recursively(SemanticTable))
            table_citations = list(document.iter_by_type_recursively(SemanticTableCitation))
            self._assign_content_ids(tables, iter(iter_ids('tab_')))
            self._assign_target_content_ids(table_citations, SimpleContentIdMatcher(
                self._get_semantic_content_text_by_content_id(tables, SemanticLabel)
            ))
        for nb in noise_blocks:
            document.body_section.add_content(SemanticNote(
                layout_block=nb.block,
                note_type=nb.note_type
            ))
        if self.config.extract.graphics:
            self._process_graphics(
                document=document,
                layout_document=layout_document,
                context=context
            )
        return document

    def _process_header_layout_document(
        self,
        header_layout_document: LayoutDocument,
        semantic_document: SemanticDocument,
        layout_document: LayoutDocument
    ):
        LOGGER.debug('header_layout_document: %s', header_layout_document)
        if not header_layout_document.pages:
            return
        labeled_layout_tokens = self.header_model.predict_labels_for_layout_document(
            header_layout_document,
            document_features_context=self.document_features_context
        )
        LOGGER.debug('labeled_layout_tokens: %r', labeled_layout_tokens)
        entity_blocks = list(self.header_model.iter_entity_layout_blocks_for_labeled_layout_tokens(
            labeled_layout_tokens
        ))
        header_clusters = get_header_clusters(entity_blocks)
        self.header_model.update_semantic_document_with_entity_blocks(
            semantic_document, entity_blocks,
            select_abstracts=self.config.front.select_abstracts,
            select_titles=self.config.front.select_titles,
            split_titles_by_language=self.config.front.split_titles_by_language,
            join_abstract_continuations=self.config.front.join_abstract_continuations,
            dehyphenate_block=get_dehyphenate_block(layout_document, self.config.front.dehyphenate)
        )
        original_authors_text: Optional[str] = None
        if self.config.extract.front_authors:
            original_authors_text = self._process_raw_authors(semantic_document.front)
        if self.config.extract.front_affiliations:
            self._process_raw_affiliations(semantic_document)
        if original_authors_text is not None and self.config.extract.front_affiliations:
            self._attach_affiliations(
                semantic_document.front, original_authors_text, header_clusters
            )

    def _preprocess_layout_graphics(
        self,
        layout_document: LayoutDocument,
        context: FullTextProcessorDocumentContext
    ) -> LayoutDocument:
        if not self.config.use_cv_model:
            return layout_document
        candidate_page_numbers = sorted(
            set(get_page_numbers_with_uncommon_page_dimension(layout_document))
            - set(get_page_numbers_with_mostly_bitmap_graphics(layout_document))
        )
        LOGGER.debug('candidate_page_numbers: %r', candidate_page_numbers)
        if not candidate_page_numbers:
            return layout_document
        document_graphic_provider = self._get_document_graphic_provider(
            context=context,
            page_numbers=candidate_page_numbers
        )
        semantic_graphics = list(
            document_graphic_provider.iter_semantic_graphic_for_layout_document(
                layout_document,
                extract_graphic_assets=self.config.extract.graphic_assets
            )
        )
        if not semantic_graphics:
            LOGGER.info('no semantic graphics found on pages %r', candidate_page_numbers)
            return layout_document
        if not self.config.replace_text_by_cv_graphic:
            return get_layout_document_with_graphics_replaced_by_graphics(
                layout_document,
                semantic_graphics
            )
        return get_layout_document_with_text_and_graphics_replaced_by_graphics(
            layout_document,
            semantic_graphics
        )

    def _process_graphics(
        self,
        document: SemanticDocument,
        layout_document: LayoutDocument,
        context: FullTextProcessorDocumentContext
    ):
        unmatched_graphics_container = SemanticMixedNote(note_type='unmatched_graphics')
        layout_document = get_layout_document_with_graphic_regions(
            layout_document,
            config=self.config.graphic_regions,
            temp_dir=context.temp_dir,
            require_file=self.config.extract.graphic_assets,
            pdf_path=context.pdf_path,
            render_worker_pool=context.render_worker_pool
        )
        candidate_semantic_content_list = list(
            document.iter_by_types_recursively((SemanticFigure, SemanticTable,))
        )
        self._match_graphic_elements(
            semantic_graphic_list=list(
                self._get_document_graphic_provider(
                    context=context,
                    page_numbers=(
                        get_graphic_matching_candidate_page_numbers_for_semantic_content_list(
                            candidate_semantic_content_list,
                            layout_document=layout_document
                        )
                    )
                ).iter_semantic_graphic_for_layout_document(
                    layout_document,
                    extract_graphic_assets=self.config.extract.graphic_assets
                )
            ),
            candidate_semantic_content_list=candidate_semantic_content_list,
            unmatched_graphics_container=unmatched_graphics_container
        )
        if not unmatched_graphics_container.is_empty():
            LOGGER.debug('unmatched_graphics_container: %r', unmatched_graphics_container)
            document.back_section.add_content(unmatched_graphics_container)
        else:
            LOGGER.debug('no unmatched graphics')

    def _get_document_graphic_provider(
        self,
        context: FullTextProcessorDocumentContext,
        page_numbers: Optional[Sequence[int]]
    ) -> DocumentGraphicProvider:
        if self.config.use_cv_model:
            assert self.fulltext_models.cv_model is not None
            return get_cv_document_graphic_provider(
                cv_model=self.fulltext_models.cv_model,
                context=context,
                page_numbers=page_numbers,
                cv_render_dpi=self.config.cv_render_dpi
            )
        return SimpleDocumentGraphicProvider()

    def _match_graphic_elements(
        self,
        semantic_graphic_list: Sequence[SemanticGraphic],
        candidate_semantic_content_list: Sequence[SemanticContentWrapper],
        unmatched_graphics_container: SemanticMixedContentWrapper
    ):
        _graphic_matchers: List[GraphicMatcher] = [
            GraphicRelatedBlockTextGraphicMatcher(),
            BoundingBoxDistanceGraphicMatcher(
                max_distance=self.config.max_graphic_distance,
                max_enclosed_text_ratio=self.config.max_enclosed_text_ratio
            )
        ]
        if self.config.use_ocr_model:
            assert self.fulltext_models.ocr_model
            _graphic_matchers.append(
                OpticalCharacterRecognitionGraphicMatcher(
                    ocr_model=self.fulltext_models.ocr_model
                )
            )
        graphic_matcher = ChainedGraphicMatcher(_graphic_matchers)
        graphic_match_result = graphic_matcher.get_graphic_matches(
            semantic_graphic_list=semantic_graphic_list,
            candidate_semantic_content_list=candidate_semantic_content_list
        )
        for graphic_match in graphic_match_result.graphic_matches:
            if isinstance(graphic_match.candidate_semantic_content,  SemanticMixedContentWrapper):
                graphic_match.candidate_semantic_content.add_content(
                    graphic_match.semantic_graphic
                )
        LOGGER.info('unmatched_graphics: %r', graphic_match_result.unmatched_graphics)
        for unmatched_graphic in graphic_match_result.unmatched_graphics:
            unmatched_graphics_container.add_content(unmatched_graphic)

    def _assign_content_ids(
        self,
        semantic_content_iterable: Iterable[SemanticMixedContentWrapper],
        content_id_iterator: Iterator[str]
    ):
        for semantic_content in semantic_content_iterable:
            semantic_content.content_id = next(content_id_iterator)

    def _get_semantic_content_text_by_content_id(
        self,
        semantic_content_iterable: Iterable[SemanticMixedContentWrapper],
        type_: Type[SemanticContentWrapper]
    ) -> Mapping[str, str]:
        d = {}
        for semantic_content in semantic_content_iterable:
            if not semantic_content.content_id:
                continue
            text = semantic_content.get_text_by_type(type_)
            if not text:
                continue
            d[semantic_content.content_id] = text
        return d

    def _assign_target_content_ids(
        self,
        semantic_content_iterable: Iterable[SemanticCitation],
        content_id_matcher: ContentIdMatcher
    ):
        for citation in semantic_content_iterable:
            content_id = content_id_matcher.get_id_by_text(citation.get_text())
            if content_id:
                citation.target_content_ids = [content_id]

    def _process_raw_authors(
        self,
        semantic_parent: SemanticMixedContentWrapper
    ) -> str:
        """Replaces the raw author blocks by the parsed authors and returns the text
        of the blocks, tab separated as GROBID keeps it for attaching affiliations."""
        result_content: List[SemanticContentWrapper] = []
        raw_authors: List[SemanticRawAuthors] = []
        for semantic_content in semantic_parent:
            if isinstance(semantic_content, SemanticRawAuthors):
                raw_authors.append(semantic_content)
                continue
            result_content.append(semantic_content)
        if raw_authors:
            if self.config.front.merge_author_blocks:
                raw_authors_layout_documents = [
                    LayoutDocument.for_blocks([
                        block
                        for raw_author in raw_authors
                        for block in raw_author.iter_blocks()
                    ])
                ]
            else:
                raw_authors_layout_documents = [
                    LayoutDocument.for_blocks(list(raw_author.iter_blocks()))
                    for raw_author in raw_authors
                ]
            labeled_layout_tokens_list = self.name_header_model.predict_labels_for_layout_documents(
                raw_authors_layout_documents,
                document_features_context=self.document_features_context
            )
            LOGGER.debug('labeled_layout_tokens_list (author): %r', labeled_layout_tokens_list)
            parsed_per_block = [
                list(self.name_header_model.iter_semantic_content_for_labeled_layout_tokens(llt))
                for llt in labeled_layout_tokens_list
            ]
            parsed_authors = [
                semantic_content
                for parsed in parsed_per_block
                for semantic_content in parsed
            ]
            if self.config.front.deduplicate_authors:
                parsed_authors = get_deduplicated_authors(
                    parsed_authors,
                    allow_abbreviated_names=(
                        self.config.front.deduplicate_authors_by_initials
                    )
                )
            result_content.extend(parsed_authors)
        semantic_parent.mixed_content = result_content
        return '\t'.join(raw_author.get_text() for raw_author in raw_authors)

    def _attach_affiliations(
        self,
        semantic_front: SemanticMixedContentWrapper,
        original_authors_text: str,
        header_clusters: Sequence[HeaderCluster]
    ):
        authors = list(semantic_front.iter_by_type(SemanticAuthor))
        affiliations = list(semantic_front.iter_by_type(SemanticAffiliationAddress))
        attach_affiliations_for_front(
            authors,
            affiliations,
            original_authors_text=original_authors_text,
            header_clusters=header_clusters,
            link_guesses=self.config.front.link_guessed_affiliations
        )
        repeated = remove_repeated_affiliations(authors, affiliations)
        semantic_front.mixed_content = [
            semantic_content for semantic_content in semantic_front.mixed_content
            if not any(semantic_content is affiliation for affiliation in repeated)
        ]
        LOGGER.debug(
            'attached affiliations: %r',
            [[aff.content_id for aff in author.affiliations] for author in authors]
        )

    def _process_raw_affiliations(self, semantic_document: SemanticDocument):
        result_content: List[SemanticContentWrapper] = []
        raw_aff_address_list: List[SemanticRawAffiliationAddress] = []
        for semantic_content in semantic_document.front:
            if isinstance(semantic_content, SemanticRawAffiliationAddress):
                raw_aff_address_list.append(semantic_content)
                continue
            result_content.append(semantic_content)
        if raw_aff_address_list:
            raw_aff_layout_documents = [
                LayoutDocument.for_blocks(list(raw_aff_or_address.iter_blocks()))
                for raw_aff_or_address in raw_aff_address_list
            ]
            labeled_layout_tokens_list = (
                self.affiliation_address_model
                .predict_labels_for_layout_documents(
                    raw_aff_layout_documents,
                    document_features_context=self.document_features_context
                )
            )
            LOGGER.debug('labeled_layout_tokens_list (aff): %r', labeled_layout_tokens_list)
            aff_iterable = (
                aff
                for labeled_layout_tokens in labeled_layout_tokens_list
                for aff in (
                    self.affiliation_address_model
                    .iter_semantic_content_for_labeled_layout_tokens(labeled_layout_tokens)
                )
            )
            for aff in aff_iterable:
                result_content.append(aff)
        semantic_document.front.mixed_content = result_content
        self._assign_content_ids(
            semantic_document.front.iter_by_type(SemanticAffiliationAddress),
            iter(iter_ids('aff'))
        )

    def _update_sections_using_fulltext_model(
        self,
        document: SemanticDocument,
        segmentation_label_result: LayoutDocumentLabelResult,
        document_features_context: DocumentFeaturesContext
    ):
        if self.config.extract.body_sections:
            self._update_semantic_section_using_segmentation_result_and_fulltext_model(
                document.body_section,
                segmentation_label_result,
                '<body>',
                SemanticSectionTypes.OTHER,
                document_features_context=document_features_context
            )
        if self.config.extract.acknowledgements:
            self._update_semantic_section_using_segmentation_result_and_fulltext_model(
                document.back_section,
                segmentation_label_result,
                '<acknowledgement>',
                SemanticSectionTypes.ACKNOWLEDGEMENT,
                document_features_context=document_features_context
            )
        if self.config.extract.back_sections:
            self._update_semantic_section_using_segmentation_result_and_fulltext_model(
                document.back_section,
                segmentation_label_result,
                '<annex>',
                SemanticSectionTypes.OTHER,
                document_features_context=document_features_context
            )

    def _get_document_features_context_for_reference_lists(
        self,
        reference_lists: Sequence[SemanticReferenceList]
    ) -> DocumentFeaturesContext:
        return self.document_features_context._replace(
            reference_callouts=get_reference_callouts([
                reference
                for reference_list in reference_lists
                for reference in reference_list.iter_by_type(SemanticReference)
            ])
        )

    def get_reference_lists(
        self,
        segmentation_label_result: LayoutDocumentLabelResult,
        links: Sequence[LayoutLink] = ()
    ) -> List[SemanticReferenceList]:
        """The references with their fields and names, as far as the config extracts them."""
        if not self.config.extract.references:
            return []
        reference_list = self._extract_raw_references_from_segmentation(segmentation_label_result)
        if reference_list is None:
            return []
        reference_lists = [reference_list]
        if self.config.extract.reference_fields:
            self._extract_reference_fields_from_raw_references(reference_lists, links=links)
            if self.config.extract.reference_authors or self.config.extract.reference_editors:
                self._extract_reference_name_lists_from_raw_references(reference_lists)
        return reference_lists

    def _extract_raw_references_from_segmentation(
        self,
        segmentation_label_result: LayoutDocumentLabelResult
    ) -> Optional[SemanticReferenceList]:
        references_layout_document = segmentation_label_result.get_filtered_document_by_label(
            '<references>'
        ).remove_empty_blocks()
        LOGGER.debug('references_layout_document: %s', references_layout_document)
        if not references_layout_document:
            return None
        labeled_layout_tokens = self.reference_segmenter_model.predict_labels_for_layout_document(
            references_layout_document,
            document_features_context=self.document_features_context
        )
        LOGGER.debug('labeled_layout_tokens: %r', labeled_layout_tokens)
        semantic_content_iterable = (
            self.reference_segmenter_model
            .iter_semantic_content_for_entity_blocks(iter_reference_entity_blocks(
                labeled_layout_tokens,
                keep_other_text_in_references=self.config.references.keep_other_text
            ))
        )
        return SemanticReferenceList(list(semantic_content_iterable))

    def _parse_semantic_references(
        self,
        semantic_raw_references: List[SemanticRawReference],
        links: Sequence[LayoutLink] = ()
    ) -> List[Union[SemanticReference, SemanticInvalidReference]]:
        layout_documents = [
            self.citation_model.get_layout_document_for_raw_reference(semantic_raw_reference)
            for semantic_raw_reference in semantic_raw_references
        ]
        labeled_layout_tokens_list = (
            self.citation_model
            .predict_labels_for_layout_documents(
                layout_documents,
                document_features_context=self.document_features_context
            )
        )
        LOGGER.debug('labeled_layout_tokens_list: %r', labeled_layout_tokens_list)
        refs: List[Union[SemanticReference, SemanticInvalidReference]] = []
        for labeled_layout_tokens, semantic_raw_reference in zip(
            labeled_layout_tokens_list, semantic_raw_references
        ):
            semantic_content_iterable = (
                self.citation_model
                .iter_semantic_content_for_labeled_layout_tokens(
                    labeled_layout_tokens,
                    semantic_raw_reference=semantic_raw_reference,
                    reference_kept_by_any_of=self.config.references.kept_by_any_of,
                    links=links,
                    fragment_link_doi=self.config.references.fragment_link_doi,
                    select_titles=self.config.references.select_titles,
                    select_dois=self.config.references.select_dois
                )
            )
            ref: Optional[Union[SemanticReference, SemanticInvalidReference]] = None
            for semantic_content in semantic_content_iterable:
                if isinstance(semantic_content, (SemanticReference, SemanticInvalidReference)):
                    ref = semantic_content
            if ref is None:
                raise AssertionError('no semantic reference extracted')
            refs.append(ref)
        return refs

    def _extract_reference_fields_from_raw_references(
        self,
        reference_lists: Sequence[SemanticReferenceList],
        links: Sequence[LayoutLink] = ()
    ):
        semantic_raw_references = [
            raw_reference
            for reference_list in reference_lists
            for raw_reference in reference_list.iter_by_type(SemanticRawReference)
        ]
        semantic_references = self._parse_semantic_references(
            semantic_raw_references,
            links=links
        )
        LOGGER.debug('semantic_references: %r', semantic_references)
        semantic_reference_by_semantic_raw_reference_id = {
            id(semantic_raw_reference): semantic_reference
            for semantic_raw_reference, semantic_reference in zip(
                semantic_raw_references, semantic_references
            )
        }
        LOGGER.debug(
            'semantic_reference_by_semantic_raw_reference_id keys: %s',
            semantic_reference_by_semantic_raw_reference_id.keys()
        )
        for reference_list in reference_lists:
            if self.config.references.fragment_link_doi != FragmentLinkDoi.OWN_REFERENCE:
                give_fragment_link_dois_to_previous_references(
                    [
                        (semantic_content, semantic_reference_by_semantic_raw_reference_id[
                            id(semantic_content)
                        ])
                        if isinstance(semantic_content, SemanticRawReference)
                        else semantic_content
                        for semantic_content in reference_list
                    ],
                    links
                )
            updated_content: List[SemanticContentWrapper] = []
            for semantic_content in reference_list:
                if isinstance(semantic_content, SemanticRawReference):
                    semantic_reference = semantic_reference_by_semantic_raw_reference_id[
                        id(semantic_content)
                    ]
                    updated_content.append(semantic_reference)
                    continue
                updated_content.append(semantic_content)
            reference_list.mixed_content = updated_content

    def _iter_parse_semantic_name_lists(
        self,
        semantic_raw_name_lists_by_reference: Sequence[Sequence[T_SemanticRawNameList]],
        name_type: Type[T_SemanticName]
    ) -> Iterable[Tuple[T_SemanticRawNameList, List[SemanticContentWrapper]]]:
        semantic_raw_name_lists: List[T_SemanticRawNameList] = []
        name_tokens_list: List[List[LayoutToken]] = []
        other_tokens_list: List[List[LayoutToken]] = []
        for reference_raw_name_lists in semantic_raw_name_lists_by_reference:
            split_token_lists = split_name_lists_at_et_al([
                list(semantic_raw_name_list.merged_block.iter_all_tokens())
                for semantic_raw_name_list in reference_raw_name_lists
            ])
            for semantic_raw_name_list, (name_tokens, other_tokens) in zip(
                reference_raw_name_lists, split_token_lists
            ):
                semantic_raw_name_lists.append(semantic_raw_name_list)
                name_tokens_list.append(name_tokens)
                other_tokens_list.append(other_tokens)
        labeled_layout_tokens_list = list(
            self.name_citation_model
            .predict_labels_for_layout_documents(
                [
                    LayoutDocument.for_blocks([LayoutBlock.for_tokens(name_tokens)])
                    for name_tokens in name_tokens_list
                    if name_tokens
                ],
                document_features_context=self.document_features_context
            )
        )
        labeled_index = 0
        for semantic_raw_name_list, name_tokens, other_tokens in zip(
            semantic_raw_name_lists, name_tokens_list, other_tokens_list
        ):
            content_list: List[SemanticContentWrapper] = []
            if name_tokens:
                content_list.extend(
                    self.name_citation_model
                    .iter_semantic_content_for_labeled_layout_tokens(
                        labeled_layout_tokens_list[labeled_index],
                        name_type=name_type
                    )
                )
                labeled_index += 1
            if other_tokens:
                content_list.append(SemanticNote(
                    layout_block=LayoutBlock.for_tokens(other_tokens),
                    note_type='O'
                ))
            yield semantic_raw_name_list, content_list

    def _extract_reference_name_lists_from_raw_references(
        self,
        reference_lists: Sequence[SemanticReferenceList]
    ):
        ref_list = [
            ref
            for reference_list in reference_lists
            for ref in reference_list.iter_by_type(SemanticReference)
        ]
        if self.config.extract.reference_authors:
            raw_authors_by_reference = [
                list(ref.iter_by_type(SemanticRawAuthors))
                for ref in ref_list
            ]
        else:
            raw_authors_by_reference = []
        if self.config.extract.reference_editors:
            raw_editors_by_reference = [
                list(ref.iter_by_type(SemanticRawEditors))
                for ref in ref_list
            ]
        else:
            raw_editors_by_reference = []
        content_list_by_raw_author_id = {
            id(raw_author): content_list
            for raw_author, content_list in (
                self._iter_parse_semantic_name_lists(
                    raw_authors_by_reference, name_type=SemanticAuthor
                )
            )
        }
        content_list_by_raw_editor_id = {
            id(raw_author): content_list
            for raw_author, content_list in (
                self._iter_parse_semantic_name_lists(
                    raw_editors_by_reference, name_type=SemanticEditor
                )
            )
        }
        LOGGER.debug(
            'content_list_by_raw_author_id keys: %s',
            content_list_by_raw_author_id.keys()
        )
        LOGGER.debug(
            'content_list_by_raw_editor_id keys: %s',
            content_list_by_raw_editor_id.keys()
        )
        for reference_list in reference_lists:
            for semantic_content in reference_list:
                if isinstance(semantic_content, SemanticReference):
                    if self.config.extract.reference_authors:
                        semantic_content.flat_map_inplace_by_type(
                            SemanticRawAuthors,
                            lambda raw_author: _as_name_list(
                                SemanticAuthorList,
                                content_list_by_raw_author_id[id(raw_author)]
                            )
                        )
                    if self.config.extract.reference_editors:
                        semantic_content.flat_map_inplace_by_type(
                            SemanticRawEditors,
                            lambda raw_editor: _as_name_list(
                                SemanticEditorList,
                                content_list_by_raw_editor_id[id(raw_editor)]
                            )
                        )

    def _iter_parse_semantic_content_lists(
        self,
        semantic_raw_content_lists: Sequence[T_SemanticContentWrapper],
        model: Model
    ) -> Iterable[Tuple[T_SemanticContentWrapper, List[SemanticContentWrapper]]]:
        layout_documents = [
            LayoutDocument.for_blocks([semantic_raw_name_list.merged_block])
            for semantic_raw_name_list in semantic_raw_content_lists
        ]
        labeled_layout_tokens_list = (
            model
            .predict_labels_for_layout_documents(
                layout_documents,
                document_features_context=self.document_features_context
            )
        )
        LOGGER.debug('labeled_layout_tokens_list: %r', labeled_layout_tokens_list)
        for labeled_layout_tokens, semantic_raw_name_list in zip(
            labeled_layout_tokens_list, semantic_raw_content_lists
        ):
            semantic_content_iterable = (
                model
                .iter_semantic_content_for_labeled_layout_tokens(
                    labeled_layout_tokens
                )
            )
            yield semantic_raw_name_list, list(semantic_content_iterable)

    def _extract_semantic_content_from_raw_content(
        self,
        semantic_document: SemanticDocument,
        semantic_type: Type[T_SemanticContentWrapper],
        model: Model
    ):
        parents = [
            parent
            for root in [
                semantic_document.body_section,
                semantic_document.back_section
            ]
            for parent in root.iter_parent_by_semantic_type_recursively(
                semantic_type
            )
        ]
        raw_content_lists = [
            raw_content
            for parent in parents
            for raw_content in parent.iter_by_type(semantic_type)
        ]
        content_list_by_raw_content_id = {
            id(raw_content): content_list
            for raw_content, content_list in (
                self._iter_parse_semantic_content_lists(
                    raw_content_lists,
                    model
                )
            )
        }
        LOGGER.debug(
            'content_list_by_raw_content_id keys: %s',
            content_list_by_raw_content_id.keys()
        )
        for parent in parents:
            parent.flat_map_inplace_by_type(
                semantic_type,
                lambda raw_content: content_list_by_raw_content_id[
                    id(raw_content)
                ]
            )

    def _extract_figure_fields_from_raw_figures(
        self,
        semantic_document: SemanticDocument
    ):
        self._extract_semantic_content_from_raw_content(
            semantic_document,
            SemanticRawFigure,
            self.figure_model
        )

    def _extract_table_fields_from_raw_tables(
        self,
        semantic_document: SemanticDocument
    ):
        self._extract_semantic_content_from_raw_content(
            semantic_document,
            SemanticRawTable,
            self.table_model
        )

    def _update_semantic_section_using_segmentation_result_and_fulltext_model(
        self,
        semantic_section: SemanticSection,
        segmentation_label_result: LayoutDocumentLabelResult,
        segmentation_tag: str,
        section_type: str,
        document_features_context: DocumentFeaturesContext
    ):
        layout_document = segmentation_label_result.get_filtered_document_by_label(
            segmentation_tag
        ).remove_empty_blocks()
        self._update_semantic_section_using_layout_document_and_fulltext_model(
            semantic_section,
            layout_document,
            section_name=segmentation_tag,
            section_type=section_type,
            document_features_context=document_features_context
        )

    def _update_semantic_section_using_layout_document_and_fulltext_model(
        self,
        semantic_section: SemanticSection,
        layout_document: LayoutDocument,
        section_name: str,
        section_type: str,
        document_features_context: DocumentFeaturesContext
    ):
        LOGGER.debug('layout_document (%r): %s', section_name, layout_document)
        if not layout_document.pages:
            return
        labeled_layout_tokens = self.fulltext_model.predict_labels_for_layout_document(
            layout_document,
            document_features_context=document_features_context
        )
        LOGGER.debug('labeled_layout_tokens (%r): %r', section_name, labeled_layout_tokens)
        entity_blocks = self.fulltext_model.iter_entity_layout_blocks_for_labeled_layout_tokens(
            labeled_layout_tokens
        )
        self.fulltext_model.update_section_with_entity_blocks(
            semantic_section,
            entity_blocks,
            section_type=section_type
        )

    def get_tei_document_for_layout_document(
        self,
        layout_document: LayoutDocument
    ) -> TeiDocument:
        return get_tei_for_semantic_document(
            self.get_semantic_document_for_layout_document(
                layout_document
            )
        )
