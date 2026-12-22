# pylint: disable=too-many-lines
from abc import ABC, abstractmethod
import argparse
from itertools import groupby
import logging
import os
import multiprocessing
import re
import time

from dataclasses import dataclass, field
from typing import (
    Callable,
    Dict,
    FrozenSet,
    AbstractSet,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union
)

from lxml import etree

from sciencebeam_trainer_delft.utils.io import (
    auto_download_input_file
)

from sciencebeam_parser.utils.io import glob, makedirs, write_bytes, write_text

from sciencebeam_parser.document.layout_document import LayoutBlock, LayoutDocument, LayoutLine
from sciencebeam_parser.document.semantic_document import (
    SemanticMixedContentWrapper,
    SemanticRawAffiliationAddress,
    SemanticRawAuthors,
    SemanticRawFigure,
    SemanticRawReference,
    SemanticRawReferenceText,
    SemanticRawTable
)
from sciencebeam_parser.models.data import (
    DocumentFeaturesContext,
    LabeledLayoutModelData,
    LayoutModelData
)
from sciencebeam_parser.models.model import (
    LabeledLayoutToken,
    LayoutDocumentLabelResult,
    LayoutModelLabel,
    Model,
    iter_data_lines_for_model_data_iterables,
    iter_labeled_layout_token_for_layout_model_label
)
from sciencebeam_parser.models.citation.extract import PAGE_RANGE_SEPARATOR_PATTERN
from sciencebeam_parser.models.citation.labels import IDENTIFIER_LABEL
from sciencebeam_parser.models.training_data import (
    AbstractTeiTrainingDataGenerator,
    TeiTrainingDataGenerator
)
from sciencebeam_parser.processors.fulltext.config import FullTextProcessorConfig
from sciencebeam_parser.processors.fulltext.models import FullTextModels
from sciencebeam_parser.processors.fulltext.processor import FullTextProcessor
from sciencebeam_parser.config.config import AppConfig
from sciencebeam_parser.training.generation_profile import (
    DEFAULT_GENERATION_PROFILE,
    get_generation_config,
    get_generation_model_config
)
from sciencebeam_parser.app.parser import ScienceBeamParser
from sciencebeam_parser.utils.media_types import MediaTypes
from sciencebeam_parser.training.jats.aligner import extend_partial_reference_matches
from sciencebeam_parser.training.jats.annotated_document import JatsAnnotatedLayoutDocument
from sciencebeam_parser.training.jats.field_vocab import (
    AFF_LABEL_BY_SUB_FIELD,
    CITATION_LABEL_BY_SUB_FIELD,
    FULLTEXT_LABEL_BY_FIELD,
    HEADER_LABEL_BY_FIELD,
    JatsFieldNames,
    JatsSubFieldNames,
)
from sciencebeam_parser.training.jats.field_extractor import (
    JatsFieldExtractor,
    iter_reference_sub_field_names,
    iter_reference_sub_field_texts,
    iter_reference_surnames
)
from sciencebeam_parser.training.quality.confidence import (
    ReferenceConfidence,
    get_reference_confidences
)
from sciencebeam_parser.training.quality.counting import (
    ENTITY_ELEMENT_NAME_BY_MODEL,
    count_citation_labels,
    count_citation_numbers,
    count_references_with_numbers_apart,
    count_field_instances,
    count_entity_elements,
    count_segmentation_lines
)
from sciencebeam_parser.utils.xml_writer import TracedItem
from sciencebeam_parser.training.spans.record import (
    check_spans_against_tei,
    format_spans_record,
    get_labelled_content_hash,
    get_model_labels,
    iter_labelled_spans,
    iter_tei_line_texts
)
from sciencebeam_parser.training.quality.record import (
    DocumentQualityRecord,
    DocumentStatus,
    JatsQualityRecord,
    JatsStatus,
    ModelQualityRecord,
    QualityRecordWriter,
    get_failed_document_quality_record
)
from sciencebeam_parser.training.jats.aligner import LayoutDocumentJatsAligner
from sciencebeam_parser.training.jats.segmentation import SegmentationLabelDeriver


LOGGER = logging.getLogger(__name__)


@dataclass
class ModelResultCache:
    model_data_lists_by_key_map: Dict[
        str, Sequence[Sequence[LabeledLayoutModelData]]
    ] = field(default_factory=dict)
    fulltext_document_features_context: Optional[DocumentFeaturesContext] = None


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        'ScienceBeam Parser: Generate Training Data'
    )
    parser.add_argument(
        '--source-path',
        type=str,
        nargs='+',
        required=True,
        help=(
            'Source documents, as file patterns or paths. More than one is how a'
            ' caller names the documents it selected rather than everything a'
            ' directory happens to hold.'
        )
    )
    parser.add_argument(
        '--output-path',
        type=str,
        required=True
    )
    parser.add_argument(
        '--limit',
        type=int,
        required=False
    )
    parser.add_argument(
        '--use-model',
        action='store_true',
        help='Use configured models to pre-annotate training data'
    )
    parser.add_argument(
        '--use-directory-structure',
        action='store_true',
        help='Output training data to a directory structure'
    )
    parser.add_argument(
        '--gzip',
        action='store_true',
        help='Enable gzip compression for output files (with .gz suffix)'
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug logging'
    )
    parser.add_argument(
        '--source-xml-path',
        type=str,
        required=False,
        help='Glob pattern to JATS XML files; matched to PDFs by filename stem'
    )
    parser.add_argument(
        '--required-fields',
        type=str,
        nargs='*',
        default=[],
        help='JATS field names that must be present AND aligned; skip document if any are missing'
    )
    parser.add_argument(
        '--require-matching-fields',
        type=str,
        nargs='*',
        default=[],
        help='JATS field names that must align if present in JATS XML'
    )
    parser.add_argument(
        '--num-workers',
        type=int,
        default=1,
        help='Number of parallel worker processes (default: 1)'
    )
    parser.add_argument(
        '--document-timeout',
        type=int,
        default=0,
        metavar='SECONDS',
        help=(
            'Per-document time limit in seconds (0 = no limit). '
            'Documents that exceed this limit are skipped with a warning. '
            'Single-worker mode uses SIGALRM; multi-worker mode uses future timeout.'
        )
    )
    parser.add_argument(
        '--profile',
        type=str,
        default=None,
        metavar='PROFILE',
        help=(
            'Resolve this configuration profile before generating, as the parser'
            f' resolves it at serving (default: {DEFAULT_GENERATION_PROFILE}, not the'
            ' profile the service serves).'
        )
    )
    parser.add_argument(
        '--reference-link-texts',
        type=str,
        nargs='+',
        default=[],
        metavar='TEXT',
        help=(
            'Link anchors the corpus sets after its references; a citation reference'
            ' counts them as neither labelled nor unlabelled text.'
        )
    )
    parser.add_argument(
        '--models',
        type=str,
        nargs='+',
        default=None,
        metavar='MODEL',
        help=(
            'Models to generate training data for. '
            'If omitted, all models are generated. '
            'Valid names: segmentation, header, affiliation-address, name-header, '
            'fulltext, figure, table, reference-segmenter, citation, name-citation.'
        )
    )
    return parser.parse_args(argv)


def get_labeled_model_data_list_list(
    model_data_list_list: Sequence[Sequence[LayoutModelData]],
    model: Model
) -> Sequence[Sequence[LabeledLayoutModelData]]:
    return list(
        model.iter_labeled_model_data_list_for_model_data_list_iterable(
            model_data_list_list
        )
    )


def get_labeled_model_data_list(
    model_data_list: Sequence[LayoutModelData],
    model: Model
) -> Sequence[LabeledLayoutModelData]:
    return get_labeled_model_data_list_list(
        [model_data_list],
        model=model
    )[0]


def get_labeled_model_data_list_for_layout_document(
    layout_document: LayoutDocument,
    model: Model,
    document_features_context: DocumentFeaturesContext
) -> Sequence[LabeledLayoutModelData]:
    data_generator = model.get_data_generator(
        document_features_context=document_features_context
    )
    model_data_list: Sequence[LayoutModelData] = list(
        data_generator.iter_model_data_for_layout_document(layout_document)
    )
    return get_labeled_model_data_list(
        model_data_list,
        model=model
    )


def get_layout_model_label_for_labeled_model_data(
    labeled_model_data: LabeledLayoutModelData
) -> LayoutModelLabel:
    return LayoutModelLabel(
        label=labeled_model_data.label or '',
        label_token_text=labeled_model_data.label_token_text,
        layout_line=labeled_model_data.layout_line,
        layout_token=labeled_model_data.layout_token
    )


def iter_layout_model_label_for_labeled_model_data_list(
    labeled_model_data_iterable: Iterable[LabeledLayoutModelData],
) -> Iterable[LayoutModelLabel]:
    return (
        get_layout_model_label_for_labeled_model_data(labeled_model_data)
        for labeled_model_data in labeled_model_data_iterable
    )


def get_layout_document_label_result_for_labeled_model_data_list(
    labeled_model_data_iterable: Iterable[LabeledLayoutModelData],
    layout_document: LayoutDocument
) -> LayoutDocumentLabelResult:
    return LayoutDocumentLabelResult(
        layout_document=layout_document,
        layout_model_label_iterable=iter_layout_model_label_for_labeled_model_data_list(
            labeled_model_data_iterable
        )
    )


class TrainingDataDocumentContext(NamedTuple):
    output_path: str
    source_filename: str
    document_features_context: DocumentFeaturesContext
    fulltext_models: FullTextModels
    use_model: bool
    use_directory_structure: bool
    model_result_cache: ModelResultCache
    gzip_enabled: bool
    fulltext_processor_config: FullTextProcessorConfig = FullTextProcessorConfig()
    jats_annotated_document: Optional[JatsAnnotatedLayoutDocument] = None
    jats_segmentation_labels: Optional[Dict[int, str]] = None
    jats_reference_sub_field_names: Sequence[FrozenSet[str]] = ()
    jats_reference_sub_field_texts: Sequence[Mapping[str, str]] = ()
    jats_reference_surnames: Sequence[Sequence[str]] = ()
    jats_declared_field_counts: Optional[Mapping[str, int]] = None
    reference_link_texts: Sequence[str] = ()

    @property
    def source_name(self) -> str:
        source_basename = os.path.basename(self.source_filename)
        return os.path.splitext(source_basename)[0]


def iter_unlabeled_model_data_list_for_model_and_layout_documents(
    model: Model,
    model_layout_documents: Sequence[LayoutDocument],
    document_context: TrainingDataDocumentContext
) -> Iterable[Sequence[LayoutModelData]]:
    if not model_layout_documents:
        return []
    data_generator = model.get_data_generator(
        document_features_context=document_context.document_features_context
    )
    return [
        list(
            data_generator.iter_model_data_for_layout_document(model_layout_document)
        )
        for model_layout_document in model_layout_documents
    ]


def iter_labeled_model_data_list_for_model_and_layout_documents(
    model: Model,
    model_layout_documents: Sequence[LayoutDocument],
    document_context: TrainingDataDocumentContext
) -> Iterable[Sequence[LabeledLayoutModelData]]:
    if not model_layout_documents:
        return []
    cache_key = f'{type(model).__name__}_{id(model)}'
    LOGGER.debug('cache_key: %r', cache_key)
    model_data_lists = document_context.model_result_cache.model_data_lists_by_key_map.get(
        cache_key
    )
    if model_data_lists is not None:
        return model_data_lists
    unlabeled_model_data_lists = list(
        iter_unlabeled_model_data_list_for_model_and_layout_documents(
            model=model,
            model_layout_documents=model_layout_documents,
            document_context=document_context
        )
    )
    model_data_lists = get_labeled_model_data_list_list(
        unlabeled_model_data_lists,
        model=model
    )
    document_context.model_result_cache.model_data_lists_by_key_map[cache_key] = (
        model_data_lists
    )
    return model_data_lists


def iter_model_data_list_for_model_and_layout_documents(
    model: Model,
    model_layout_documents: Sequence[LayoutDocument],
    document_context: TrainingDataDocumentContext
) -> Iterable[Sequence[LayoutModelData]]:
    if not document_context.use_model:
        return iter_unlabeled_model_data_list_for_model_and_layout_documents(
            model=model,
            model_layout_documents=model_layout_documents,
            document_context=document_context
        )
    return iter_labeled_model_data_list_for_model_and_layout_documents(
        model=model,
        model_layout_documents=model_layout_documents,
        document_context=document_context
    )


def get_labeled_layout_tokens_list_for_model_and_layout_documents(
    model: Model,
    layout_documents: Sequence[LayoutDocument],
    document_context: TrainingDataDocumentContext
) -> Sequence[Sequence[LabeledLayoutToken]]:
    model_data_lists = list(
        iter_labeled_model_data_list_for_model_and_layout_documents(
            model=model,
            model_layout_documents=layout_documents,
            document_context=document_context
        )
    )
    assert len(model_data_lists) == len(layout_documents)
    return [
        list(iter_labeled_layout_token_for_layout_model_label(
            iter_layout_model_label_for_labeled_model_data_list(
                model_data_list
            )
        ))
        for model_data_list in model_data_lists
    ]


def get_labeled_layout_tokens_for_model_and_layout_document(
    model: Model,
    layout_document: LayoutDocument,
    document_context: TrainingDataDocumentContext
) -> Sequence[LabeledLayoutToken]:
    labeled_layout_tokens_list = get_labeled_layout_tokens_list_for_model_and_layout_documents(
        model,
        [layout_document],
        document_context
    )
    assert len(labeled_layout_tokens_list) == 1
    return labeled_layout_tokens_list[0]


def _get_jats_segmentation_label_result(
    layout_document: LayoutDocument,
    jats_segmentation_labels: Dict[int, str],
) -> LayoutDocumentLabelResult:
    """Build a LayoutDocumentLabelResult from JATS-derived per-line segmentation labels."""
    layout_model_labels = [
        LayoutModelLabel(
            label=jats_segmentation_labels.get(id(line), '<body>'),
            label_token_text=line.text,
            layout_line=line,
            layout_token=None,
        )
        for block in layout_document.iter_all_blocks()
        for line in block.lines
    ]
    return LayoutDocumentLabelResult(
        layout_document=layout_document,
        layout_model_label_iterable=layout_model_labels,
    )


def get_segmentation_label_result(
    layout_document: LayoutDocument,
    document_context: TrainingDataDocumentContext
) -> LayoutDocumentLabelResult:
    if document_context.jats_segmentation_labels is not None:
        return _get_jats_segmentation_label_result(
            layout_document=layout_document,
            jats_segmentation_labels=document_context.jats_segmentation_labels,
        )
    segmentation_label_model_data_lists = list(
        iter_labeled_model_data_list_for_model_and_layout_documents(
            model=document_context.fulltext_models.segmentation_model,
            model_layout_documents=[layout_document],
            document_context=document_context
        )
    )
    assert len(segmentation_label_model_data_lists) == 1
    LOGGER.debug('segmentation_label_model_data_lists: %r', segmentation_label_model_data_lists)
    return get_layout_document_label_result_for_labeled_model_data_list(
        labeled_model_data_iterable=segmentation_label_model_data_lists[0],
        layout_document=layout_document
    )


def get_fulltext_document_context(
    layout_document: LayoutDocument,
    document_context: TrainingDataDocumentContext
) -> TrainingDataDocumentContext:
    """The document context with the callouts the document's references know."""
    cache = document_context.model_result_cache
    if cache.fulltext_document_features_context is None:
        fulltext_processor = FullTextProcessor(
            document_context.fulltext_models,
            document_context.fulltext_processor_config,
            app_features_context=document_context.document_features_context.app_features_context
        )
        reference_lists = fulltext_processor.get_reference_lists(
            get_segmentation_label_result(layout_document, document_context=document_context),
            links=list(layout_document.iter_all_links())
        )
        cache.fulltext_document_features_context = (
            fulltext_processor.get_document_features_context_for_reference_lists(
                reference_lists
            )
        )
    return document_context._replace(
        document_features_context=cache.fulltext_document_features_context
    )


JatsLabelFn = Callable[
    [JatsAnnotatedLayoutDocument, Dict[int, str], LayoutModelData],
    Optional[str]
]


def _apply_jats_labels_to_model_data_list(
    model_data_list: Sequence[LayoutModelData],
    annotated: JatsAnnotatedLayoutDocument,
    jats_seg_labels: Dict[int, str],
    label_fn: JatsLabelFn,
) -> Sequence[LabeledLayoutModelData]:
    return [
        LabeledLayoutModelData.from_model_data(md, label=label_fn(annotated, jats_seg_labels, md))
        for md in model_data_list
    ]


class AbstractModelTrainingDataGenerator(ABC):
    @property
    @abstractmethod
    def model_name(self) -> str:
        pass

    def get_pre_file_path_suffix(self) -> str:
        return ''

    def _get_file_path_with_suffix(
        self,
        suffix: Optional[str],
        document_context: TrainingDataDocumentContext,
        sub_directory: Optional[str] = None
    ) -> Optional[str]:
        if not suffix:
            return None
        output_path = document_context.output_path
        if sub_directory and document_context.use_directory_structure:
            output_path = os.path.join(output_path, sub_directory)
        if document_context.gzip_enabled:
            suffix += '.gz'
        return os.path.join(
            output_path,
            document_context.source_name + self.get_pre_file_path_suffix() + suffix
        )

    def get_spans_filename_suffix(self) -> Optional[str]:
        """The per-span record's suffix, or None for a model that writes none."""
        return None

    def get_spans_sub_directory(self) -> Optional[str]:
        return None

    @abstractmethod
    def get_tei_training_data_generator(
        self,
        document_context: TrainingDataDocumentContext
    ) -> TeiTrainingDataGenerator:
        pass

    @abstractmethod
    def iter_model_data_list(
        self,
        layout_document: LayoutDocument,
        document_context: TrainingDataDocumentContext
    ) -> Iterable[Sequence[LayoutModelData]]:
        return []

    def get_default_tei_sub_directory(
        self,
        tei_training_data_generator: TeiTrainingDataGenerator
    ) -> Optional[str]:
        return tei_training_data_generator.get_default_tei_sub_directory()

    def get_quality_label_counts(  # pylint: disable=unused-argument
        self,
        model_data_list_list: Sequence[Sequence[LayoutModelData]],
        document_context: TrainingDataDocumentContext
    ) -> Optional[Dict[str, Dict[str, int]]]:
        """Per-label counts for a model whose entity cardinality cannot change."""
        return None

    def get_quality_number_counts(  # pylint: disable=unused-argument
        self,
        model_data_list_list: Sequence[Sequence[LayoutModelData]],
        document_context: TrainingDataDocumentContext
    ) -> Optional[Dict[str, Dict[str, int]]]:
        return None

    def get_quality_numbers_apart_count(  # pylint: disable=unused-argument
        self,
        model_data_list_list: Sequence[Sequence[LayoutModelData]]
    ) -> Optional[int]:
        return None

    def get_quality_field_counts(  # pylint: disable=unused-argument
        self,
        model_data_list_list: Sequence[Sequence[LayoutModelData]],
        document_context: TrainingDataDocumentContext
    ) -> Optional[Dict[str, Dict[str, int]]]:
        """Per JATS field, what was declared, located and marked in this model's data."""
        return None

    def get_quality_references(  # pylint: disable=unused-argument
        self,
        model_data_list_list: Sequence[Sequence[LayoutModelData]],
        document_context: TrainingDataDocumentContext
    ) -> Optional[List[ReferenceConfidence]]:
        return None

    def generate_data_for_layout_document(
        self,
        layout_document: LayoutDocument,
        document_context: TrainingDataDocumentContext
    ) -> ModelQualityRecord:
        tei_training_data_generator = self.get_tei_training_data_generator(document_context)
        tei_file_path = self._get_file_path_with_suffix(
            tei_training_data_generator.get_default_tei_filename_suffix(),
            document_context=document_context,
            sub_directory=self.get_default_tei_sub_directory(tei_training_data_generator)
        )
        data_file_path = self._get_file_path_with_suffix(
            tei_training_data_generator.get_default_data_filename_suffix(),
            document_context=document_context,
            sub_directory=tei_training_data_generator.get_default_data_sub_directory()
        )
        spans_file_path = self._get_file_path_with_suffix(
            self.get_spans_filename_suffix(),
            document_context=document_context,
            sub_directory=self.get_spans_sub_directory()
        )
        assert tei_file_path
        model_data_list_list = list(self.iter_model_data_list(
            layout_document=layout_document,
            document_context=document_context
        ))
        if not model_data_list_list:
            LOGGER.info('no entities found, skipping (%r)', tei_file_path)
            return ModelQualityRecord(
                model_name=self.model_name,
                written=False,
                entity_element_count=(
                    0 if self.model_name in ENTITY_ELEMENT_NAME_BY_MODEL else None
                ),
            )
        trace: Sequence[TracedItem] = []
        labelled_content_hash: Optional[str] = None
        if spans_file_path:
            assert isinstance(tei_training_data_generator, AbstractTeiTrainingDataGenerator)
            training_tei_root, trace = (
                tei_training_data_generator.get_training_tei_xml_and_trace(
                    model_data_list_list
                )
            )
        else:
            training_tei_root = (
                tei_training_data_generator
                .get_training_tei_xml_for_multiple_model_data_iterables(
                    model_data_list_list
                )
            )
        LOGGER.info('writing training tei to: %r', tei_file_path)
        write_bytes(
            tei_file_path,
            etree.tostring(training_tei_root, pretty_print=True)
        )
        if data_file_path:
            LOGGER.info('writing training raw data to: %r', data_file_path)
            write_text(
                data_file_path,
                '\n'.join(
                    iter_data_lines_for_model_data_iterables(model_data_list_list)
                ),
                encoding='utf-8'
            )
        if spans_file_path:
            assert isinstance(tei_training_data_generator, AbstractTeiTrainingDataGenerator)
            element_path_by_label = (
                tei_training_data_generator.training_xml_element_path_by_label
            )
            root_element_path = (
                tei_training_data_generator.root_training_xml_element_path
            )
            spans = list(iter_labelled_spans(
                trace=trace,
                training_xml_element_path_by_label=element_path_by_label,
                root_training_xml_element_path=root_element_path
            ))
            check_spans_against_tei(
                document_id=document_context.source_name,
                spans=spans,
                tei_line_texts=list(iter_tei_line_texts(
                    training_tei_root=training_tei_root,
                    root_training_xml_element_path=root_element_path
                ))
            )
            labelled_content_hash = get_labelled_content_hash(spans)
            LOGGER.info('writing span record to: %r', spans_file_path)
            write_text(
                spans_file_path,
                format_spans_record(
                    document_id=document_context.source_name,
                    model_name=self.model_name,
                    layout_document=layout_document,
                    spans=spans,
                    labels=get_model_labels(element_path_by_label, root_element_path)
                ),
                encoding='utf-8'
            )
        return ModelQualityRecord(
            model_name=self.model_name,
            written=True,
            entity_element_count=count_entity_elements(self.model_name, training_tei_root),
            label_counts=self.get_quality_label_counts(
                model_data_list_list, document_context
            ),
            field_counts=self.get_quality_field_counts(
                model_data_list_list, document_context
            ),
            number_counts=self.get_quality_number_counts(
                model_data_list_list, document_context
            ),
            numbers_apart_count=self.get_quality_numbers_apart_count(model_data_list_list),
            references=self.get_quality_references(model_data_list_list, document_context),
            labelled_content_hash=labelled_content_hash,
        )


class AbstractDocumentModelTrainingDataGenerator(AbstractModelTrainingDataGenerator):
    @abstractmethod
    def get_main_model(self, document_context: TrainingDataDocumentContext) -> Model:
        pass

    def get_tei_training_data_generator(
        self,
        document_context: TrainingDataDocumentContext
    ) -> TeiTrainingDataGenerator:
        return self.get_main_model(document_context).get_tei_training_data_generator()

    @abstractmethod
    def iter_model_layout_documents(
        self,
        layout_document: LayoutDocument,
        document_context: TrainingDataDocumentContext
    ) -> Iterable[LayoutDocument]:
        pass

    def get_jats_label_fn(self) -> Optional[JatsLabelFn]:
        """Return a JATS label function, or None to skip JATS labeling for this model."""
        return None

    def post_process_jats_labels(
        self,
        model_data_list: Sequence[LabeledLayoutModelData]
    ) -> Sequence[LabeledLayoutModelData]:
        """A pass over one entity's labels, for what a single token cannot decide."""
        return model_data_list

    def iter_model_data_list(
        self,
        layout_document: LayoutDocument,
        document_context: TrainingDataDocumentContext
    ) -> Iterable[Sequence[LayoutModelData]]:
        model = self.get_main_model(document_context)
        model_layout_documents = list(self.iter_model_layout_documents(
            layout_document,
            document_context=document_context
        ))
        annotated = document_context.jats_annotated_document
        jats_seg_labels = document_context.jats_segmentation_labels
        jats_label_fn = self.get_jats_label_fn()  # pylint: disable=assignment-from-none
        if annotated is not None and jats_seg_labels is not None and jats_label_fn is not None:
            unlabeled_lists = list(
                iter_unlabeled_model_data_list_for_model_and_layout_documents(
                    model=model,
                    model_layout_documents=model_layout_documents,
                    document_context=document_context,
                )
            )
            return [
                self.post_process_jats_labels(_apply_jats_labels_to_model_data_list(
                    mdl, annotated, jats_seg_labels, jats_label_fn
                ))
                for mdl in unlabeled_lists
            ]
        return iter_model_data_list_for_model_and_layout_documents(
            model=model,
            model_layout_documents=model_layout_documents,
            document_context=document_context
        )


class SegmentationModelTrainingDataGenerator(AbstractDocumentModelTrainingDataGenerator):
    model_name = 'segmentation'
    SPANS_FILENAME_SUFFIX = '.segmentation.spans.jsonl'
    SPANS_SUB_DIRECTORY = 'segmentation/corpus/spans'

    def get_spans_filename_suffix(self) -> Optional[str]:
        return SegmentationModelTrainingDataGenerator.SPANS_FILENAME_SUFFIX

    def get_spans_sub_directory(self) -> Optional[str]:
        return SegmentationModelTrainingDataGenerator.SPANS_SUB_DIRECTORY

    def get_main_model(self, document_context: TrainingDataDocumentContext) -> Model:
        return document_context.fulltext_models.segmentation_model

    def iter_model_layout_documents(
        self,
        layout_document: LayoutDocument,
        document_context: TrainingDataDocumentContext
    ) -> Iterable[LayoutDocument]:
        return [layout_document]

    def get_quality_label_counts(
        self,
        model_data_list_list: Sequence[Sequence[LayoutModelData]],
        document_context: TrainingDataDocumentContext
    ) -> Optional[Dict[str, Dict[str, int]]]:
        # Regions occur once, so there is no cardinality to compare; what can be
        # compared is how many lines each region holds and how many of them the
        # JATS actually placed, against the sink that catches the rest.
        annotated = document_context.jats_annotated_document
        if annotated is None:
            return None
        return count_segmentation_lines(model_data_list_list, annotated)

    def get_jats_label_fn(self) -> Optional[JatsLabelFn]:
        def fn(
            _annotated: JatsAnnotatedLayoutDocument,
            seg_labels: Dict[int, str],
            md: LayoutModelData,
        ) -> Optional[str]:
            return seg_labels.get(id(md.layout_line)) if md.layout_line else None
        return fn


def _get_base_label(label: Optional[str]) -> Optional[str]:
    if not label or label == 'O':
        return None
    return label[2:] if label[:2] in ('B-', 'I-') else label


def bridge_punctuation_between_same_label(
    model_data_list: Sequence[LabeledLayoutModelData],
    labels_banded_per_value: AbstractSet[str],
) -> Sequence[LabeledLayoutModelData]:
    """Keep a passage one element where the page punctuates inside it.

    A JATS carries a copyright line and the licence under it as two values, and
    the page prints them as one sentence flow; the stop between them is in
    neither value, and left unlabelled it closes the element. A word between two
    values is not that, and neither is a stop after the last of them -- the
    bracket opening a version note under a title is where that would go wrong --
    so only punctuation the same label resumes after is taken.

    A label banded per value is left alone: two titles are two elements, whatever
    is printed between them.
    """
    result = list(model_data_list)
    previous_label: Optional[str] = None
    pending: List[int] = []
    for index, model_data in enumerate(result):
        base_label = _get_base_label(model_data.label)
        if base_label is not None:
            if (
                pending
                and base_label == previous_label
                and base_label not in labels_banded_per_value
            ):
                for pending_index in pending:
                    result[pending_index] = LabeledLayoutModelData.from_model_data(
                        result[pending_index], label=f'I-{base_label}'
                    )
                result[index] = LabeledLayoutModelData.from_model_data(
                    model_data, label=f'I-{base_label}'
                )
            previous_label = base_label
            pending = []
            continue
        token = model_data.layout_token
        if previous_label is not None and token is not None and _is_punctuation(token.text):
            pending.append(index)
            continue
        previous_label = None
        pending = []
    return result


def join_page_ranges_at_the_dash(
    model_data_list: Sequence[LabeledLayoutModelData],
) -> Sequence[LabeledLayoutModelData]:
    """The labels, with the dash between two page numbers labelled as part of one range."""
    result = list(model_data_list)
    previous_page_index: Optional[int] = None
    for index, model_data in enumerate(result):
        base_label = _get_base_label(model_data.label)
        if base_label != '<pages>':
            if base_label is not None:
                previous_page_index = None
            continue
        if previous_page_index is not None:
            between = result[previous_page_index + 1:index]
            if between and PAGE_RANGE_SEPARATOR_PATTERN.fullmatch(''.join(
                between_model_data.layout_token.text
                for between_model_data in between
                if between_model_data.layout_token is not None
            )):
                for between_index in range(previous_page_index + 1, index):
                    result[between_index] = LabeledLayoutModelData.from_model_data(
                        result[between_index], label='<pages>'
                    )
        previous_page_index = index
    return result


_PAGE_LIST_SEPARATORS = frozenset({',', ';'})
_A_PAGE_RANGE_PATTERN = re.compile(
    rf'[^\W_]*\d+{PAGE_RANGE_SEPARATOR_PATTERN.pattern}[^\W_]*\d+'
)


def split_page_spans_before_a_second_range(
    model_data_list: Sequence[LabeledLayoutModelData],
) -> Sequence[LabeledLayoutModelData]:
    """The labels, with a comma or semicolon before another page range left out of the pages."""
    result = list(model_data_list)
    for index, model_data in enumerate(result):
        token = model_data.layout_token
        if (
            token is None
            or token.text not in _PAGE_LIST_SEPARATORS
            or not token.whitespace
            or _get_base_label(model_data.label) != '<pages>'
        ):
            continue
        following_texts: List[str] = []
        for following in result[index + 1:]:
            following_token = following.layout_token
            if (
                following_token is None
                or following_token.text in _PAGE_LIST_SEPARATORS
                or _get_base_label(following.label) != '<pages>'
            ):
                break
            following_texts.append(following_token.text)
        if _A_PAGE_RANGE_PATTERN.fullmatch(''.join(following_texts)):
            result[index] = LabeledLayoutModelData.from_model_data(model_data, label=None)
    return result


# Each of these starts a new element per JATS value: an affiliation gets its own
# byline and a title its own docTitle, which is what GROBID's corpus does with
# both. Two values of any other label printed with nothing between them are one
# passage.
HEADER_LABELS_BANDED_PER_VALUE = frozenset({'<affiliation>', '<title>'})


def _is_punctuation(text: str) -> bool:
    return bool(text) and all(not character.isalnum() for character in text)


class HeaderModelTrainingDataGenerator(AbstractDocumentModelTrainingDataGenerator):
    model_name = 'header'
    SPANS_FILENAME_SUFFIX = '.header.spans.jsonl'
    SPANS_SUB_DIRECTORY = 'header/corpus/spans'

    def get_spans_filename_suffix(self) -> Optional[str]:
        return HeaderModelTrainingDataGenerator.SPANS_FILENAME_SUFFIX

    def get_spans_sub_directory(self) -> Optional[str]:
        return HeaderModelTrainingDataGenerator.SPANS_SUB_DIRECTORY

    def get_main_model(self, document_context: TrainingDataDocumentContext) -> Model:
        return document_context.fulltext_models.header_model

    def post_process_jats_labels(
        self,
        model_data_list: Sequence[LabeledLayoutModelData]
    ) -> Sequence[LabeledLayoutModelData]:
        return bridge_punctuation_between_same_label(
            model_data_list, HEADER_LABELS_BANDED_PER_VALUE
        )

    def get_quality_field_counts(
        self,
        model_data_list_list: Sequence[Sequence[LayoutModelData]],
        document_context: TrainingDataDocumentContext
    ) -> Optional[Dict[str, Dict[str, int]]]:
        # The data is cut from the segmentation `<header>` region, so a value can
        # be located and still fall outside what the model is shown.
        annotated = document_context.jats_annotated_document
        declared_field_counts = document_context.jats_declared_field_counts
        if annotated is None or declared_field_counts is None:
            return None
        return count_field_instances(
            declared_count_by_field=declared_field_counts,
            annotated=annotated,
            model_data_list_list=model_data_list_list,
            labelled_fields=HEADER_LABEL_BY_FIELD.keys(),
        )

    def get_jats_label_fn(self) -> Optional[JatsLabelFn]:
        # Stateful closure: emit B-/I- IOB prefix so the TEI generator can create
        # separate <byline><affiliation> blocks for each JATS <aff> element.
        # Address sub-fields (city, region, postcode, country, bulk addr range) are
        # mapped to <address> instead of <affiliation>.
        #
        # Only an affiliation starts a new element per JATS value.  Two values of
        # any other label printed with nothing between them are one passage: a
        # licence statement follows its copyright line, and GROBID's corpus holds
        # the pair in one <note type="copyright"> on 179 of its 454 of them and
        # never writes two side by side.
        _HEADER_LABELS_BANDED_PER_VALUE = HEADER_LABELS_BANDED_PER_VALUE
        _HEADER_UNLABELLED_SUB_FIELDS = frozenset({
            JatsSubFieldNames.ABSTRACT_TITLE,
        })
        _HEADER_ADDRESS_SUB_FIELDS = frozenset({
            JatsSubFieldNames.AUTHOR_AFF_ADDR,
            JatsSubFieldNames.AUTHOR_AFF_CITY,
            JatsSubFieldNames.AUTHOR_AFF_POSTCODE,
            JatsSubFieldNames.AUTHOR_AFF_REGION,
            JatsSubFieldNames.AUTHOR_AFF_COUNTRY,
        })
        prev_label_instance: Optional[Tuple[str, int]] = None

        def fn(
            annotated: JatsAnnotatedLayoutDocument,
            _seg_labels: Dict[int, str],
            md: LayoutModelData,
        ) -> Optional[str]:
            nonlocal prev_label_instance
            token = md.layout_token
            if not token:
                prev_label_instance = None
                return None
            field_name = annotated.get_token_field(token)
            if not field_name:
                prev_label_instance = None
                return 'O'
            sub_field_name = annotated.get_token_sub_field(token)
            if sub_field_name in _HEADER_ADDRESS_SUB_FIELDS:
                label: Optional[str] = '<address>'
            elif sub_field_name in _HEADER_UNLABELLED_SUB_FIELDS:
                # The heading above a block is background, as it is throughout
                # GROBID's corpus: none of its 880 abstracts opens with one.
                label = None
            else:
                label = HEADER_LABEL_BY_FIELD.get(field_name)
            if label is None:
                prev_label_instance = None
                return 'O'
            instance_id = (
                annotated.get_token_instance(token)
                if label in _HEADER_LABELS_BANDED_PER_VALUE
                else 0
            )
            label_instance = (label, instance_id)
            prefix = 'B' if label_instance != prev_label_instance else 'I'
            prev_label_instance = label_instance
            return f'{prefix}-{label}'

        return fn

    def iter_model_layout_documents(
        self,
        layout_document: LayoutDocument,
        document_context: TrainingDataDocumentContext
    ) -> Iterable[LayoutDocument]:
        segmentation_label_result = get_segmentation_label_result(
            layout_document,
            document_context=document_context
        )
        LOGGER.debug('segmentation_label_result: %r', segmentation_label_result)
        header_layout_document = segmentation_label_result.get_filtered_document_by_label(
            '<header>'
        ).remove_empty_blocks()
        LOGGER.debug('header_layout_document: %r', header_layout_document)
        if not header_layout_document.pages:
            return []
        return [header_layout_document]


class AffiliationAddressModelTrainingDataGenerator(AbstractDocumentModelTrainingDataGenerator):
    model_name = 'affiliation-address'

    def get_main_model(self, document_context: TrainingDataDocumentContext) -> Model:
        return document_context.fulltext_models.affiliation_address_model

    def get_jats_label_fn(self) -> Optional[JatsLabelFn]:
        def fn(
            annotated: JatsAnnotatedLayoutDocument,
            _seg_labels: Dict[int, str],
            md: LayoutModelData,
        ) -> Optional[str]:
            token = md.layout_token
            if not token:
                return None
            sub_field = annotated.get_token_sub_field(token)
            return AFF_LABEL_BY_SUB_FIELD.get(sub_field or '') if sub_field else None
        return fn

    def iter_model_layout_documents(
        self,
        layout_document: LayoutDocument,
        document_context: TrainingDataDocumentContext
    ) -> Iterable[LayoutDocument]:
        header_model = document_context.fulltext_models.header_model
        segmentation_label_result = get_segmentation_label_result(
            layout_document,
            document_context=document_context
        )
        header_layout_document = segmentation_label_result.get_filtered_document_by_label(
            '<header>'
        ).remove_empty_blocks()
        LOGGER.debug('header_layout_document: %r', header_layout_document)
        if not header_layout_document.pages:
            return []
        header_labeled_layout_tokens = get_labeled_layout_tokens_for_model_and_layout_document(
            model=header_model,
            layout_document=header_layout_document,
            document_context=document_context
        )
        semantic_raw_aff_address_list = list(
            SemanticMixedContentWrapper(list(
                header_model.iter_semantic_content_for_labeled_layout_tokens(
                    header_labeled_layout_tokens
                )
            )).iter_by_type(SemanticRawAffiliationAddress)
        )
        LOGGER.info('semantic_raw_aff_address_list count: %d', len(semantic_raw_aff_address_list))
        if not semantic_raw_aff_address_list:
            return []

        return [
            LayoutDocument.for_blocks(
                list(semantic_raw_aff_address.iter_blocks())
            )
            for semantic_raw_aff_address in semantic_raw_aff_address_list
        ]


class NameHeaderModelTrainingDataGenerator(AbstractDocumentModelTrainingDataGenerator):
    model_name = 'name-header'

    def get_main_model(self, document_context: TrainingDataDocumentContext) -> Model:
        return document_context.fulltext_models.name_header_model

    def get_default_tei_sub_directory(
        self,
        tei_training_data_generator: TeiTrainingDataGenerator
    ) -> str:
        return 'name/header/corpus'

    def get_pre_file_path_suffix(self) -> str:
        return '.header'

    def iter_model_layout_documents(
        self,
        layout_document: LayoutDocument,
        document_context: TrainingDataDocumentContext
    ) -> Iterable[LayoutDocument]:
        header_model = document_context.fulltext_models.header_model
        segmentation_label_result = get_segmentation_label_result(
            layout_document,
            document_context=document_context
        )
        header_layout_document = segmentation_label_result.get_filtered_document_by_label(
            '<header>'
        ).remove_empty_blocks()
        LOGGER.debug('header_layout_document: %r', header_layout_document)
        if not header_layout_document.pages:
            return []
        header_labeled_layout_tokens = get_labeled_layout_tokens_for_model_and_layout_document(
            model=header_model,
            layout_document=header_layout_document,
            document_context=document_context
        )
        semantic_raw_author_list = list(
            SemanticMixedContentWrapper(list(
                header_model.iter_semantic_content_for_labeled_layout_tokens(
                    header_labeled_layout_tokens
                )
            )).iter_by_type(SemanticRawAuthors)
        )
        LOGGER.info('semantic_raw_author_list count: %d', len(semantic_raw_author_list))
        if not semantic_raw_author_list:
            return []

        return [
            LayoutDocument.for_blocks([
                block
                for semantic_raw_author in semantic_raw_author_list
                for block in semantic_raw_author.iter_blocks()
            ])
        ]


class NameCitationModelTrainingDataGenerator(AbstractDocumentModelTrainingDataGenerator):
    model_name = 'name-citation'

    def get_main_model(self, document_context: TrainingDataDocumentContext) -> Model:
        return document_context.fulltext_models.name_citation_model

    def get_default_tei_sub_directory(
        self,
        tei_training_data_generator: TeiTrainingDataGenerator
    ) -> str:
        return 'name/citation/corpus'

    def get_pre_file_path_suffix(self) -> str:
        return '.citations'

    def iter_model_layout_documents(
        self,
        layout_document: LayoutDocument,
        document_context: TrainingDataDocumentContext
    ) -> Iterable[LayoutDocument]:
        segmentation_label_result = get_segmentation_label_result(
            layout_document,
            document_context=document_context
        )
        references_layout_document = segmentation_label_result.get_filtered_document_by_label(
            '<references>'
        ).remove_empty_blocks()
        annotated = document_context.jats_annotated_document
        if annotated is not None:
            # Group author tokens by reference instance_id, preserving line structure.
            # Each instance_id becomes one LayoutBlock (one per reference).
            author_tokens_by_instance: Dict[int, List] = {}
            for token in references_layout_document.iter_all_tokens():
                entry = annotated.token_label_by_id.get(id(token))
                if (
                    entry
                    and entry[0] == JatsFieldNames.REFERENCE
                    and entry[1] == JatsSubFieldNames.REFERENCE_AUTHOR
                ):
                    inst = entry[2]
                    if inst not in author_tokens_by_instance:
                        author_tokens_by_instance[inst] = []
                    author_tokens_by_instance[inst].append(token)
            if not author_tokens_by_instance:
                return []
            LOGGER.info(
                'found author tokens for %d references (JATS path)',
                len(author_tokens_by_instance)
            )
            return [LayoutDocument.for_blocks([
                LayoutBlock.for_tokens(tokens)
                for tokens in author_tokens_by_instance.values()
            ])]
        # Fallback: reference segmenter + citation model
        return self._iter_via_models(references_layout_document, document_context)

    def _iter_via_models(
        self,
        references_layout_document: LayoutDocument,
        document_context: TrainingDataDocumentContext,
    ) -> Iterable[LayoutDocument]:
        reference_segmenter_model = document_context.fulltext_models.reference_segmenter_model
        citation_model = document_context.fulltext_models.citation_model
        reference_segmenter_labeled_layout_tokens = (
            get_labeled_layout_tokens_for_model_and_layout_document(
                model=reference_segmenter_model,
                layout_document=references_layout_document,
                document_context=document_context
            )
        )
        raw_reference_text_list = [
            raw_reference_text
            for raw_reference in SemanticMixedContentWrapper(list(
                reference_segmenter_model.iter_semantic_content_for_labeled_layout_tokens(
                    reference_segmenter_labeled_layout_tokens
                )
            )).iter_by_type(SemanticRawReference)
            for raw_reference_text in raw_reference.iter_by_type(SemanticRawReferenceText)
        ]
        LOGGER.info('raw_reference_text_list count: %d', len(raw_reference_text_list))
        if not raw_reference_text_list:
            return []
        citation_layout_documents = [
            LayoutDocument.for_blocks(
                list(semantic_raw_reference_text.iter_blocks())
            )
            for semantic_raw_reference_text in raw_reference_text_list
        ]
        citation_labeled_layout_tokens_list = (
            get_labeled_layout_tokens_list_for_model_and_layout_documents(
                model=citation_model,
                layout_documents=citation_layout_documents,
                document_context=document_context
            )
        )
        semantic_raw_author_list = [
            raw_author
            for citation_labeled_layout_tokens in citation_labeled_layout_tokens_list
            for raw_author in SemanticMixedContentWrapper(list(
                citation_model.iter_semantic_content_for_labeled_layout_tokens(
                    citation_labeled_layout_tokens
                )
            )).iter_by_type_recursively(SemanticRawAuthors)
        ]
        LOGGER.info('semantic_raw_author_list count: %d', len(semantic_raw_author_list))
        if not semantic_raw_author_list:
            return []
        return [
            LayoutDocument.for_blocks([
                block
                for semantic_raw_author in semantic_raw_author_list
                for block in semantic_raw_author.iter_blocks()
            ])
        ]


class AbstractFullTextDocumentModelTrainingDataGenerator(  # pylint: disable=abstract-method
    AbstractDocumentModelTrainingDataGenerator
):
    def iter_model_data_list(
        self,
        layout_document: LayoutDocument,
        document_context: TrainingDataDocumentContext
    ) -> Iterable[Sequence[LayoutModelData]]:
        return super().iter_model_data_list(
            layout_document,
            document_context=get_fulltext_document_context(layout_document, document_context)
        )


class FullTextModelTrainingDataGenerator(AbstractFullTextDocumentModelTrainingDataGenerator):
    model_name = 'fulltext'

    def get_main_model(self, document_context: TrainingDataDocumentContext) -> Model:
        return document_context.fulltext_models.fulltext_model

    def get_jats_label_fn(self) -> Optional[JatsLabelFn]:
        def fn(
            annotated: JatsAnnotatedLayoutDocument,
            _seg_labels: Dict[int, str],
            md: LayoutModelData,
        ) -> Optional[str]:
            token = md.layout_token
            if not token:
                return None
            field_name = annotated.get_token_field(token)
            return FULLTEXT_LABEL_BY_FIELD.get(field_name or '') if field_name else None
        return fn

    def iter_model_layout_documents(
        self,
        layout_document: LayoutDocument,
        document_context: TrainingDataDocumentContext
    ) -> Iterable[LayoutDocument]:
        segmentation_label_result = get_segmentation_label_result(
            layout_document,
            document_context=document_context
        )
        body_layout_document = segmentation_label_result.get_filtered_document_by_label(
            '<body>'
        ).remove_empty_blocks()
        if not body_layout_document.pages:
            return []
        return [body_layout_document]


class FigureModelTrainingDataGenerator(AbstractFullTextDocumentModelTrainingDataGenerator):
    model_name = 'figure'

    def get_main_model(self, document_context: TrainingDataDocumentContext) -> Model:
        return document_context.fulltext_models.figure_model

    def iter_model_layout_documents(
        self,
        layout_document: LayoutDocument,
        document_context: TrainingDataDocumentContext
    ) -> Iterable[LayoutDocument]:
        fulltext_model = document_context.fulltext_models.fulltext_model
        segmentation_label_result = get_segmentation_label_result(
            layout_document,
            document_context=document_context
        )
        body_layout_document = segmentation_label_result.get_filtered_document_by_label(
            '<body>'
        ).remove_empty_blocks()
        if not body_layout_document.pages:
            return []
        fulltext_labeled_layout_tokens = get_labeled_layout_tokens_for_model_and_layout_document(
            model=fulltext_model,
            layout_document=body_layout_document,
            document_context=document_context
        )
        raw_figure_list = list(
            SemanticMixedContentWrapper(list(
                fulltext_model.iter_semantic_content_for_labeled_layout_tokens(
                    fulltext_labeled_layout_tokens
                )
            )).iter_by_type_recursively(SemanticRawFigure)
        )
        LOGGER.info('raw_figure_list count: %d', len(raw_figure_list))

        if not raw_figure_list:
            return []
        return [
            LayoutDocument.for_blocks(list(raw_figure.iter_blocks()))
            for raw_figure in raw_figure_list
        ]


class TableModelTrainingDataGenerator(AbstractFullTextDocumentModelTrainingDataGenerator):
    model_name = 'table'

    def get_main_model(self, document_context: TrainingDataDocumentContext) -> Model:
        return document_context.fulltext_models.table_model

    def iter_model_layout_documents(
        self,
        layout_document: LayoutDocument,
        document_context: TrainingDataDocumentContext
    ) -> Iterable[LayoutDocument]:
        fulltext_model = document_context.fulltext_models.fulltext_model
        segmentation_label_result = get_segmentation_label_result(
            layout_document,
            document_context=document_context
        )
        body_layout_document = segmentation_label_result.get_filtered_document_by_label(
            '<body>'
        ).remove_empty_blocks()
        if not body_layout_document.pages:
            return []
        fulltext_labeled_layout_tokens = get_labeled_layout_tokens_for_model_and_layout_document(
            model=fulltext_model,
            layout_document=body_layout_document,
            document_context=document_context
        )
        raw_table_list = list(
            SemanticMixedContentWrapper(list(
                fulltext_model.iter_semantic_content_for_labeled_layout_tokens(
                    fulltext_labeled_layout_tokens
                )
            )).iter_by_type_recursively(SemanticRawTable)
        )
        LOGGER.info('raw_table_list count: %d', len(raw_table_list))

        if not raw_table_list:
            return []
        return [
            LayoutDocument.for_blocks(list(raw_table.iter_blocks()))
            for raw_table in raw_table_list
        ]


_GAP_FILL_SKIP_SEG_LABELS = frozenset({'<headnote>', '<page>', '<footnote>'})


def _assign_line_instances(
    refs_layout_doc: LayoutDocument,
    annotated: JatsAnnotatedLayoutDocument,
    seg_labels: Dict[int, str],
) -> Dict[int, int]:
    """Return id(line) → instance_id for lines that belong to a JATS REFERENCE instance.

    Lines with no labeled tokens inherit the preceding line's instance (gap fill).
    Lines whose seg label is in _GAP_FILL_SKIP_SEG_LABELS are excluded from both
    assignment and gap-fill carry.
    """
    line_instance: Dict[int, int] = {}
    last_instance: Optional[int] = None
    for line in refs_layout_doc.iter_all_lines():
        if seg_labels.get(id(line)) in _GAP_FILL_SKIP_SEG_LABELS:
            continue
        instance_counts: Dict[int, int] = {}
        for token in line.tokens:
            entry = annotated.token_label_by_id.get(id(token))
            if entry and entry[0] == JatsFieldNames.REFERENCE:
                inst = entry[2]
                instance_counts[inst] = instance_counts.get(inst, 0) + 1
        if instance_counts:
            dominant = max(instance_counts, key=instance_counts.__getitem__)
            line_instance[id(line)] = dominant
            last_instance = dominant
        elif last_instance is not None:
            line_instance[id(line)] = last_instance
    return line_instance


def _split_references_by_jats_instance(
    refs_layout_doc: LayoutDocument,
    annotated: JatsAnnotatedLayoutDocument,
    jats_seg_labels: Optional[Dict[int, str]] = None,
) -> List[LayoutDocument]:
    """Split a references sub-document into one LayoutDocument per JATS <ref> instance.

    Uses line-level instance assignment (with gap fill for unlabeled continuation lines)
    followed by groupby-based block splitting. Blocks that contain lines from two different
    instances are split at the instance boundary. Lines with headnote/page/footnote seg
    labels and lines before any labeled content are excluded.
    """
    line_instance = _assign_line_instances(
        refs_layout_doc, annotated, jats_seg_labels or {}
    )
    blocks_by_instance: Dict[int, List[LayoutBlock]] = {}
    for block in refs_layout_doc.iter_all_blocks():
        for instance_id, line_group in groupby(
            block.lines, key=lambda line: line_instance.get(id(line))
        ):
            if instance_id is None:
                continue
            if instance_id not in blocks_by_instance:
                blocks_by_instance[instance_id] = []
            blocks_by_instance[instance_id].append(LayoutBlock(lines=list(line_group)))
    return [
        LayoutDocument.for_blocks(blocks)
        for blocks in blocks_by_instance.values()
    ]


# What a reference list calls itself, over the languages these corpora print in,
# with an optional section number, qualifier and colon.  Whole words rather than a
# stem: `Reference Source` ends a reference on these pages and begins nothing.
_REFERENCE_LIST_HEADING_PATTERN = re.compile(
    r'^(?:\d+\.?)?'
    r'(?:references?|referencias?|referências?|bibliografia|bibliografía|bibliography)'
    r'(?:bibliogr[áa]ficas)?:?$',
    re.IGNORECASE
)
# A heading is a line of its own; the bound keeps a reference that opens with the
# word from being read as one.
_REFERENCE_LIST_HEADING_MAX_TOKENS = 4


def get_line_first_ref_instance_id(
    line: LayoutLine, annotated: JatsAnnotatedLayoutDocument
) -> Optional[int]:
    for token in line.tokens:
        entry = annotated.token_label_by_id.get(id(token))
        if entry and entry[0] == JatsFieldNames.REFERENCE:
            return entry[2]
    return None


def _carries_on_a_value_from_the_line_above(
    entry: Optional[Tuple[str, Optional[str], int]],
    entry_before: Optional[Tuple[str, Optional[str], int]],
) -> bool:
    """Whether a line opens in the middle of a named part of a reference.

    A page breaking `LEITE, PSS` across two lines prints one author, so the
    line below does not begin an entry.  Only a named part answers here: a
    reference's own match running on past the line it ends is what tells the
    entry below it where it begins.
    """
    return entry is not None and entry[1] is not None and entry == entry_before


def get_line_owner_instance_id(
    line: LayoutLine,
    annotated: JatsAnnotatedLayoutDocument,
    open_instance_id: int,
) -> Optional[int]:
    """The instance holding most of a line, where that is not the open entry.

    A reference whose first words the aligner gave to the reference above it
    still owns the rest of its line.  An instance appearing as a few tokens
    inside a reference's tail -- a year, a page range matched out of its own
    entry -- does not, and the line stays where it is.

    The caller asks this only of a line the open entry begins, so the open
    entry holds a word here: a line it holds nothing of is one it carries on
    over rather than one whose opening words were taken from it.
    """
    counts: Dict[int, int] = {}
    for token in line.tokens:
        entry = annotated.token_label_by_id.get(id(token))
        if entry and entry[0] == JatsFieldNames.REFERENCE:
            counts[entry[2]] = counts.get(entry[2], 0) + 1
    open_count = counts.pop(open_instance_id, 0)
    if not counts or sum(counts.values()) <= open_count:
        return None
    return max(counts.items(), key=lambda item: item[1])[0]


def get_printed_label_token_count(line: LayoutLine) -> int:
    """How many of a line's opening tokens are the number the list prints.

    The bracket belongs to the label and the dot after a bare number does not,
    which is the convention GROBID's own corpus keeps for each style.
    """
    texts = [token.text for token in line.tokens[:3]]
    if len(texts) == 3 and texts[0] == '[' and texts[1].isdigit() and texts[2] == ']':
        return 3
    if len(texts) >= 2 and texts[0].isdigit() and texts[1] in {'.', ')', '-'}:
        return 1
    return 0


# What a number is separated from the entry it numbers by, and from the rest of
# a page range, a DOI or a URL it is only a part of.
_LABEL_SEPARATOR_TOKENS = frozenset({'.', ')', '-', ':', ','})


def get_printed_label_number(line: LayoutLine) -> Optional[int]:
    """The number the list prints in front of an entry on this line, if it does.

    The number stands in front of the entry, so a word begins after it, or the
    number has the line to itself and the entry begins on the line below.  A
    line wrapping onto the rest of a page range, a DOI or a URL opens with
    digits too, and what follows those is more of the same number.
    """
    token_count = get_printed_label_token_count(line)
    if not token_count:
        return None
    rest = line.tokens[token_count:]
    while rest and rest[0].text in _LABEL_SEPARATOR_TOKENS:
        rest = rest[1:]
    if rest and not rest[0].text[:1].isupper():
        return None
    return int(line.tokens[1].text if token_count == 3 else line.tokens[0].text)


def holds_no_word(line: LayoutLine) -> bool:
    """Whether the line carries no letter or digit anywhere."""
    return not any(
        character.isalnum() for token in line.tokens for character in token.text
    )


def is_set_below(line: LayoutLine, previous_line: Optional[LayoutLine]) -> bool:
    """Whether the page sets this line under the one before it rather than beside it.

    A page sets several lines across one row wherever the font changes, so a
    fragment of a reference is a line of its own with the rest of its row either
    side of it.  A row the page gives to one mark has nothing beside it.
    """
    if previous_line is None or not line.tokens or not previous_line.tokens:
        return False
    here = line.tokens[0].coordinates
    before = previous_line.tokens[-1].coordinates
    if here is None or before is None:
        return False
    if here.page_number != before.page_number:
        return here.page_number > before.page_number
    return here.y >= before.y + before.height


def the_number_has_the_line_to_itself(line: LayoutLine) -> bool:
    """Whether the number at the head of this line is all the line holds."""
    token_count = get_printed_label_token_count(line)
    return bool(token_count) and all(
        token.text in _LABEL_SEPARATOR_TOKENS for token in line.tokens[token_count:]
    )


def remember_printed_label(line: LayoutLine, opened_label_numbers: Set[int]) -> None:
    """Record the number the list printed in front of the entry this line opens."""
    printed_label_number = get_printed_label_number(line)
    if printed_label_number is not None:
        opened_label_numbers.add(printed_label_number)


def get_numbers_the_entries_already_carry(
    annotated: JatsAnnotatedLayoutDocument,
) -> Set[int]:
    """The numbers the list prints in front of the entries the aligner placed."""
    numbers: Set[int] = set()
    last_instance_id: Optional[int] = None
    for line in annotated.layout_document.iter_all_lines():
        instance_id = get_line_first_ref_instance_id(line, annotated)
        if instance_id is None or instance_id == last_instance_id:
            continue
        last_instance_id = instance_id
        number = get_printed_label_number(line)
        if number is not None:
            numbers.add(number)
    return numbers


def opens_an_entry_on_a_printed_number(
    line: LayoutLine,
    numbers_the_entries_already_carry: Set[int],
    opened_label_numbers: Set[int],
    declared_reference_count: int,
) -> bool:
    """Whether the number this line opens with is one the list prints in front of an entry.

    A list that numbers its entries numbers all of them, and uses each number
    once, so the number here opens an entry only where no entry carries it
    already.  A number past the references the deposit states is a page range
    or a volume the entry wrapped onto rather than any entry's.
    """
    if not numbers_the_entries_already_carry:
        return False
    printed_label_number = get_printed_label_number(line)
    return (
        printed_label_number is not None
        and printed_label_number not in numbers_the_entries_already_carry
        and printed_label_number not in opened_label_numbers
        and printed_label_number <= declared_reference_count
    )


def is_reference_list_heading(line: LayoutLine) -> bool:
    tokens = list(line.tokens)
    if not tokens or len(tokens) > _REFERENCE_LIST_HEADING_MAX_TOKENS:
        return False
    return bool(_REFERENCE_LIST_HEADING_PATTERN.match(''.join(t.text for t in tokens)))


class ReferenceSegmenterModelTrainingDataGenerator(AbstractDocumentModelTrainingDataGenerator):
    model_name = 'reference-segmenter'
    SPANS_FILENAME_SUFFIX = '.reference-segmenter.spans.jsonl'
    SPANS_SUB_DIRECTORY = 'reference-segmenter/corpus/spans'

    def get_spans_filename_suffix(self) -> Optional[str]:
        return ReferenceSegmenterModelTrainingDataGenerator.SPANS_FILENAME_SUFFIX

    def get_spans_sub_directory(self) -> Optional[str]:
        return ReferenceSegmenterModelTrainingDataGenerator.SPANS_SUB_DIRECTORY

    def get_main_model(self, document_context: TrainingDataDocumentContext) -> Model:
        return document_context.fulltext_models.reference_segmenter_model

    def get_jats_label_fn(self) -> Optional[JatsLabelFn]:  # pylint: disable=too-many-statements
        line_first_instance_cache: Dict[int, Optional[int]] = {}
        last_instance_id: Optional[int] = None
        entry_has_content = False
        # Tokens still to come of a printed label the aligner did not mark, counted
        # down so the rest of "[ 27 ]" joins the "[" the entry opened on.
        pending_label_tokens = 0
        # Instances that began part-way along a line and were taken into the entry
        # already open there.  Remembered because the rest of such an instance runs
        # on over the lines below, and each would otherwise open the entry the line
        # it started on was refused.
        absorbed_instance_ids: Set[int] = set()
        # The numbers the list has already opened an entry on, which with the
        # count of references the deposit states tell an entry's number from a
        # year or a page range standing at the head of a line.
        opened_label_numbers: Set[int] = set()
        numbers_the_entries_already_carry: Optional[Set[int]] = None
        # The label the token before this one carried, which says whether the
        # value a line opens with began on the line above.
        entry_of_the_token_before: Optional[Tuple[str, Optional[str], int]] = None
        # The line the page set before the one being read, and the one being read,
        # which together say whether it was set under that line or beside it.
        line_before: Optional[LayoutLine] = None
        current_line: Optional[LayoutLine] = None
        # Set where an entry opened on a number the list gave a line of its own.
        # The reference it numbers begins on the line below, so the instance that
        # starts there is this entry's rather than the next one's.
        entry_awaits_its_reference = False

        def _open_entry(line: LayoutLine, starts_with_label: bool) -> str:
            """The label opening an entry, taking in a printed number if there is one.

            The aligner marks the number for all but a couple of entries in the
            corpus; where it did not, the page still printed one, and an entry that
            drops it teaches a reference beginning with its own number.
            """
            nonlocal pending_label_tokens
            remember_printed_label(line, opened_label_numbers)
            if starts_with_label:
                return 'B-<label>'
            printed_label_token_count = get_printed_label_token_count(line)
            if not printed_label_token_count:
                return 'B-<reference>'
            pending_label_tokens = printed_label_token_count - 1
            return 'B-<label>'

        def fn(
            annotated: JatsAnnotatedLayoutDocument,
            _seg_labels: Dict[int, str],
            md: LayoutModelData,
        ) -> Optional[str]:
            # pylint: disable=too-many-return-statements,too-many-branches
            # pylint: disable=too-many-locals,too-many-statements
            nonlocal last_instance_id, entry_has_content, pending_label_tokens
            nonlocal numbers_the_entries_already_carry, entry_of_the_token_before
            nonlocal entry_awaits_its_reference, line_before, current_line
            token = md.layout_token
            line = md.layout_line
            if line is None or token is None:
                return None
            entry_before = entry_of_the_token_before
            entry_of_the_token_before = annotated.token_label_by_id.get(id(token))
            if line is not current_line:
                line_before = current_line
                current_line = line
            # The list's own heading belongs to no reference. The first one falls
            # outside every entry because none is open yet; a second list's arrives
            # while one is, and would otherwise end the reference above it.
            if is_reference_list_heading(line):
                entry_has_content = False
                return None
            line_id = id(line)
            if line_id not in line_first_instance_cache:
                line_first_instance_cache[line_id] = get_line_first_ref_instance_id(
                    line, annotated
                )
            line_instance_id = line_first_instance_cache[line_id]
            entry = annotated.token_label_by_id.get(id(token))
            is_line_start = bool(line.tokens) and id(line.tokens[0]) == id(token)
            if pending_label_tokens and not is_line_start:
                pending_label_tokens -= 1
                entry_has_content = True
                return '<label>'
            # An entry opened on a number of its own keeps the lines below it until
            # one carries a reference, which is the reference that number numbers.
            # The next number the list prints ends the wait instead.
            if entry_awaits_its_reference and is_line_start:
                if get_printed_label_number(line) is not None:
                    entry_awaits_its_reference = False
                elif line_instance_id is not None:
                    entry_awaits_its_reference = False
                    last_instance_id = line_instance_id
            # A reference list is read line by line, so an entry begins where its line
            # begins.  Opening it at the first token the aligner happened to mark cuts
            # whatever the page prints before that token onto the entry before it --
            # a surname onto the previous reference, or a year into one of its own.
            if (
                is_line_start
                and line_instance_id is not None
                and line_instance_id != last_instance_id
                and line_instance_id not in absorbed_instance_ids
                and last_instance_id is not None
            ):
                last_instance_id = line_instance_id
                starts_with_label = bool(
                    entry
                    and entry[0] == JatsFieldNames.REFERENCE
                    and entry[1] == JatsSubFieldNames.REFERENCE_LABEL
                )
                entry_has_content = False
                # B-<label> also fires the reset mechanism (backs up to <listBibl>
                # before opening the new <bibl>), which is how the <label>
                # subelement lands in the correct <bibl>.
                return _open_entry(line, starts_with_label)
            # The line's first marked token says the entry above it continues, but
            # the rest of the line belongs to the next reference: the aligner took
            # the opening words of one reference into the one before it, and the
            # page is the better witness to where the line's reference begins.
            if (
                is_line_start
                and last_instance_id is not None
                and line_instance_id == last_instance_id
            ):
                owner_instance_id = get_line_owner_instance_id(
                    line, annotated, last_instance_id
                )
                if (
                    owner_instance_id is not None
                    and owner_instance_id not in absorbed_instance_ids
                    and not _carries_on_a_value_from_the_line_above(entry, entry_before)
                ):
                    last_instance_id = owner_instance_id
                    entry_has_content = False
                    return _open_entry(line, False)
            # The number at the head of a line is where an entry starts, whatever
            # the deposit states there: a reference it leaves out, or one printed
            # too differently to match, otherwise runs on inside the entry above.
            if numbers_the_entries_already_carry is None:
                numbers_the_entries_already_carry = get_numbers_the_entries_already_carry(
                    annotated
                )
            if (
                is_line_start
                and last_instance_id is not None
                and opens_an_entry_on_a_printed_number(
                    line,
                    numbers_the_entries_already_carry,
                    opened_label_numbers,
                    annotated.declared_reference_count,
                )
            ):
                entry_has_content = False
                entry_awaits_its_reference = the_number_has_the_line_to_itself(line)
                return _open_entry(line, False)
            if entry and entry[0] == JatsFieldNames.REFERENCE:
                cur_instance_id = entry[2]
                is_label = entry[1] == JatsSubFieldNames.REFERENCE_LABEL
                # The number a list prints in front of a reference is where that
                # reference starts, whatever the JATS was able to match: one the
                # JATS leaves out shifts every instance after it, and the entry the
                # page opens here would otherwise run on inside the one above.
                if is_label and is_line_start and entry_has_content:
                    remember_printed_label(line, opened_label_numbers)
                    last_instance_id = cur_instance_id
                    entry_has_content = False
                    return 'B-<label>'
                if cur_instance_id != last_instance_id and last_instance_id is not None:
                    # Part-way along a line: the page gives no reason to start an
                    # entry here, so the instance joins the one already open and is
                    # remembered, which keeps its later lines from opening one.
                    absorbed_instance_ids.add(cur_instance_id)
                else:
                    # The first entry of a list has none above it to end, so it
                    # opens here rather than on a transition, and the number the
                    # list prints in front of it is taken the same way.
                    if (
                        last_instance_id is None
                        and is_line_start
                        and not is_label
                        and get_printed_label_number(line) is not None
                    ):
                        last_instance_id = cur_instance_id
                        entry_has_content = False
                        return _open_entry(line, False)
                    if last_instance_id is None and is_line_start:
                        remember_printed_label(line, opened_label_numbers)
                    last_instance_id = cur_instance_id
                entry_has_content = True
                return '<label>' if is_label else '<reference>'
            # Unlabeled token: expand to <reference> if the line has any reference
            # tokens.  A line with none (e.g. a "DOI:" prefix before the URL) continues
            # the current bibl rather than breaking out to listBibl level.
            if last_instance_id is None:
                return None
            # A row the page gives to a mark on its own carries none of the
            # reference above it: the entry has ended and this stands after it.
            if holds_no_word(line) and is_set_below(line, line_before):
                entry_has_content = False
                return None
            entry_has_content = True
            return '<reference>'

        return fn

    def iter_model_layout_documents(
        self,
        layout_document: LayoutDocument,
        document_context: TrainingDataDocumentContext
    ) -> Iterable[LayoutDocument]:
        segmentation_label_result = get_segmentation_label_result(
            layout_document,
            document_context=document_context
        )
        ref_layout_document = segmentation_label_result.get_filtered_document_by_label(
            '<references>'
        ).remove_empty_blocks()
        if not ref_layout_document.pages:
            return []
        return [ref_layout_document]


class CitationModelTrainingDataGenerator(AbstractDocumentModelTrainingDataGenerator):
    model_name = 'citation'
    SPANS_FILENAME_SUFFIX = '.citation.spans.jsonl'
    SPANS_SUB_DIRECTORY = 'citation/corpus/spans'

    def get_spans_filename_suffix(self) -> Optional[str]:
        return CitationModelTrainingDataGenerator.SPANS_FILENAME_SUFFIX

    def get_spans_sub_directory(self) -> Optional[str]:
        return CitationModelTrainingDataGenerator.SPANS_SUB_DIRECTORY

    def get_main_model(self, document_context: TrainingDataDocumentContext) -> Model:
        return document_context.fulltext_models.citation_model

    def post_process_jats_labels(
        self,
        model_data_list: Sequence[LabeledLayoutModelData]
    ) -> Sequence[LabeledLayoutModelData]:
        return split_page_spans_before_a_second_range(
            join_page_ranges_at_the_dash(model_data_list)
        )

    def get_quality_label_counts(
        self,
        model_data_list_list: Sequence[Sequence[LayoutModelData]],
        document_context: TrainingDataDocumentContext
    ) -> Optional[Dict[str, Dict[str, int]]]:
        # Every <bibl> is its own training sequence, so this model's entity count
        # cannot change again after the TEI; which labels are marked can.
        if not document_context.jats_reference_sub_field_names:
            return None
        return count_citation_labels(
            document_context.jats_reference_sub_field_names,
            model_data_list_list
        )

    def get_quality_number_counts(
        self,
        model_data_list_list: Sequence[Sequence[LayoutModelData]],
        document_context: TrainingDataDocumentContext
    ) -> Optional[Dict[str, Dict[str, int]]]:
        annotated = document_context.jats_annotated_document
        if annotated is None or not document_context.jats_reference_sub_field_texts:
            return None
        return count_citation_numbers(
            document_context.jats_reference_sub_field_texts,
            annotated,
            model_data_list_list
        )

    def get_quality_numbers_apart_count(
        self,
        model_data_list_list: Sequence[Sequence[LayoutModelData]]
    ) -> Optional[int]:
        return count_references_with_numbers_apart(model_data_list_list)

    def get_quality_references(
        self,
        model_data_list_list: Sequence[Sequence[LayoutModelData]],
        document_context: TrainingDataDocumentContext
    ) -> Optional[List[ReferenceConfidence]]:
        annotated = document_context.jats_annotated_document
        if annotated is None or not document_context.jats_reference_sub_field_texts:
            return None
        return get_reference_confidences(
            model_data_list_list,
            annotated,
            document_context.jats_reference_sub_field_texts,
            document_context.jats_reference_surnames,
            document_context.reference_link_texts,
        )

    def get_jats_label_fn(self) -> Optional[JatsLabelFn]:
        previous_identifier: Optional[Tuple[int, Optional[str]]] = None

        def fn(
            annotated: JatsAnnotatedLayoutDocument,
            _seg_labels: Dict[int, str],
            md: LayoutModelData,
        ) -> Optional[str]:
            nonlocal previous_identifier
            token = md.layout_token
            if not token:
                return None
            sub_field = annotated.get_token_sub_field(token)
            label = CITATION_LABEL_BY_SUB_FIELD.get(sub_field or '') if sub_field else None
            if label != IDENTIFIER_LABEL:
                previous_identifier = None
                return label
            # Identifiers of different kinds share one label, so without a B- prefix a DOI
            # directly followed by a PMID would be written as a single <idno>, and typed as
            # one identifier whose value carries both.
            identifier = (annotated.get_token_instance(token), sub_field)
            is_new_identifier = (
                previous_identifier is not None
                and previous_identifier[0] == identifier[0]
                and previous_identifier[1] != identifier[1]
            )
            previous_identifier = identifier
            return 'B-' + label if is_new_identifier else label
        return fn

    def iter_model_layout_documents(
        self,
        layout_document: LayoutDocument,
        document_context: TrainingDataDocumentContext
    ) -> Iterable[LayoutDocument]:
        segmentation_label_result = get_segmentation_label_result(
            layout_document,
            document_context=document_context
        )
        references_layout_document = segmentation_label_result.get_filtered_document_by_label(
            '<references>'
        ).remove_empty_blocks()
        annotated = document_context.jats_annotated_document
        if annotated is not None:
            return _split_references_by_jats_instance(
                references_layout_document,
                annotated,
                jats_seg_labels=document_context.jats_segmentation_labels,
            )
        # Fallback: reference segmenter model
        reference_segmenter_model = document_context.fulltext_models.reference_segmenter_model
        reference_segmenter_labeled_layout_tokens = (
            get_labeled_layout_tokens_for_model_and_layout_document(
                model=reference_segmenter_model,
                layout_document=references_layout_document,
                document_context=document_context
            )
        )
        raw_reference_text_list = [
            raw_reference_text
            for raw_reference in SemanticMixedContentWrapper(list(
                reference_segmenter_model.iter_semantic_content_for_labeled_layout_tokens(
                    reference_segmenter_labeled_layout_tokens
                )
            )).iter_by_type(SemanticRawReference)
            for raw_reference_text in raw_reference.iter_by_type(SemanticRawReferenceText)
        ]
        LOGGER.info('raw_reference_text_list count: %d', len(raw_reference_text_list))
        if not raw_reference_text_list:
            return []
        return [
            LayoutDocument.for_blocks(
                list(semantic_raw_reference_text.iter_blocks())
            )
            for semantic_raw_reference_text in raw_reference_text_list
        ]


def _select_generators(
    enabled_models: Optional[frozenset],
) -> List['AbstractModelTrainingDataGenerator']:
    all_gens: List[AbstractModelTrainingDataGenerator] = [
        SegmentationModelTrainingDataGenerator(),
        HeaderModelTrainingDataGenerator(),
        AffiliationAddressModelTrainingDataGenerator(),
        NameHeaderModelTrainingDataGenerator(),
        FullTextModelTrainingDataGenerator(),
        FigureModelTrainingDataGenerator(),
        TableModelTrainingDataGenerator(),
        ReferenceSegmenterModelTrainingDataGenerator(),
        CitationModelTrainingDataGenerator(),
        NameCitationModelTrainingDataGenerator(),
    ]
    if enabled_models is None:
        return all_gens
    selected = [g for g in all_gens if g.model_name in enabled_models]
    LOGGER.info('enabled models: %s', sorted(enabled_models))
    return selected


def get_enabled_model_names(enabled_models: Optional[frozenset]) -> List[str]:
    return [
        training_data_generator.model_name
        for training_data_generator in _select_generators(enabled_models)
    ]


class JatsAnnotationResult(NamedTuple):
    status: str
    annotated_document: Optional[JatsAnnotatedLayoutDocument] = None
    reference_sub_field_names: Sequence[FrozenSet[str]] = ()
    reference_sub_field_texts: Sequence[Mapping[str, str]] = ()
    reference_surnames: Sequence[Sequence[str]] = ()
    declared_field_counts: Optional[Mapping[str, int]] = None

    @property
    def reference_count(self) -> Optional[int]:
        if self.status != JatsStatus.OK:
            return None
        return len(self.reference_sub_field_names)


def _build_jats_annotations(
    layout_document: LayoutDocument,
    jats_xml_filename: str,
) -> JatsAnnotationResult:
    try:
        with auto_download_input_file(jats_xml_filename, auto_decompress=True) as local_xml:
            root = etree.parse(local_xml).getroot()
    except etree.XMLSyntaxError:
        LOGGER.warning('JATS XML could not be parsed: %r', jats_xml_filename, exc_info=True)
        return JatsAnnotationResult(status=JatsStatus.UNPARSABLE)
    except Exception:  # pylint: disable=broad-except
        LOGGER.warning('Failed to load JATS XML: %r', jats_xml_filename, exc_info=True)
        return JatsAnnotationResult(status=JatsStatus.UNREADABLE)
    field_values = list(JatsFieldExtractor().iter_field_values(root))
    LOGGER.debug('JATS field values count: %d', len(field_values))
    declared_field_counts: Dict[str, int] = {}
    for field_value in field_values:
        if field_value.sub_field_name is not None:
            continue
        declared_field_counts[field_value.field_name] = (
            declared_field_counts.get(field_value.field_name, 0) + 1
        )
    return JatsAnnotationResult(
        status=JatsStatus.OK,
        annotated_document=LayoutDocumentJatsAligner().align(layout_document, field_values),
        reference_sub_field_names=list(iter_reference_sub_field_names(root)),
        reference_sub_field_texts=list(iter_reference_sub_field_texts(root)),
        reference_surnames=list(iter_reference_surnames(root)),
        declared_field_counts=declared_field_counts,
    )


def _get_document_quality_record(
    document_context: TrainingDataDocumentContext,
    jats_result: JatsAnnotationResult,
    model_records: Sequence[ModelQualityRecord],
) -> DocumentQualityRecord:
    annotated_document = jats_result.annotated_document
    return DocumentQualityRecord(
        document_id=document_context.source_name,
        source_filename=document_context.source_filename,
        jats=JatsQualityRecord(
            status=jats_result.status,
            reference_count=jats_result.reference_count,
            aligned_reference_count=(
                annotated_document.get_aligned_instance_count(JatsFieldNames.REFERENCE)
                if annotated_document is not None
                else None
            ),
        ),
        models=model_records,
    )


def generate_training_data_for_layout_document(  # pylint: disable=too-many-locals
    layout_document: LayoutDocument,
    *,
    output_path: str,
    source_filename: str,
    document_features_context: DocumentFeaturesContext,
    fulltext_models: FullTextModels,
    use_model: bool,
    use_directory_structure: bool,
    gzip_enabled: bool = False,
    jats_xml_filename: Optional[str] = None,
    enabled_models: Optional[frozenset] = None,
    fulltext_processor_config: FullTextProcessorConfig = FullTextProcessorConfig(),
    reference_link_texts: Sequence[str] = (),
) -> DocumentQualityRecord:
    jats_result = JatsAnnotationResult(status=JatsStatus.MISSING)
    jats_seg_labels: Optional[Dict[int, str]] = None
    if jats_xml_filename:
        jats_result = _build_jats_annotations(layout_document, jats_xml_filename)
        if jats_result.annotated_document:
            jats_seg_labels = SegmentationLabelDeriver().derive_labels(
                layout_document, jats_result.annotated_document
            )
            # The region says which lines the reference list is printed on, and it
            # is derived from the alignment rather than given to it, so a reference
            # the first pass broke on can only be looked for once it exists.  The
            # labels are derived again afterwards over what the second pass placed.
            extended = extend_partial_reference_matches(
                jats_result.annotated_document,
                layout_document,
                region_line_ids={
                    line_id for line_id, label in jats_seg_labels.items()
                    if label == '<references>'
                },
            )
            if extended:
                LOGGER.debug('extended partial references: %r', extended)
                jats_seg_labels = SegmentationLabelDeriver().derive_labels(
                    layout_document, jats_result.annotated_document
                )
            LOGGER.debug(
                'JATS coverage ratio: %.2f',
                jats_result.annotated_document.coverage_ratio()
            )
    document_context = TrainingDataDocumentContext(
        output_path=output_path,
        source_filename=source_filename,
        document_features_context=document_features_context,
        fulltext_models=fulltext_models,
        use_model=use_model,
        use_directory_structure=use_directory_structure,
        model_result_cache=ModelResultCache(),
        gzip_enabled=gzip_enabled,
        fulltext_processor_config=fulltext_processor_config,
        jats_annotated_document=jats_result.annotated_document,
        jats_segmentation_labels=jats_seg_labels,
        jats_reference_sub_field_names=jats_result.reference_sub_field_names,
        jats_reference_sub_field_texts=jats_result.reference_sub_field_texts,
        jats_reference_surnames=jats_result.reference_surnames,
        jats_declared_field_counts=jats_result.declared_field_counts,
        reference_link_texts=reference_link_texts,
    )
    return _get_document_quality_record(
        document_context=document_context,
        jats_result=jats_result,
        model_records=[
            training_data_generator.generate_data_for_layout_document(
                layout_document=layout_document,
                document_context=document_context
            )
            for training_data_generator in _select_generators(enabled_models)
        ],
    )


def get_layout_document_for_source_filename(
    source_filename: str,
    sciencebeam_parser: ScienceBeamParser,
) -> LayoutDocument:
    with sciencebeam_parser.get_new_session() as session:
        with auto_download_input_file(
            source_filename,
            auto_decompress=True
        ) as local_source_filename:
            source = session.get_source(
                local_source_filename, MediaTypes.PDF,
                source_name=source_filename
            )
            layout_document = source.get_layout_document()
            return layout_document


def _find_jats_xml_for_source(
    source_filename: str,
    xml_file_list: Sequence[str],
) -> Optional[str]:
    """Find the XML file whose stem matches the PDF stem, stripping compound extensions."""
    source_stem = os.path.splitext(os.path.basename(source_filename))[0]
    for xml_filename in xml_file_list:
        xml_stem = os.path.basename(xml_filename)
        while True:
            xml_stem, ext = os.path.splitext(xml_stem)
            if xml_stem == source_stem:
                return xml_filename
            if not ext:
                break
    return None


def generate_training_data_for_source_filename(
    source_filename: str,
    *,
    output_path: str,
    sciencebeam_parser: ScienceBeamParser,
    use_model: bool,
    use_directory_structure: bool,
    gzip_enabled: bool,
    xml_file_list: Optional[Sequence[str]] = None,
    enabled_models: Optional[frozenset] = None,
    reference_link_texts: Sequence[str] = (),
) -> DocumentQualityRecord:
    LOGGER.debug('use_model: %r', use_model)
    layout_document = get_layout_document_for_source_filename(
        source_filename,
        sciencebeam_parser=sciencebeam_parser
    )
    jats_xml_filename: Optional[str] = None
    if xml_file_list:
        jats_xml_filename = _find_jats_xml_for_source(source_filename, xml_file_list)
        if jats_xml_filename:
            LOGGER.info('Using JATS XML: %r', jats_xml_filename)
        else:
            LOGGER.warning('No matching JATS XML found for: %r', source_filename)
    return generate_training_data_for_layout_document(
        layout_document=layout_document,
        output_path=output_path,
        source_filename=source_filename,
        document_features_context=DocumentFeaturesContext(
            sciencebeam_parser.app_features_context
        ),
        fulltext_models=sciencebeam_parser.fulltext_models,
        use_model=use_model,
        use_directory_structure=use_directory_structure,
        gzip_enabled=gzip_enabled,
        jats_xml_filename=jats_xml_filename,
        enabled_models=enabled_models,
        fulltext_processor_config=sciencebeam_parser.fulltext_processor_config,
        reference_link_texts=reference_link_texts,
    )


def get_source_file_list_or_fail(
    source_path_patterns: Union[str, Sequence[str]]
) -> Sequence[str]:
    if isinstance(source_path_patterns, str):
        source_path_patterns = [source_path_patterns]
    source_file_list: List[str] = []
    for source_path_pattern in source_path_patterns:
        source_file_list.extend(glob(source_path_pattern))
    if not source_file_list:
        raise FileNotFoundError(
            'no files found for file pattern(s): %r' % list(source_path_patterns)
        )
    return source_file_list


def _format_eta(seconds: float) -> str:
    if seconds >= 3600:
        return f'{seconds / 3600:.1f}h'
    if seconds >= 60:
        return f'{int(seconds) // 60}m{int(seconds) % 60:02d}s'
    return f'{seconds:.0f}s'


class _Progress:
    def __init__(self, total: int) -> None:
        self.total = total
        self.n_ok = 0
        self.n_err = 0
        self._t_start = time.monotonic()

    @property
    def completed(self) -> int:
        return self.n_ok + self.n_err

    def record(self, source_filename: str, ok: bool, elapsed_s: float) -> None:
        if ok:
            self.n_ok += 1
        else:
            self.n_err += 1
        elapsed_total = time.monotonic() - self._t_start
        done = self.completed
        rate = done / elapsed_total if elapsed_total > 0 else 0.0
        remaining = self.total - done
        eta = _format_eta(remaining / rate) if rate > 0 else '?'
        status = 'ok' if ok else 'err'
        LOGGER.info(
            '[%d/%d] %s %s %.1fs | %.2f doc/s | ~%s left',
            done, self.total,
            os.path.basename(source_filename), status, elapsed_s, rate, eta,
        )


# Module-level worker state, initialised once per worker process.
_worker_sciencebeam_parser: Optional[ScienceBeamParser] = None


def log_generation_config(
    config: AppConfig,
    enabled_models: Optional[frozenset]
) -> None:
    """State what the run generates under, per model, rather than only the profile's name.

    The profile decides both the feature configuration a generator builds its
    rows with and the models `--use-model` would pre-annotate with, and a corpus
    is only reproducible if the run said which.

    Reported after resolution, because the top-level `models:` block is not what
    the parser uses and reporting it would describe a configuration that never
    ran.
    """
    LOGGER.info('generation profile: %s', config.get_active_profile_name())
    for model_name in get_enabled_model_names(enabled_models):
        LOGGER.info('  %s: %r', model_name, get_generation_model_config(config, model_name))


def _worker_init(profile_name: Optional[str] = None) -> None:
    global _worker_sciencebeam_parser  # pylint: disable=global-statement
    config = get_generation_config(profile_name)
    _worker_sciencebeam_parser = ScienceBeamParser.from_config(config)


def _worker_process(kwargs: dict) -> Optional[DocumentQualityRecord]:
    """Return the document's quality record, or None if it failed."""
    assert _worker_sciencebeam_parser is not None
    try:
        return generate_training_data_for_source_filename(
            kwargs['source_filename'],
            output_path=kwargs['output_path'],
            sciencebeam_parser=_worker_sciencebeam_parser,
            use_model=kwargs['use_model'],
            use_directory_structure=kwargs['use_directory_structure'],
            gzip_enabled=kwargs['gzip_enabled'],
            xml_file_list=kwargs['xml_file_list'],
            enabled_models=kwargs['enabled_models'],
            reference_link_texts=kwargs['reference_link_texts'],
        )
    except Exception:  # pylint: disable=broad-except
        LOGGER.exception('Failed to process %r', kwargs['source_filename'])
        return None


class _WorkerResult(NamedTuple):
    record: Optional[DocumentQualityRecord]
    status: str

    @staticmethod
    def for_worker_return(
        record: Optional[DocumentQualityRecord]
    ) -> '_WorkerResult':
        """A worker that returned nothing failed; anything else returned its record."""
        return _WorkerResult(
            record,
            DocumentStatus.OK if record is not None else DocumentStatus.ERROR
        )

    @property
    def ok(self) -> bool:
        return self.record is not None


def _get_worker_result(
    async_result,
    source_filename: str,
    document_timeout: int,
) -> _WorkerResult:
    try:
        return _WorkerResult.for_worker_return(
            async_result.get(timeout=document_timeout or None)
        )
    except multiprocessing.TimeoutError:
        LOGGER.warning(
            'Document exceeded %ds timeout, skipping: %r',
            document_timeout, source_filename,
        )
        return _WorkerResult(None, DocumentStatus.TIMEOUT)
    except Exception:  # pylint: disable=broad-except
        LOGGER.exception('Failed to process %r', source_filename)
        return _WorkerResult(None, DocumentStatus.ERROR)


def _write_quality_record(
    quality_writer: Optional[QualityRecordWriter],
    source_filename: str,
    worker_result: _WorkerResult,
) -> None:
    """Record the document, standing in a failed record when the worker returned none."""
    if quality_writer is None:
        return
    record = worker_result.record
    if record is None:
        record = get_failed_document_quality_record(
            source_filename=source_filename,
            document_id=os.path.splitext(os.path.basename(source_filename))[0],
            status=worker_result.status,
        )
    quality_writer.write(record)


def _run_serial(
    source_file_list: Sequence[str],
    output_path: str,
    args: argparse.Namespace,
    xml_file_list: Optional[Sequence[str]],
    progress: '_Progress',
    document_timeout: int = 0,
    quality_writer: Optional[QualityRecordWriter] = None,
) -> None:
    """Run documents sequentially.

    When document_timeout == 0: runs inline in the current process.  This
    avoids subprocess-spawn overhead and works correctly with test mocks on
    platforms that use the 'spawn' start method (e.g. macOS).

    When document_timeout > 0: uses multiprocessing.Pool so that
    pool.terminate() can kill a worker stuck inside a C extension
    (signal.alarm cannot interrupt C code).  The pool is recreated after
    each timeout so subsequent documents can run.
    """
    common_kwargs = {
        'output_path': output_path,
        'use_model': args.use_model,
        'use_directory_structure': args.use_directory_structure,
        'gzip_enabled': args.gzip,
        'xml_file_list': xml_file_list,
        'enabled_models': args.enabled_models,
        'reference_link_texts': args.reference_link_texts,
    }

    if document_timeout == 0:
        # No timeout needed — run inline without spawning a subprocess.
        _worker_init(args.profile)
        for source_filename in source_file_list:
            kwargs = {'source_filename': source_filename, **common_kwargs}
            t0 = time.monotonic()
            worker_result = _WorkerResult.for_worker_return(_worker_process(kwargs))
            _write_quality_record(quality_writer, source_filename, worker_result)
            progress.record(
                source_filename, ok=worker_result.ok, elapsed_s=time.monotonic() - t0
            )
        return

    # pylint: disable-next=consider-using-with
    pool = multiprocessing.Pool(1, initializer=_worker_init, initargs=(args.profile,))
    try:
        for source_filename in source_file_list:
            kwargs = {'source_filename': source_filename, **common_kwargs}
            t0 = time.monotonic()
            async_result = pool.apply_async(_worker_process, (kwargs,))
            worker_result = _get_worker_result(
                async_result, source_filename, document_timeout
            )
            if worker_result.status == DocumentStatus.TIMEOUT:
                # The worker may still be stuck inside a C extension.
                pool.terminate()
                pool.join()
                # pylint: disable-next=consider-using-with
                pool = multiprocessing.Pool(
                    1, initializer=_worker_init, initargs=(args.profile,)
                )
            _write_quality_record(quality_writer, source_filename, worker_result)
            progress.record(
                source_filename, ok=worker_result.ok, elapsed_s=time.monotonic() - t0
            )
    finally:
        pool.close()
        pool.join()


def _run_parallel_workers(
    source_file_list: Sequence[str],
    output_path: str,
    args: argparse.Namespace,
    xml_file_list: Optional[Sequence[str]],
    progress: '_Progress',
    num_workers: int,
    document_timeout: int = 0,
    quality_writer: Optional[QualityRecordWriter] = None,
) -> None:
    """Process documents in parallel using a multiprocessing.Pool.

    All documents are submitted upfront so workers stay busy.  Results are
    collected in submission order; pool.terminate() at the end kills any worker
    that is still stuck in a C extension after its timeout.
    """
    common_kwargs = {
        'output_path': output_path,
        'use_model': args.use_model,
        'use_directory_structure': args.use_directory_structure,
        'gzip_enabled': args.gzip,
        'xml_file_list': xml_file_list,
        'enabled_models': args.enabled_models,
        'reference_link_texts': args.reference_link_texts,
    }
    # pylint: disable-next=consider-using-with
    pool = multiprocessing.Pool(
        num_workers, initializer=_worker_init, initargs=(args.profile,)
    )
    work = [
        (sf, pool.apply_async(_worker_process, ({'source_filename': sf, **common_kwargs},)))
        for sf in source_file_list
    ]
    try:
        for source_filename, async_result in work:
            t0 = time.monotonic()
            worker_result = _get_worker_result(
                async_result, source_filename, document_timeout
            )
            _write_quality_record(quality_writer, source_filename, worker_result)
            progress.record(
                source_filename, ok=worker_result.ok, elapsed_s=time.monotonic() - t0
            )
    finally:
        pool.terminate()
        pool.join()


def run(args: argparse.Namespace):
    LOGGER.info('args: %r', args)
    source_file_list = get_source_file_list_or_fail(args.source_path)
    if args.limit:
        source_file_list = source_file_list[:args.limit]
    LOGGER.info('source files: %d', len(source_file_list))
    output_path = args.output_path
    LOGGER.info('output_path: %r', output_path)
    xml_file_list: Optional[Sequence[str]] = None
    if args.source_xml_path:
        xml_file_list = list(glob(args.source_xml_path))
        LOGGER.info('JATS XML files: %d', len(xml_file_list))
    args.enabled_models = frozenset(args.models) if args.models else None
    log_generation_config(get_generation_config(args.profile), args.enabled_models)
    # Note: creating the directory may not be necessary, but provides early feedback
    makedirs(output_path, exist_ok=True)
    total = len(source_file_list)
    progress = _Progress(total)
    num_workers = getattr(args, 'num_workers', 1)
    document_timeout: int = getattr(args, 'document_timeout', 0)

    with QualityRecordWriter(
        output_path,
        model_names=get_enabled_model_names(args.enabled_models),
        use_directory_structure=args.use_directory_structure,
    ) as quality_writer:
        if num_workers > 1:
            _run_parallel_workers(
                source_file_list, output_path, args, xml_file_list, progress, num_workers,
                document_timeout=document_timeout,
                quality_writer=quality_writer,
            )
        else:
            _run_serial(
                source_file_list, output_path, args, xml_file_list, progress,
                document_timeout=document_timeout,
                quality_writer=quality_writer,
            )
        LOGGER.info('quality records written: %d', quality_writer.written_count)

    if progress.n_err:
        LOGGER.warning('%d/%d documents failed', progress.n_err, total)
    LOGGER.info('Done. Processed %d/%d documents.', progress.n_ok, total)


def main(argv: Optional[List[str]] = None):
    LOGGER.debug('argv: %r', argv)
    args = parse_args(argv)
    if args.debug:
        # Only enable DEBUG for the training CLI itself.  Library loggers
        # (model inference, aligner per-field traces) stay at INFO to avoid
        # flooding the output with thousands of internal messages.
        logging.getLogger(__name__).setLevel('DEBUG')
        logging.getLogger('sciencebeam_parser.training').setLevel('DEBUG')
    run(args)


if __name__ == '__main__':
    logging.basicConfig(level='INFO')

    main()
