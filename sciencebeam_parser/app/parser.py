import logging
import os
from contextlib import ExitStack
from dataclasses import dataclass, replace as dataclass_replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import List, Optional, Sequence, Set
from zipfile import ZipFile

from lxml import etree

from sciencebeam_trainer_delft.utils.download_manager import DownloadManager

from sciencebeam_parser.app.context import AppContext
from sciencebeam_parser.app.profiles import (
    DEFAULT_MAX_LOADED_MODELS,
    ProfileBundle,
    ProfileRegistry,
    get_selectable_profile_names
)
from sciencebeam_parser.config.config import AppConfig, get_download_dir
from sciencebeam_parser.external.pdfalto.wrapper import (
    DEFAULT_PDFALTO_FILES_LIMIT,
    DEFAULT_PDFALTO_MEMORY_LIMIT_MB,
    DEFAULT_PDFALTO_TIMEOUT_SECONDS,
    DEFAULT_PDFALTO_VECTOR_LIMIT,
    PdfAltoWrapper,
    get_annotation_xml_path,
    get_default_pdfalto_binary_path
)
from sciencebeam_parser.external.pdfalto.parser import (
    get_layout_document_with_links,
    parse_alto_annotations_root,
    parse_alto_root
)
from sciencebeam_parser.external.pdfium.renderer import (
    DEFAULT_MAX_RENDER_WORKERS,
    DEFAULT_RENDER_TIMEOUT,
    PdfRenderWorkerPool
)
from sciencebeam_parser.external.wapiti.wrapper import LazyWapitiBinaryWrapper
from sciencebeam_parser.lookup.loader import load_lookup_from_config
from sciencebeam_parser.lookup.phrase_match import (
    SequencePhraseMatch,
    load_phrase_match_from_paths
)
from sciencebeam_parser.models.data import AppFeaturesContext
from sciencebeam_parser.document.layout_document import (
    LayoutDocument,
    LayoutDocumentTooLargeError
)
from sciencebeam_parser.document.semantic_document import (
    SemanticDocument,
    SemanticGraphic
)
from sciencebeam_parser.document.tei.attribution import DocumentAttribution
from sciencebeam_parser.document.tei_document import get_tei_for_semantic_document
from sciencebeam_parser.processors.fulltext.models import FullTextModels
from sciencebeam_parser.transformers.doc_converter_wrapper import DocConverterWrapper
from sciencebeam_parser.transformers.tei_to_jats import TeiToJatsConverter
from sciencebeam_parser.utils.download import (
    ReadOnlyAwareDownloadManager,
    download_with_zip_path_support
)
from sciencebeam_parser.utils.lazy import LazyLoaded
from sciencebeam_parser.utils.media_types import (
    MediaTypes
)
from sciencebeam_parser.utils.telemetry import span
from sciencebeam_parser.utils.xml_serialization import serialize_xml_to_file
from sciencebeam_parser.utils.text import normalize_text
from sciencebeam_parser.utils.tokenizer import get_tokenized_tokens
from sciencebeam_parser.processors.fulltext.api import (
    FullTextProcessor,
    FullTextProcessorConfig,
    FullTextProcessorDocumentContext
)


LOGGER = logging.getLogger(__name__)


TEMP_ALTO_XML_FILENAME = 'temp.lxml'


DOC_TO_PDF_SUPPORTED_MEDIA_TYPES = {
    MediaTypes.DOCX,
    MediaTypes.DOTX,
    MediaTypes.DOC,
    MediaTypes.RTF
}


JATS_MEDIA_TYPES = {MediaTypes.JATS_XML, MediaTypes.JATS_ZIP}
ASSET_ZIP_MEDIA_TYPES = {MediaTypes.TEI_ZIP, MediaTypes.JATS_ZIP}


TEI_XML_ZIP_ENTRY_NAME = 'tei.xml'
JATS_XML_ZIP_ENTRY_NAME = 'jats.xml'

ZIP_ENTRY_NAME_BY_MEDIA_TYPE = {
    MediaTypes.TEI_ZIP: TEI_XML_ZIP_ENTRY_NAME,
    MediaTypes.JATS_ZIP: JATS_XML_ZIP_ENTRY_NAME
}


LAYOUT_DOCUMENT_CONFIG_KEY = 'layout_document'


def get_configured_limit(
    config_section: dict,
    key: str,
    default: Optional[int]
) -> Optional[int]:
    """The configured ceiling, or `None` where the configuration lifts it."""
    value = config_section.get(key, default)
    return int(value) if value else None


@dataclass(frozen=True)
class LayoutDocumentLimits:
    max_block_count: Optional[int] = None
    max_token_count: Optional[int] = None

    @staticmethod
    def from_app_config(config: AppConfig) -> 'LayoutDocumentLimits':
        """The limits the configuration gives, each `None` where it gives none."""
        limits_config = config.get(LAYOUT_DOCUMENT_CONFIG_KEY) or {}
        max_block_count = limits_config.get('max_block_count')
        max_token_count = limits_config.get('max_token_count')
        return LayoutDocumentLimits(
            max_block_count=int(max_block_count) if max_block_count else None,
            max_token_count=int(max_token_count) if max_token_count else None
        )


def normalize_and_tokenize_text(text: str) -> List[str]:
    return get_tokenized_tokens(
        normalize_text(text),
        keep_whitespace=True
    )


class TokenCountingTokenizer:
    """Tokenizes text, refusing the document once it has produced too many tokens."""

    def __init__(self, max_token_count: int):
        self.max_token_count = max_token_count
        self.token_count = 0

    def __call__(self, text: str) -> List[str]:
        token_texts = normalize_and_tokenize_text(text)
        self.token_count += sum(1 for token_text in token_texts if token_text.strip())
        if self.token_count > self.max_token_count:
            raise LayoutDocumentTooLargeError(
                'document has more than %d layout tokens' % self.max_token_count
            )
        return token_texts


def normalize_layout_document(
    layout_document: LayoutDocument,
    max_token_count: Optional[int] = None,
    **kwargs
) -> LayoutDocument:
    return (
        layout_document
        .retokenize(tokenize_fn=(
            TokenCountingTokenizer(max_token_count)
            if max_token_count
            else normalize_and_tokenize_text
        ))
        .remove_empty_blocks(**kwargs)
    )


def get_normalized_layout_document_for_alto_root(
    root: etree.ElementBase,
    limits: 'LayoutDocumentLimits',
    **kwargs
) -> LayoutDocument:
    return normalize_layout_document(
        parse_alto_root(root, max_block_count=limits.max_block_count),
        max_token_count=limits.max_token_count,
        **kwargs
    )


def _load_phrase_match_from_config(
    lookup_config: Optional[dict],
    download_manager: DownloadManager
) -> Optional[SequencePhraseMatch]:
    paths = (lookup_config or {}).get('paths', [])
    return load_phrase_match_from_paths([
        download_manager.download_if_url(path) for path in paths
    ])


def load_app_features_context(
    config: AppConfig,
    download_manager: DownloadManager
):
    lookup_config = config.get('lookup', {})
    return AppFeaturesContext(
        country_lookup=load_lookup_from_config(
            config.get('lookup', {}).get('country'),
            download_manager=download_manager
        ),
        first_name_lookup=load_lookup_from_config(
            config.get('lookup', {}).get('first_name'),
            download_manager=download_manager
        ),
        last_name_lookup=load_lookup_from_config(
            config.get('lookup', {}).get('last_name'),
            download_manager=download_manager
        ),
        common_name_lookup=load_lookup_from_config(
            config.get('lookup', {}).get('common_name'),
            download_manager=download_manager
        ),
        location_name_phrase_match=_load_phrase_match_from_config(
            lookup_config.get('location_name'), download_manager
        ),
        journal_name_phrase_match=_load_phrase_match_from_config(
            lookup_config.get('journal_name'), download_manager
        ),
        conference_name_phrase_match=_load_phrase_match_from_config(
            lookup_config.get('conference_name'), download_manager
        ),
        publisher_name_phrase_match=_load_phrase_match_from_config(
            lookup_config.get('publisher_name'), download_manager
        ),
        collaboration_name_phrase_match=_load_phrase_match_from_config(
            lookup_config.get('collaboration_name'), download_manager
        )
    )


def create_asset_zip_for_semantic_document(
    zip_filename: str,
    semantic_document: SemanticDocument,
    relative_xml_filename: str,
    local_xml_filename: str
):
    semantic_graphic_list = list(semantic_document.iter_by_type_recursively(
        SemanticGraphic
    ))
    LOGGER.debug('semantic_graphic_list: %r', semantic_graphic_list)
    with ZipFile(zip_filename, 'w') as zip_file:
        zip_file.write(
            local_xml_filename,
            relative_xml_filename
        )
        for semantic_graphic in semantic_graphic_list:
            assert semantic_graphic.relative_path, \
                "graphic relative_path missing, ensure extract.graphic_assets was enabled"
            layout_graphic = semantic_graphic.layout_graphic
            assert layout_graphic
            assert layout_graphic.local_file_path
            zip_file.write(
                layout_graphic.local_file_path,
                semantic_graphic.relative_path
            )
    LOGGER.debug('response_content (bytes): %d', Path(zip_filename).stat().st_size)


@dataclass
class DocumentRequestParameters:
    first_page: Optional[int] = None
    last_page: Optional[int] = None


class ScienceBeamParserError(RuntimeError):
    pass


class BadRequestScienceBeamParserError(ScienceBeamParserError):
    pass


class UnsupportedRequestMediaTypeScienceBeamParserError(BadRequestScienceBeamParserError):
    pass


class UnsupportedResponseMediaTypeScienceBeamParserError(BadRequestScienceBeamParserError):
    pass


class ScienceBeamBaseParser:
    """The part of parsing a document that no profile changes, plus a way to ask.

    Everything built here is built once and shared by every profile, which is
    what `AppConfig.validate_profiles` makes safe: none of it is keyed on the
    configuration it came from, so a profile able to change it would be served
    silently from the wrong one. What a profile does decide -- the models and the
    processor config -- comes from `profile_registry` instead.
    """

    def __init__(
        self,
        config: AppConfig,
        base_config: Optional[AppConfig] = None,
        default_profile_name: Optional[str] = None,
        selectable_profile_names: Optional[Sequence[str]] = None
    ):
        self.config = config
        self.download_manager = ReadOnlyAwareDownloadManager(
            download_dir=get_download_dir(config)
        )
        # A configured path (local, URL, or `archive.zip!/inner/path`) overrides the
        # executable bundled with the `pdfalto` wheel.
        pdfalto_config = config['pdfalto']
        configured_pdfalto_path = pdfalto_config.get('path')
        self.pdfalto_wrapper = PdfAltoWrapper(
            download_with_zip_path_support(self.download_manager, configured_pdfalto_path)
            if configured_pdfalto_path
            else get_default_pdfalto_binary_path(),
            timeout_seconds=pdfalto_config.get(
                'timeout_seconds', DEFAULT_PDFALTO_TIMEOUT_SECONDS
            ),
            memory_limit_mb=get_configured_limit(
                pdfalto_config, 'memory_limit_mb', DEFAULT_PDFALTO_MEMORY_LIMIT_MB
            ),
            files_limit=get_configured_limit(
                pdfalto_config, 'files_limit', DEFAULT_PDFALTO_FILES_LIMIT
            ),
            vector_limit=get_configured_limit(
                pdfalto_config, 'vector_limit', DEFAULT_PDFALTO_VECTOR_LIMIT
            )
        )
        self.pdfalto_wrapper.ensure_executable()
        self.layout_document_limits = LayoutDocumentLimits.from_app_config(config)
        self.app_context = AppContext(
            app_config=config,
            download_manager=self.download_manager,
            lazy_wapiti_binary_wrapper=LazyWapitiBinaryWrapper(
                install_url=config.get('wapiti', {}).get('install_source'),
                download_manager=self.download_manager
            )
        )
        if base_config is None:
            base_config = config
        base_config.validate_profiles()
        if default_profile_name is None:
            default_profile_name = config.get_active_profile_name()
        if selectable_profile_names is None:
            selectable_profile_names = get_selectable_profile_names(
                config, default_profile_name
            )
        self.profile_registry = ProfileRegistry(
            base_config=base_config,
            app_context=self.app_context,
            default_profile_name=default_profile_name,
            selectable_profile_names=selectable_profile_names,
            max_models=config.get('max_loaded_models', DEFAULT_MAX_LOADED_MODELS)
        )
        self.render_worker_pool = PdfRenderWorkerPool(
            config.get('max_render_workers', DEFAULT_MAX_RENDER_WORKERS),
            timeout=config.get('render_timeout', DEFAULT_RENDER_TIMEOUT)
        )
        LOGGER.info(
            'default profile: %r, selectable: %r',
            default_profile_name, self.profile_registry.get_available_profile_names()
        )
        # Built here rather than on first use, so a `models:` the process cannot
        # serve is a failure to start rather than a failure to answer.
        default_bundle = self.profile_registry.get_default_bundle()
        if config.get('preload_on_startup'):
            # The bundle a request for the default profile is served, rather than a
            # copy of it -- otherwise the first request reloads what this warmed.
            default_bundle.preload()
        self.app_features_context = load_app_features_context(
            config,
            download_manager=self.download_manager
        )
        self.tei_to_jats_converter = TeiToJatsConverter.from_config(config)
        self.doc_to_pdf_enabled = config.get('doc_to_pdf', {}).get('enabled', True)
        self.doc_to_pdf_convert_parameters = config.get('doc_to_pdf', {}).get('convert', {})
        self.doc_converter_wrapper = DocConverterWrapper(
            **config.get('doc_to_pdf', {}).get('listener', {})
        )

    @property
    def default_profile_bundle(self) -> ProfileBundle:
        return self.profile_registry.get_default_bundle()

    @property
    def fulltext_models(self) -> FullTextModels:
        return self.default_profile_bundle.fulltext_models

    @property
    def fulltext_processor_config(self) -> FullTextProcessorConfig:
        return self.default_profile_bundle.fulltext_processor_config

    @property
    def document_attribution(self) -> DocumentAttribution:
        return self.default_profile_bundle.get_document_attribution()


class ScienceBeamParserBaseSession:
    def __init__(
        self,
        parser: 'ScienceBeamParser',
        temp_dir: Optional[str] = None,
        fulltext_processor_config: Optional[FullTextProcessorConfig] = None,
        fulltext_models: Optional[FullTextModels] = None,
        document_attribution: Optional[DocumentAttribution] = None,
        document_request_parameters: Optional[DocumentRequestParameters] = None
    ):
        self.parser = parser
        self.exit_stack = ExitStack()
        self._temp_dir: Optional[str] = temp_dir
        if fulltext_processor_config is None:
            fulltext_processor_config = parser.fulltext_processor_config
        self.fulltext_processor_config = fulltext_processor_config
        # Which models serve this document, beside the processor config the two
        # arrive together in a profile bundle.
        if fulltext_models is None:
            fulltext_models = parser.fulltext_models
        self.fulltext_models = fulltext_models
        # Carried rather than read from the request context: the document is
        # built in a worker thread with its own copy of that context, and a
        # library caller has no request at all.
        if document_attribution is None:
            document_attribution = parser.document_attribution
        self.document_attribution = document_attribution
        if document_request_parameters is None:
            document_request_parameters = DocumentRequestParameters()
        self.document_request_parameters = document_request_parameters

    def __enter__(self) -> 'ScienceBeamParserBaseSession':
        return self

    def close(self):
        self.exit_stack.close()

    def __exit__(self, exc, value, tb):
        self.close()

    @property
    def temp_dir(self) -> str:
        if not self._temp_dir:
            temp_dir_context = TemporaryDirectory(  # pylint: disable=consider-using-with
                suffix='-sb-parser'
            )
            self.exit_stack.push(temp_dir_context)
            self._temp_dir = temp_dir_context.__enter__()  # pylint: disable=unnecessary-dunder-call
        return self._temp_dir

    @property
    def temp_path(self) -> Path:
        return Path(self.temp_dir)


class _ScienceBeamParserSessionDerivative:
    def __init__(
        self,
        session: 'ScienceBeamParserBaseSession'
    ):
        self.session = session

    @property
    def parser(self) -> ScienceBeamBaseParser:
        return self.session.parser

    @property
    def temp_dir(self) -> str:
        return self.session.temp_dir

    @property
    def temp_path(self) -> Path:
        return self.session.temp_path


class ScienceBeamParserSessionParsedSemanticDocument(_ScienceBeamParserSessionDerivative):
    def __init__(
        self,
        session: 'ScienceBeamParserBaseSession',
        semantic_document: SemanticDocument
    ):
        super().__init__(session=session)
        self.semantic_document = semantic_document

    def _write_jats_for_tei(self, tei_root: etree.ElementBase, filename: str) -> None:
        start = monotonic()
        self.parser.tei_to_jats_converter.write_jats(tei_root, filename)
        end = monotonic()
        LOGGER.info('tei to jats, took=%.3fs', end - start)

    def _serialize_xml_to_file(
        self,
        xml_root: etree.ElementBase,
        filename: str
    ) -> str:
        pretty_print = self.session.parser.config.get('output', {}).get(
            'pretty_print_xml', True
        )
        start = monotonic()
        serialize_xml_to_file(xml_root, filename=filename, pretty_print=pretty_print)
        end = monotonic()
        LOGGER.info('serializing xml, took=%.3fs', end - start)
        return filename

    def get_supported_response_media_type(self) -> Set[str]:
        return {
            MediaTypes.TEI_XML,
            MediaTypes.TEI_ZIP,
            MediaTypes.JATS_XML,
            MediaTypes.JATS_ZIP
        }

    def get_local_file_for_response_media_type(
        self,
        response_media_type: str
    ) -> str:
        if response_media_type not in self.get_supported_response_media_type():
            raise UnsupportedResponseMediaTypeScienceBeamParserError()
        tei_document = get_tei_for_semantic_document(
            self.semantic_document,
            attribution=self.session.document_attribution
        )
        if response_media_type in JATS_MEDIA_TYPES:
            relative_xml_filename = JATS_XML_ZIP_ENTRY_NAME
            local_xml_filename = os.path.join(self.temp_dir, relative_xml_filename)
            self._write_jats_for_tei(tei_document.root, local_xml_filename)
        else:
            relative_xml_filename = TEI_XML_ZIP_ENTRY_NAME
            local_xml_filename = os.path.join(self.temp_dir, relative_xml_filename)
            self._serialize_xml_to_file(tei_document.root, local_xml_filename)
        LOGGER.debug('local_xml_filename: %r', local_xml_filename)
        if response_media_type in ASSET_ZIP_MEDIA_TYPES:
            zip_filename = os.path.join(self.temp_dir, 'results.zip')
            create_asset_zip_for_semantic_document(
                zip_filename,
                semantic_document=self.semantic_document,
                local_xml_filename=local_xml_filename,
                relative_xml_filename=relative_xml_filename
            )
            return zip_filename
        return local_xml_filename


class ScienceBeamParserSessionParsedLayoutDocument(_ScienceBeamParserSessionDerivative):
    def __init__(
        self,
        session: 'ScienceBeamParserBaseSession',
        layout_document: LayoutDocument,
        pdf_path: str
    ):
        super().__init__(session=session)
        self.layout_document = layout_document
        self.pdf_path = pdf_path

    @property
    def fulltext_models(self) -> FullTextModels:
        return self.session.fulltext_models

    @property
    def app_features_context(self) -> AppFeaturesContext:
        return self.parser.app_features_context

    def _get_semantic_document(
        self,
        fulltext_processor: FullTextProcessor
    ) -> SemanticDocument:
        context = FullTextProcessorDocumentContext(
            pdf_path=self.pdf_path,
            temp_dir=self.temp_dir,
            render_worker_pool=self.session.parser.render_worker_pool
        )
        semantic_document = (
            fulltext_processor
            .get_semantic_document_for_layout_document(
                self.layout_document,
                context=context
            )
        )
        return semantic_document

    def get_parsed_semantic_document(
        self,
        fulltext_processor_config: Optional[FullTextProcessorConfig] = None
    ) -> ScienceBeamParserSessionParsedSemanticDocument:
        if fulltext_processor_config is None:
            fulltext_processor_config = self.session.fulltext_processor_config
        fulltext_processor = FullTextProcessor(
            self.fulltext_models,
            app_features_context=self.app_features_context,
            config=fulltext_processor_config
        )
        return ScienceBeamParserSessionParsedSemanticDocument(
            self.session,
            self._get_semantic_document(fulltext_processor)
        )

    def get_local_file_for_response_media_type(
        self,
        response_media_type: str
    ) -> str:
        if response_media_type == MediaTypes.PDF:
            return self.pdf_path
        fulltext_processor_config = self.session.fulltext_processor_config
        if response_media_type in ASSET_ZIP_MEDIA_TYPES:
            fulltext_processor_config = fulltext_processor_config._replace(
                extract=dataclass_replace(
                    fulltext_processor_config.extract,
                    graphic_assets=True,
                    graphics=True
                )
            )
            assert fulltext_processor_config.extract.graphic_assets, \
                "extract.graphic_assets required for asset zip"
        return (
            self.get_parsed_semantic_document(
                fulltext_processor_config
            ).get_local_file_for_response_media_type(
                response_media_type
            )
        )


class ScienceBeamParserSessionSource(_ScienceBeamParserSessionDerivative):
    def __init__(
        self,
        session: 'ScienceBeamParserBaseSession',
        source_path: str,
        source_media_type: str,
        source_name: Optional[str] = None
    ):
        super().__init__(session=session)
        self.source_path = source_path
        self.source_media_type = source_media_type
        # The uploaded name, which `source_path` has already lost: the request
        # writes the upload to a temporary `source.file`. Only used to say which
        # document a trace or a log line is about.
        self.source_name = source_name
        self.lazy_pdf_path = LazyLoaded[str](self._get_or_convert_to_pdf_path)
        self.lazy_alto_xml_path = LazyLoaded[str](self._parse_to_alto_xml)
        self.lazy_parsed_layout_document = LazyLoaded[
            ScienceBeamParserSessionParsedLayoutDocument
        ](self._parse_to_parsed_layout_document)

    @property
    def parser(self) -> ScienceBeamBaseParser:
        return self.session.parser

    @property
    def doc_to_pdf_enabled(self) -> bool:
        return self.parser.doc_to_pdf_enabled

    @property
    def doc_converter_wrapper(self) -> DocConverterWrapper:
        return self.parser.doc_converter_wrapper

    @property
    def doc_to_pdf_convert_parameters(self) -> dict:
        return self.parser.doc_to_pdf_convert_parameters

    @property
    def pdfalto_wrapper(self) -> PdfAltoWrapper:
        return self.parser.pdfalto_wrapper

    @property
    def document_request_parameters(self) -> DocumentRequestParameters:
        return self.session.document_request_parameters

    def _get_or_convert_to_pdf_path(
        self
    ) -> str:
        LOGGER.info(
            'media_type=%r (filename=%r)',
            self.source_media_type,
            self.source_path
        )
        if self.source_media_type in DOC_TO_PDF_SUPPORTED_MEDIA_TYPES:
            if not self.doc_to_pdf_enabled:
                LOGGER.info('doc to pdf not enabled')
                raise UnsupportedRequestMediaTypeScienceBeamParserError(
                    'doc to pdf not enabled'
                )
            target_temp_file = self.doc_converter_wrapper.convert(
                self.source_path,
                **self.doc_to_pdf_convert_parameters
            )
            return target_temp_file
        if self.source_media_type != MediaTypes.PDF:
            raise UnsupportedRequestMediaTypeScienceBeamParserError(
                'unsupported media type: %r' % self.source_media_type
            )
        return self.source_path

    def _parse_to_alto_xml(self) -> str:
        output_path = os.path.join(self.temp_dir, TEMP_ALTO_XML_FILENAME)
        self.pdfalto_wrapper.convert_pdf_to_pdfalto_xml(
            str(self.lazy_pdf_path.get()),
            str(output_path),
            first_page=self.document_request_parameters.first_page,
            last_page=self.document_request_parameters.last_page
        )
        return output_path

    def _parse_to_parsed_layout_document(
        self
    ) -> ScienceBeamParserSessionParsedLayoutDocument:
        pdf_path = self.lazy_pdf_path.get()
        alto_xml_path = self.lazy_alto_xml_path.get()
        layout_document = get_normalized_layout_document_for_alto_root(
            etree.parse(alto_xml_path),
            limits=self.parser.layout_document_limits,
            preserve_empty_pages=True
        )
        annotation_xml_path = get_annotation_xml_path(alto_xml_path)
        if os.path.exists(annotation_xml_path):
            layout_document = get_layout_document_with_links(
                layout_document,
                parse_alto_annotations_root(etree.parse(annotation_xml_path))
            )
        return ScienceBeamParserSessionParsedLayoutDocument(
            self.session,
            layout_document=layout_document,
            pdf_path=pdf_path
        )

    def get_parsed_layout_document(self) -> ScienceBeamParserSessionParsedLayoutDocument:
        return self.lazy_parsed_layout_document.get()

    def get_layout_document(self) -> LayoutDocument:
        return self.get_parsed_layout_document().layout_document

    def get_local_file_for_response_media_type(
        self,
        response_media_type: str
    ) -> str:
        # The outermost step of processing one document, and so the span
        # everything below it nests under — model calls included, which is what
        # makes a trace answer "which document was this?" on its own.
        with span('process_document', {
            'sciencebeam.document.name': self.source_name,
            'sciencebeam.document.source_media_type': self.source_media_type,
            'sciencebeam.document.response_media_type': response_media_type,
        }, tracer_name=__name__):
            if response_media_type == MediaTypes.PDF:
                return self.lazy_pdf_path.get()
            if response_media_type == MediaTypes.ALTO_XML:
                return self.lazy_alto_xml_path.get()
            return (
                self.get_parsed_layout_document()
                .get_local_file_for_response_media_type(response_media_type)
            )


class ScienceBeamParserSession(ScienceBeamParserBaseSession):
    def __enter__(self) -> 'ScienceBeamParserSession':
        super().__enter__()
        return self

    def get_source(
        self,
        source_path: str,
        source_media_type: str,
        source_name: Optional[str] = None
    ) -> ScienceBeamParserSessionSource:
        return ScienceBeamParserSessionSource(
            self,
            source_path=source_path,
            source_media_type=source_media_type,
            source_name=source_name
        )


class ScienceBeamParser(ScienceBeamBaseParser):
    @staticmethod
    def from_config(
        config: AppConfig,
        base_config: Optional[AppConfig] = None
    ) -> 'ScienceBeamParser':
        return ScienceBeamParser(config, base_config=base_config)

    def get_new_session(self, **kwargs) -> ScienceBeamParserSession:
        return ScienceBeamParserSession(self, **kwargs)
