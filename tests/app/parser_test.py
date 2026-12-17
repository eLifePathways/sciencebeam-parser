import logging
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch, MagicMock
from typing import Iterable, Iterator, List, Sequence, Tuple
from zipfile import ZipFile

from lxml import etree

import pytest

from sciencebeam_parser.config.config import AppConfig
from sciencebeam_parser.document.layout_document import (
    LayoutBlock,
    LayoutDocument,
    LayoutDocumentTooLargeError,
    LayoutGraphic,
    LayoutToken
)
from sciencebeam_parser.document.semantic_document import SemanticDocument, SemanticGraphic
from sciencebeam_parser.document.tei.attribution import DocumentAttribution
from sciencebeam_parser.document.tei.document import TeiDocument
from sciencebeam_parser.document.tei_document import get_tei_for_semantic_document
from sciencebeam_parser.transformers.tei_to_jats import TeiToJatsConverter
from sciencebeam_parser.utils.media_types import MediaTypes
from sciencebeam_parser.resources.default_config import DEFAULT_CONFIG_FILE

from sciencebeam_parser.app import parser as parser_module
from sciencebeam_parser.app import profiles as profiles_module
from sciencebeam_parser.app.parser import (
    TEMP_ALTO_XML_FILENAME,
    LayoutDocumentLimits,
    ScienceBeamParser,
    ScienceBeamParserSession,
    UnsupportedRequestMediaTypeScienceBeamParserError,
    UnsupportedResponseMediaTypeScienceBeamParserError,
    get_configured_limit,
    normalize_layout_document
)


LOGGER = logging.getLogger(__name__)

PDF_FILENAME_1 = 'test.pdf'
PDF_CONTENT_1 = b'test pdf content'
DOCX_CONTENT_1 = b'test docx content 1'
XML_CONTENT_1 = b'<article></article>'

TEI_NS_ATTRIB = b'<TEI xmlns="http://www.tei-c.org/ns/1.0">'

TEI_XML_CONTENT_1 = b'<TEI>1</TEI>'
JATS_XML_CONTENT_1 = b'<article>1</article>'
IMAGE_DATA_1 = b'Image 1'


@pytest.fixture(name='request_temp_path')
def _request_temp_path(tmp_path: Path) -> Iterator[Path]:
    request_temp_path = tmp_path / 'request'
    request_temp_path.mkdir()
    with patch.object(parser_module, 'TemporaryDirectory') as mock:
        mock.return_value.__enter__.return_value = request_temp_path
        yield request_temp_path


@pytest.fixture(name='download_manager_class_mock', autouse=True)
def _download_manager_class_mock() -> Iterator[MagicMock]:
    with patch.object(parser_module, 'DownloadManager') as mock:
        yield mock


@pytest.fixture(name='pdfalto_wrapper_class_mock')
def _pdfalto_wrapper_class_mock() -> Iterator[MagicMock]:
    with patch.object(parser_module, 'PdfAltoWrapper') as mock:
        yield mock


@pytest.fixture(name='pdfalto_wrapper_mock', autouse=True)
def _pdfalto_wrapper_mock(pdfalto_wrapper_class_mock: MagicMock) -> MagicMock:
    return pdfalto_wrapper_class_mock.return_value


@pytest.fixture(name='full_text_processor_class_mock')
def _fulltextprocessor_class_mock() -> Iterator[MagicMock]:
    with patch.object(parser_module, 'FullTextProcessor') as mock:
        yield mock


@pytest.fixture(name='full_text_processor_mock', autouse=True)
def _fulltextprocessor_mock(full_text_processor_class_mock: MagicMock) -> MagicMock:
    return full_text_processor_class_mock.return_value


@pytest.fixture(name='load_models_mock', autouse=True)
def _load_models_mock() -> Iterator[MagicMock]:
    with patch.object(profiles_module, 'load_models') as mock:
        yield mock


@pytest.fixture(name='fulltext_models', autouse=True)
def _fulltext_models(load_models_mock: MagicMock) -> MagicMock:
    return load_models_mock.return_value


@pytest.fixture(name='get_tei_for_semantic_document_mock', autouse=True)
def _get_tei_for_semantic_document_mock() -> Iterator[MagicMock]:
    with patch.object(parser_module, 'get_tei_for_semantic_document') as mock:
        mock.return_value = (
            TeiDocument(etree.fromstring(TEI_XML_CONTENT_1))
        )
        yield mock


@pytest.fixture(name='load_app_features_context_mock', autouse=True)
def _load_app_features_context_mock() -> Iterator[MagicMock]:
    with patch.object(parser_module, 'load_app_features_context') as mock:
        yield mock


@pytest.fixture(name='xslt_transformer_wrapper_mock', autouse=True)
def _xslt_transformer_wrapper_mock() -> Iterator[MagicMock]:
    mock = MagicMock(name='xslt_transformer_wrapper')
    with patch.object(
        TeiToJatsConverter, 'from_config',
        return_value=TeiToJatsConverter(mock, pretty_print=True)
    ):
        yield mock


@pytest.fixture(name='doc_converter_wrapper_class_mock', autouse=True)
def _doc_converter_wrapper_class_mock() -> Iterator[MagicMock]:
    with patch.object(parser_module, 'DocConverterWrapper') as mock:
        yield mock


@pytest.fixture(name='doc_converter_wrapper_mock')
def _doc_converter_wrapper_mock(
    doc_converter_wrapper_class_mock: MagicMock
) -> MagicMock:
    return doc_converter_wrapper_class_mock.return_value


@pytest.fixture(name='app_config', scope='session')
def _app_config() -> AppConfig:
    return AppConfig.load_yaml(DEFAULT_CONFIG_FILE)


@pytest.fixture(name='sciencebeam_parser')
def _sciencebeam_parser(app_config: AppConfig) -> ScienceBeamParser:
    return ScienceBeamParser.from_config(app_config)


@pytest.fixture(name='sciencebeam_parser_session')
def _sciencebeam_parser_session(
    sciencebeam_parser: ScienceBeamParser
) -> Iterable[ScienceBeamParserSession]:
    with sciencebeam_parser.get_new_session() as session:
        yield session


class TestScienceBeamParser:
    class TestStartup:
        def test_should_not_preload_if_disabled(
            self,
            app_config: AppConfig,
            fulltext_models: MagicMock
        ):
            ScienceBeamParser.from_config(
                AppConfig({
                    **app_config.props,
                    'preload_on_startup': False
                })
            )
            fulltext_models.preload.assert_not_called()

        def test_should_preload_if_enabled(
            self,
            app_config: AppConfig,
            fulltext_models: MagicMock
        ):
            ScienceBeamParser.from_config(
                AppConfig({
                    **app_config.props,
                    'preload_on_startup': True
                })
            )
            fulltext_models.preload.assert_called()

    class TestGetLocalFileForResponseMediaType:
        def test_should_name_the_document_on_the_span(
            self,
            sciencebeam_parser_session: ScienceBeamParserSession,
            doc_converter_wrapper_mock: MagicMock,
            request_temp_path: Path,
            monkeypatch: pytest.MonkeyPatch
        ):
            recorded: List[Tuple[str, dict]] = []

            @contextmanager
            def recording_span(name: str, attributes=None, **_kwargs):
                recorded.append((name, dict(attributes or {})))
                yield MagicMock(name='span')

            monkeypatch.setattr(
                'sciencebeam_parser.app.parser.span', recording_span
            )
            docx_path = request_temp_path / 'test.docx'
            doc_converter_wrapper_mock.convert.return_value = 'test.pdf'
            sciencebeam_parser_session.get_source(
                str(docx_path),
                MediaTypes.DOCX,
                source_name='the-uploaded-name.docx'
            ).get_local_file_for_response_media_type(MediaTypes.PDF)
            assert recorded == [(
                'process_document',
                {
                    'sciencebeam.document.name': 'the-uploaded-name.docx',
                    'sciencebeam.document.source_media_type': MediaTypes.DOCX,
                    'sciencebeam.document.response_media_type': MediaTypes.PDF,
                }
            )]

        def test_should_raise_for_unsupported_request_media_type(
            self,
            sciencebeam_parser_session: ScienceBeamParserSession,
            request_temp_path: Path
        ):
            expected_pdf_path = request_temp_path / 'test.pdf'
            expected_output_path = request_temp_path / TEMP_ALTO_XML_FILENAME
            expected_output_path.write_bytes(XML_CONTENT_1)
            with pytest.raises(UnsupportedRequestMediaTypeScienceBeamParserError):
                (
                    sciencebeam_parser_session.get_source(
                        str(expected_pdf_path),
                        'media/unsupported'
                    ).get_local_file_for_response_media_type(
                        MediaTypes.ALTO_XML
                    )
                )

        def test_should_raise_for_unsupported_response_media_type(
            self,
            sciencebeam_parser_session: ScienceBeamParserSession,
            request_temp_path: Path
        ):
            expected_pdf_path = request_temp_path / 'test.pdf'
            expected_output_path = request_temp_path / TEMP_ALTO_XML_FILENAME
            expected_output_path.write_bytes(XML_CONTENT_1)
            with pytest.raises(UnsupportedResponseMediaTypeScienceBeamParserError):
                (
                    sciencebeam_parser_session.get_source(
                        str(expected_pdf_path),
                        MediaTypes.PDF
                    ).get_local_file_for_response_media_type(
                        'media/unsupported'
                    )
                )

        def test_should_convert_docx_to_pdf(
            self,
            sciencebeam_parser_session: ScienceBeamParserSession,
            doc_converter_wrapper_mock: MagicMock,
            request_temp_path: Path
        ):
            docx_path = request_temp_path / 'test.docx'
            doc_converter_wrapper_mock.convert.return_value = 'test.pdf'
            result_file = (
                sciencebeam_parser_session.get_source(
                    str(docx_path),
                    MediaTypes.DOCX
                ).get_local_file_for_response_media_type(
                    MediaTypes.PDF
                )
            )
            assert result_file == doc_converter_wrapper_mock.convert.return_value
            assert doc_converter_wrapper_mock.convert.call_args[0][0] == (
                str(docx_path)
            )

        def test_should_not_convert_pdf_to_alto_xml(
            self,
            sciencebeam_parser_session: ScienceBeamParserSession,
            pdfalto_wrapper_mock: MagicMock,
            request_temp_path: Path
        ):
            expected_pdf_path = request_temp_path / 'test.pdf'
            expected_output_path = request_temp_path / TEMP_ALTO_XML_FILENAME
            expected_output_path.write_bytes(XML_CONTENT_1)
            result_file = (
                sciencebeam_parser_session.get_source(
                    str(expected_pdf_path),
                    MediaTypes.PDF
                ).get_local_file_for_response_media_type(
                    MediaTypes.ALTO_XML
                )
            )
            pdfalto_wrapper_mock.convert_pdf_to_pdfalto_xml.assert_called_with(
                str(expected_pdf_path),
                str(expected_output_path),
                first_page=None,
                last_page=None
            )
            assert result_file == str(expected_output_path)

        def test_should_pretty_print_tei_xml_when_configured(
            self,
            app_config: AppConfig,
            get_tei_for_semantic_document_mock: MagicMock,
            request_temp_path: Path
        ):
            parser = ScienceBeamParser.from_config(
                AppConfig({**app_config.props, 'output': {'pretty_print_xml': True}})
            )
            expected_pdf_path = request_temp_path / 'test.pdf'
            (request_temp_path / TEMP_ALTO_XML_FILENAME).write_bytes(XML_CONTENT_1)
            get_tei_for_semantic_document_mock.return_value = TeiDocument(
                etree.fromstring(
                    TEI_NS_ATTRIB + b'<teiHeader><title>My Title</title></teiHeader></TEI>'
                )
            )
            with parser.get_new_session() as session:
                result_file = (
                    session.get_source(str(expected_pdf_path), MediaTypes.PDF)
                    .get_local_file_for_response_media_type(MediaTypes.TEI_XML)
                )
            content = Path(result_file).read_text(encoding='utf-8')
            assert '\n' in content
            assert 'My Title' in content

        def test_should_not_pretty_print_tei_xml_when_disabled(
            self,
            app_config: AppConfig,
            get_tei_for_semantic_document_mock: MagicMock,
            request_temp_path: Path
        ):
            parser = ScienceBeamParser.from_config(
                AppConfig({**app_config.props, 'output': {'pretty_print_xml': False}})
            )
            expected_pdf_path = request_temp_path / 'test.pdf'
            (request_temp_path / TEMP_ALTO_XML_FILENAME).write_bytes(XML_CONTENT_1)
            get_tei_for_semantic_document_mock.return_value = TeiDocument(
                etree.fromstring(
                    TEI_NS_ATTRIB + b'<teiHeader><title>My Title</title></teiHeader></TEI>'
                )
            )
            with parser.get_new_session() as session:
                result_file = (
                    session.get_source(str(expected_pdf_path), MediaTypes.PDF)
                    .get_local_file_for_response_media_type(MediaTypes.TEI_XML)
                )
            content = Path(result_file).read_text(encoding='utf-8')
            assert '\n' not in content

        def test_should_not_convert_pdf_to_tei_xml(
            self,
            sciencebeam_parser_session: ScienceBeamParserSession,
            get_tei_for_semantic_document_mock: MagicMock,
            request_temp_path: Path
        ):
            expected_pdf_path = request_temp_path / 'test.pdf'
            expected_output_path = request_temp_path / TEMP_ALTO_XML_FILENAME
            expected_output_path.write_bytes(XML_CONTENT_1)
            get_tei_for_semantic_document_mock.return_value = (
                TeiDocument(etree.fromstring(TEI_XML_CONTENT_1))
            )
            result_file = (
                sciencebeam_parser_session.get_source(
                    str(expected_pdf_path),
                    MediaTypes.PDF
                ).get_local_file_for_response_media_type(
                    MediaTypes.TEI_XML
                )
            )
            assert Path(result_file).read_bytes() == TEI_XML_CONTENT_1

        def test_should_not_convert_pdf_to_jats_xml(
            self,
            sciencebeam_parser_session: ScienceBeamParserSession,
            get_tei_for_semantic_document_mock: MagicMock,
            xslt_transformer_wrapper_mock: MagicMock,
            request_temp_path: Path
        ):
            expected_pdf_path = request_temp_path / 'test.pdf'
            expected_output_path = request_temp_path / TEMP_ALTO_XML_FILENAME
            expected_output_path.write_bytes(XML_CONTENT_1)
            get_tei_for_semantic_document_mock.return_value = (
                TeiDocument(etree.fromstring(TEI_XML_CONTENT_1))
            )
            xslt_transformer_wrapper_mock.return_value = (
                etree.fromstring(JATS_XML_CONTENT_1)
            )
            result_file = (
                sciencebeam_parser_session.get_source(
                    str(expected_pdf_path),
                    MediaTypes.PDF
                ).get_local_file_for_response_media_type(
                    MediaTypes.JATS_XML
                )
            )
            assert Path(result_file).read_bytes() == JATS_XML_CONTENT_1

        def test_should_not_convert_pdf_to_tei_zip(  # pylint: disable=too-many-locals
            self,
            sciencebeam_parser_session: ScienceBeamParserSession,
            get_tei_for_semantic_document_mock: MagicMock,
            full_text_processor_class_mock: MagicMock,
            full_text_processor_mock: MagicMock,
            request_temp_path: Path
        ):
            expected_pdf_path = request_temp_path / 'test.pdf'
            expected_output_path = request_temp_path / TEMP_ALTO_XML_FILENAME
            graphic_local_file_path = request_temp_path / 'image1.png'
            graphic_relative_path = graphic_local_file_path.name
            expected_output_path.write_bytes(XML_CONTENT_1)
            graphic_local_file_path.write_bytes(IMAGE_DATA_1)
            get_tei_for_semantic_document_mock.return_value = (
                TeiDocument(etree.fromstring(TEI_XML_CONTENT_1))
            )
            semantic_document = SemanticDocument()
            semantic_document.back_section.add_content(
                SemanticGraphic(
                    layout_graphic=LayoutGraphic(
                        local_file_path=str(graphic_local_file_path)
                    ),
                    relative_path=graphic_relative_path
                )
            )
            full_text_processor_mock.get_semantic_document_for_layout_document.return_value = (
                semantic_document
            )
            result_file = (
                sciencebeam_parser_session.get_source(
                    str(expected_pdf_path),
                    MediaTypes.PDF
                ).get_local_file_for_response_media_type(
                    MediaTypes.TEI_ZIP
                )
            )
            with ZipFile(result_file, 'r') as zip_file:
                tei_xml_data = zip_file.read('tei.xml')
                assert tei_xml_data == TEI_XML_CONTENT_1
                image_data = zip_file.read(graphic_relative_path)
                assert image_data == IMAGE_DATA_1
            full_text_processor_kwargs = full_text_processor_class_mock.call_args[1]
            full_text_processor_config = full_text_processor_kwargs['config']
            assert full_text_processor_config.extract.graphic_assets is True

        def test_should_not_convert_pdf_to_jats_zip(  # pylint: disable=too-many-locals
            self,
            sciencebeam_parser_session: ScienceBeamParserSession,
            get_tei_for_semantic_document_mock: MagicMock,
            full_text_processor_class_mock: MagicMock,
            full_text_processor_mock: MagicMock,
            xslt_transformer_wrapper_mock: MagicMock,
            request_temp_path: Path
        ):
            expected_pdf_path = request_temp_path / 'test.pdf'
            expected_output_path = request_temp_path / TEMP_ALTO_XML_FILENAME
            graphic_local_file_path = request_temp_path / 'image1.png'
            graphic_relative_path = graphic_local_file_path.name
            expected_output_path.write_bytes(XML_CONTENT_1)
            graphic_local_file_path.write_bytes(IMAGE_DATA_1)
            get_tei_for_semantic_document_mock.return_value = (
                TeiDocument(etree.fromstring(TEI_XML_CONTENT_1))
            )
            xslt_transformer_wrapper_mock.return_value = (
                etree.fromstring(JATS_XML_CONTENT_1)
            )
            semantic_document = SemanticDocument()
            semantic_document.back_section.add_content(
                SemanticGraphic(
                    layout_graphic=LayoutGraphic(
                        local_file_path=str(graphic_local_file_path)
                    ),
                    relative_path=graphic_relative_path
                )
            )
            full_text_processor_mock.get_semantic_document_for_layout_document.return_value = (
                semantic_document
            )
            result_file = (
                sciencebeam_parser_session.get_source(
                    str(expected_pdf_path),
                    MediaTypes.PDF
                ).get_local_file_for_response_media_type(
                    MediaTypes.JATS_ZIP
                )
            )
            with ZipFile(result_file, 'r') as zip_file:
                jats_xml_data = zip_file.read('jats.xml')
                assert jats_xml_data == JATS_XML_CONTENT_1
                image_data = zip_file.read(graphic_relative_path)
                assert image_data == IMAGE_DATA_1
            full_text_processor_kwargs = full_text_processor_class_mock.call_args[1]
            full_text_processor_config = full_text_processor_kwargs['config']
            assert full_text_processor_config.extract.graphic_assets is True


ATTRIBUTION_1 = DocumentAttribution(
    version='1.2.3',
    profile_digest='digest1',
    profile_name='profile1'
)


class TestScienceBeamParserSessionDocumentAttribution:
    def test_should_default_to_the_deployment_profile(
        self, sciencebeam_parser: ScienceBeamParser
    ):
        with sciencebeam_parser.get_new_session() as session:
            assert session.document_attribution == (
                sciencebeam_parser.default_profile_bundle.get_document_attribution()
            )
            assert session.document_attribution.profile_name

    def test_should_pass_the_requested_attribution_to_the_tei(
        self,
        sciencebeam_parser: ScienceBeamParser,
        get_tei_for_semantic_document_mock: MagicMock,
        request_temp_path: Path
    ):
        (request_temp_path / TEMP_ALTO_XML_FILENAME).write_bytes(XML_CONTENT_1)
        with sciencebeam_parser.get_new_session(
            document_attribution=ATTRIBUTION_1
        ) as session:
            session.get_source(
                str(request_temp_path / 'test.pdf'), MediaTypes.PDF
            ).get_local_file_for_response_media_type(MediaTypes.TEI_XML)
        assert get_tei_for_semantic_document_mock.call_args[1]['attribution'] == (
            ATTRIBUTION_1
        )

    def test_should_carry_the_attribution_into_the_asset_zip(
        self,
        sciencebeam_parser: ScienceBeamParser,
        get_tei_for_semantic_document_mock: MagicMock,
        full_text_processor_mock: MagicMock,
        request_temp_path: Path
    ):
        (request_temp_path / TEMP_ALTO_XML_FILENAME).write_bytes(XML_CONTENT_1)
        full_text_processor_mock.get_semantic_document_for_layout_document.return_value = (
            SemanticDocument()
        )
        get_tei_for_semantic_document_mock.side_effect = get_tei_for_semantic_document
        with sciencebeam_parser.get_new_session(
            document_attribution=ATTRIBUTION_1
        ) as session:
            result_file = session.get_source(
                str(request_temp_path / 'test.pdf'), MediaTypes.PDF
            ).get_local_file_for_response_media_type(MediaTypes.TEI_ZIP)
        with ZipFile(result_file, 'r') as zip_file:
            tei_xml_data = zip_file.read('tei.xml')
        tei_xml_text = tei_xml_data.decode('utf-8')
        assert ATTRIBUTION_1.profile_digest in tei_xml_text
        assert str(ATTRIBUTION_1.profile_name) in tei_xml_text


def _get_layout_document_for_token_texts(token_texts: Sequence[str]) -> LayoutDocument:
    return LayoutDocument.for_blocks([
        LayoutBlock.for_tokens([LayoutToken(text=token_text) for token_text in token_texts])
    ])


class TestNormalizeLayoutDocument:
    def test_should_count_the_tokens_tokenizing_an_alto_string_splits_it_into(self):
        layout_document = _get_layout_document_for_token_texts(['one,two,three'])
        with pytest.raises(LayoutDocumentTooLargeError):
            normalize_layout_document(layout_document, max_token_count=2)

    def test_should_accept_a_document_with_tokens_up_to_the_limit(self):
        layout_document = normalize_layout_document(
            _get_layout_document_for_token_texts(['one', 'two']),
            max_token_count=2
        )
        assert [token.text for token in layout_document.iter_all_tokens()] == ['one', 'two']

    def test_should_count_tokens_across_blocks(self):
        layout_document = LayoutDocument.for_blocks([
            LayoutBlock.for_tokens([LayoutToken(text='one')]),
            LayoutBlock.for_tokens([LayoutToken(text='two')])
        ])
        with pytest.raises(LayoutDocumentTooLargeError):
            normalize_layout_document(layout_document, max_token_count=1)

    def test_should_not_limit_tokens_without_a_max_token_count(self):
        layout_document = normalize_layout_document(
            _get_layout_document_for_token_texts(['one,two,three'])
        )
        assert [
            token.text for token in layout_document.iter_all_tokens()
        ] == ['one', ',', 'two', ',', 'three']


class TestGetConfiguredLimit:
    def test_should_use_the_default_where_the_configuration_says_nothing(self):
        assert get_configured_limit({}, 'files_limit', 2000) == 2000

    def test_should_use_the_configured_value(self):
        assert get_configured_limit({'files_limit': 12}, 'files_limit', 2000) == 12

    @pytest.mark.parametrize('configured_value', [0, None])
    def test_should_treat_zero_or_empty_as_no_limit(self, configured_value):
        assert get_configured_limit(
            {'files_limit': configured_value}, 'files_limit', 2000
        ) is None


class TestShippedPdfAltoConfig:
    def test_should_limit_the_assets_one_document_may_produce(self, app_config: AppConfig):
        assert app_config.props['pdfalto']['files_limit'] == 2000
        assert app_config.props['pdfalto']['vector_limit'] == 20000


class TestLayoutDocumentLimits:
    def test_should_have_no_limits_where_the_configuration_gives_none(self):
        limits = LayoutDocumentLimits.from_app_config(AppConfig(props={}))
        assert limits.max_block_count is None
        assert limits.max_token_count is None

    def test_should_use_the_configured_limits(self):
        limits = LayoutDocumentLimits.from_app_config(AppConfig(props={
            'layout_document': {
                'max_block_count': 12,
                'max_token_count': 34
            }
        }))
        assert limits.max_block_count == 12
        assert limits.max_token_count == 34

    @pytest.mark.parametrize('configured_value', [0, None])
    def test_should_treat_zero_or_empty_as_no_limit(self, configured_value):
        limits = LayoutDocumentLimits.from_app_config(AppConfig(props={
            'layout_document': {
                'max_block_count': configured_value,
                'max_token_count': configured_value
            }
        }))
        assert limits.max_block_count is None
        assert limits.max_token_count is None

    def test_should_take_the_limits_from_the_shipped_configuration(self, app_config: AppConfig):
        limits = LayoutDocumentLimits.from_app_config(app_config)
        assert limits.max_block_count == 200000
        assert limits.max_token_count == 1000000
