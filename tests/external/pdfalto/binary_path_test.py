import logging
import os
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from sciencebeam_parser.external.pdfalto import wrapper as wrapper_module
from sciencebeam_parser.external.pdfalto.wrapper import (
    PDFALTO_VERSION,
    PRLIMIT_BINARY_NAME,
    PdfAltoWrapper,
    get_annotation_xml_path,
    get_asset_directory_path,
    get_default_pdfalto_binary_path,
    get_memory_limited_command
)
from sciencebeam_parser.utils.background_process import ChildProcessTimeoutError


def _write_fake_binary(path: Path, script: str) -> str:
    path.write_text(f'#!/bin/sh\n{script}\n', encoding='utf-8')
    path.chmod(0o755)
    return str(path)


class TestGetDefaultPdfaltoBinaryPath:
    def test_should_use_binary_shipped_with_pdfalto_package(self):
        with patch('pdfalto.binary_path', return_value=Path('/opt/pdfalto/bin/pdfalto')):
            assert get_default_pdfalto_binary_path() == '/opt/pdfalto/bin/pdfalto'

    def test_default_binary_should_exist_and_be_executable(self):
        binary_path = get_default_pdfalto_binary_path()
        assert os.path.isfile(binary_path)
        assert os.access(binary_path, os.X_OK)

    def test_version_should_track_installed_package(self):
        assert PDFALTO_VERSION.startswith('v0.')


class TestPdfAltoWrapperEnsureExecutable:
    def test_should_add_exec_bit_to_non_executable_file(self, tmp_path: Path):
        fake_binary = tmp_path / 'pdfalto'
        fake_binary.write_text('#!/bin/sh\n', encoding='utf-8')
        fake_binary.chmod(0o644)
        PdfAltoWrapper(str(fake_binary)).ensure_executable()
        assert os.access(fake_binary, os.X_OK)

    def test_should_not_touch_already_executable_file(self, tmp_path: Path):
        fake_binary = tmp_path / 'pdfalto'
        fake_binary.write_text('#!/bin/sh\n', encoding='utf-8')
        fake_binary.chmod(0o755)
        with patch('os.chmod') as chmod_mock:
            PdfAltoWrapper(str(fake_binary)).ensure_executable()
        chmod_mock.assert_not_called()


class TestGetAnnotationXmlPath:
    def test_should_replace_an_xml_extension(self):
        assert get_annotation_xml_path('/tmp/out.xml') == '/tmp/out_annot.xml'

    def test_should_append_to_another_extension(self):
        assert get_annotation_xml_path('/tmp/temp.lxml') == '/tmp/temp.lxml_annot.xml'


class TestPdfAltoWrapperTimeout:
    def test_should_stop_a_conversion_that_outlasts_the_timeout(self, tmp_path: Path):
        binary_path = _write_fake_binary(tmp_path / 'pdfalto', 'exec sleep 30')
        wrapper = PdfAltoWrapper(binary_path, timeout_seconds=0.1)
        with pytest.raises(ChildProcessTimeoutError):
            wrapper.convert_pdf_to_pdfalto_xml(
                str(tmp_path / 'in.pdf'), str(tmp_path / 'out.lxml')
            )

    def test_should_leave_a_conversion_within_the_timeout_alone(self, tmp_path: Path):
        output_path = tmp_path / 'out.lxml'
        binary_path = _write_fake_binary(
            tmp_path / 'pdfalto', f'echo done > "{output_path}"'
        )
        wrapper = PdfAltoWrapper(binary_path, timeout_seconds=30)
        wrapper.convert_pdf_to_pdfalto_xml(str(tmp_path / 'in.pdf'), str(output_path))
        assert output_path.exists()

    def test_should_not_time_out_without_a_timeout(self, tmp_path: Path):
        output_path = tmp_path / 'out.lxml'
        binary_path = _write_fake_binary(
            tmp_path / 'pdfalto', f'sleep 0.2 && echo done > "{output_path}"'
        )
        wrapper = PdfAltoWrapper(binary_path, timeout_seconds=None)
        wrapper.convert_pdf_to_pdfalto_xml(str(tmp_path / 'in.pdf'), str(output_path))
        assert output_path.exists()


PRLIMIT_PATH_1 = f'/usr/bin/{PRLIMIT_BINARY_NAME}'


class TestGetMemoryLimitedCommand:
    def test_should_run_the_command_under_the_limit(self):
        assert get_memory_limited_command(
            ['pdfalto', 'in.pdf'], memory_limit_mb=64, prlimit_path=PRLIMIT_PATH_1
        ) == [PRLIMIT_PATH_1, '--as=67108864', '--', 'pdfalto', 'in.pdf']

    def test_should_leave_the_command_alone_without_a_limit(self):
        assert get_memory_limited_command(
            ['pdfalto', 'in.pdf'], memory_limit_mb=None, prlimit_path=PRLIMIT_PATH_1
        ) == ['pdfalto', 'in.pdf']

    def test_should_leave_the_command_alone_where_prlimit_is_not_installed(self):
        assert get_memory_limited_command(
            ['pdfalto', 'in.pdf'], memory_limit_mb=64, prlimit_path=None
        ) == ['pdfalto', 'in.pdf']


class TestPdfAltoWrapperWherePrlimitIsNotInstalled:
    def test_should_say_so_once_and_run_the_command_as_it_is(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        with patch.object(wrapper_module, 'get_prlimit_path', return_value=None):
            with caplog.at_level(logging.WARNING):
                wrapper = PdfAltoWrapper(str(tmp_path / 'pdfalto'), memory_limit_mb=64)
        assert caplog.text.count(PRLIMIT_BINARY_NAME) == 1
        command = wrapper.get_command(str(tmp_path / 'in.pdf'), str(tmp_path / 'out.lxml'))
        assert PRLIMIT_BINARY_NAME not in ' '.join(command)


@pytest.mark.skipif(
    shutil.which(PRLIMIT_BINARY_NAME) is None,
    reason=f'{PRLIMIT_BINARY_NAME} is not installed'
)
class TestPdfAltoWrapperMemoryLimit:
    def test_should_give_the_process_the_configured_address_space(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        binary_path = _write_fake_binary(tmp_path / 'pdfalto', 'ulimit -v')
        wrapper = PdfAltoWrapper(binary_path, memory_limit_mb=64)
        with caplog.at_level(logging.INFO):
            wrapper.convert_pdf_to_pdfalto_xml(
                str(tmp_path / 'in.pdf'), str(tmp_path / 'out.lxml')
            )
        assert '65536' in caplog.text

    def test_should_leave_the_process_unlimited_without_a_memory_limit(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        binary_path = _write_fake_binary(tmp_path / 'pdfalto', 'ulimit -v')
        wrapper = PdfAltoWrapper(binary_path, memory_limit_mb=None)
        with caplog.at_level(logging.INFO):
            wrapper.convert_pdf_to_pdfalto_xml(
                str(tmp_path / 'in.pdf'), str(tmp_path / 'out.lxml')
            )
        assert 'unlimited' in caplog.text


class TestPdfAltoWrapperAssetLimits:
    def test_should_pass_the_configured_limits_to_the_binary(self, tmp_path: Path):
        wrapper = PdfAltoWrapper(
            str(tmp_path / 'pdfalto'), files_limit=1500, vector_limit=9000
        )
        command = wrapper.get_command(str(tmp_path / 'in.pdf'), str(tmp_path / 'out.lxml'))
        assert '-filesLimit' in command
        assert command[command.index('-filesLimit') + 1] == '1500'
        assert '-vectorLimit' in command
        assert command[command.index('-vectorLimit') + 1] == '9000'

    @pytest.mark.parametrize('no_limit', [0, None])
    def test_should_leave_the_asset_limits_out_where_there_are_none(
        self, tmp_path: Path, no_limit
    ):
        wrapper = PdfAltoWrapper(
            str(tmp_path / 'pdfalto'), files_limit=no_limit, vector_limit=no_limit
        )
        command = wrapper.get_command(str(tmp_path / 'in.pdf'), str(tmp_path / 'out.lxml'))
        assert '-filesLimit' not in command
        assert '-vectorLimit' not in command

    def test_should_pass_the_limits_before_the_paths(self, tmp_path: Path):
        pdf_path = str(tmp_path / 'in.pdf')
        wrapper = PdfAltoWrapper(str(tmp_path / 'pdfalto'))
        command = wrapper.get_command(pdf_path, str(tmp_path / 'out.lxml'))
        assert command.index('-filesLimit') < command.index(pdf_path)
        assert command.index('-vectorLimit') < command.index(pdf_path)


class TestGetAssetDirectoryPath:
    def test_should_append_to_the_alto_path(self):
        assert get_asset_directory_path('/tmp/out.lxml') == '/tmp/out.lxml_data'

    def test_should_keep_an_xml_extension(self):
        assert get_asset_directory_path('/tmp/alto.xml') == '/tmp/alto.xml_data'


class TestPdfAltoWrapperFilesLimitWarning:
    def _get_wrapper_and_assets(self, tmp_path: Path, image_count: int, files_limit):
        asset_dir = tmp_path / 'out.lxml_data'
        asset_dir.mkdir()
        for index in range(image_count):
            (asset_dir / f'image-{index}.png').write_bytes(b'')
        (asset_dir / 'image-vector.svg').write_bytes(b'')
        binary_path = _write_fake_binary(tmp_path / 'pdfalto', 'true')
        return PdfAltoWrapper(binary_path, files_limit=files_limit)

    def test_should_say_so_where_the_images_reach_the_limit(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        wrapper = self._get_wrapper_and_assets(tmp_path, image_count=3, files_limit=3)
        with caplog.at_level(logging.WARNING):
            wrapper.convert_pdf_to_pdfalto_xml(
                str(tmp_path / 'in.pdf'), str(tmp_path / 'out.lxml')
            )
        assert 'files_limit' in caplog.text

    def test_should_stay_quiet_where_the_images_stay_under_the_limit(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        wrapper = self._get_wrapper_and_assets(tmp_path, image_count=2, files_limit=3)
        with caplog.at_level(logging.WARNING):
            wrapper.convert_pdf_to_pdfalto_xml(
                str(tmp_path / 'in.pdf'), str(tmp_path / 'out.lxml')
            )
        assert 'files_limit' not in caplog.text

    def test_should_stay_quiet_without_a_limit(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        wrapper = self._get_wrapper_and_assets(tmp_path, image_count=9, files_limit=None)
        with caplog.at_level(logging.WARNING):
            wrapper.convert_pdf_to_pdfalto_xml(
                str(tmp_path / 'in.pdf'), str(tmp_path / 'out.lxml')
            )
        assert 'files_limit' not in caplog.text
