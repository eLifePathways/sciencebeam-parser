import io
import tarfile
from pathlib import Path

import pytest
from sciencebeam_trainer_delft.utils.download_manager import DownloadManager

from sciencebeam_parser.baking.fetch import (
    ArtefactChecksumError,
    fetch_artefacts,
    fetch_file_from_alternatives,
    get_file_sha256,
    get_sha256
)


def _write_tar(path: Path, mtime: int):
    with tarfile.open(path, 'w:gz') as tar:
        data = b'model data'
        info = tarfile.TarInfo('model1/model.bin')
        info.size = len(data)
        info.mtime = mtime
        tar.addfile(info, io.BytesIO(data))


class TestFetchFileFromAlternatives:
    def test_should_take_the_first_alternative_there_is(self, tmp_path: Path):
        existing_file = tmp_path / 'source' / 'model.bin'
        existing_file.parent.mkdir()
        existing_file.write_bytes(b'model data')
        local_file = fetch_file_from_alternatives(
            DownloadManager(download_dir=str(tmp_path / 'downloads')),
            [(tmp_path / 'source' / 'missing.bin').as_uri(), existing_file.as_uri()]
        )
        assert Path(local_file).read_bytes() == b'model data'


class TestGetSha256:
    def test_should_hash_an_archive_by_its_files_not_its_bytes(self, tmp_path: Path):
        _write_tar(tmp_path / 'archive1.tar.gz', mtime=1)
        _write_tar(tmp_path / 'archive2.tar.gz', mtime=2)
        assert (
            get_file_sha256(str(tmp_path / 'archive1.tar.gz'))
            != get_file_sha256(str(tmp_path / 'archive2.tar.gz'))
        )
        assert (
            get_sha256(str(tmp_path / 'archive1.tar.gz'))
            == get_sha256(str(tmp_path / 'archive2.tar.gz'))
        )


class TestFetchArtefacts:
    @pytest.fixture(name='file_entry')
    def _file_entry(self, tmp_path: Path) -> dict:
        source_file = tmp_path / 'source' / 'lexicon1.txt'
        source_file.parent.mkdir()
        source_file.write_bytes(b'word1\n')
        return {'kind': 'file', 'urls': [source_file.as_uri()]}

    def _fetch(self, entries: list, tmp_path: Path, **kwargs) -> list:
        return fetch_artefacts(
            entries,
            download_dir=str(tmp_path / 'downloads'),
            hf_home=str(tmp_path / 'huggingface'),
            licence_dir=str(tmp_path / 'licences'),
            **kwargs
        )

    def test_should_set_the_checksum_when_updating(self, file_entry: dict, tmp_path: Path):
        updated_entries = self._fetch([file_entry], tmp_path, update_checksums=True)
        source_path = str(tmp_path / 'source' / 'lexicon1.txt')
        assert updated_entries[0]['sha256'] == get_file_sha256(source_path)

    def test_should_fail_on_a_checksum_that_differs(self, file_entry: dict, tmp_path: Path):
        with pytest.raises(ArtefactChecksumError):
            self._fetch([{**file_entry, 'sha256': '0' * 64}], tmp_path)
