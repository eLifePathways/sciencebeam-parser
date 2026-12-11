import os
import time
from pathlib import Path

import pytest

from sciencebeam_parser.baking.bake import (
    DEFAULT_MANIFEST_PATH,
    copy_files_changed_since,
    get_artefact_entries,
    get_baked_profile_names,
    iter_cv_model_entries,
    iter_sequence_model_entries,
    load_manifest,
    without_checksum
)
from sciencebeam_parser.baking.fetch import ArtefactKinds
from sciencebeam_parser.config.config import AppConfig
from sciencebeam_parser.service.server import get_base_app_config


class TestShippedManifest:
    def test_should_list_what_the_shipped_configuration_fetches(self):
        base_config = get_base_app_config()
        manifest = load_manifest(DEFAULT_MANIFEST_PATH)
        profile_names = get_baked_profile_names(base_config)
        message = f'{DEFAULT_MANIFEST_PATH} is out of date: run `make dev-update-baked-artefacts`'
        assert manifest['profiles'] == profile_names, message
        assert [
            without_checksum(entry)
            for entry in manifest['artefacts']
            if entry['kind'] != ArtefactKinds.LICENCE
        ] == get_artefact_entries(base_config, profile_names), message

    def test_should_have_a_checksum_for_every_artefact(self):
        manifest = load_manifest(DEFAULT_MANIFEST_PATH)
        assert all(entry.get('sha256') for entry in manifest['artefacts'])


class TestIterSequenceModelEntries:
    def test_should_try_the_compressed_wapiti_model_first(self):
        assert list(iter_sequence_model_entries({
            'engine': 'wapiti', 'path': 'https://host/models/model1'
        })) == [{'kind': 'file', 'urls': [
            'https://host/models/model1/model.wapiti.gz',
            'https://host/models/model1/model.wapiti'
        ]}]

    def test_should_fetch_a_delft_model_as_a_model(self):
        assert list(iter_sequence_model_entries({
            'engine': 'delft', 'path': 'hf://owner1/repo1@revision1/model1'
        })) == [{'kind': 'delft_model', 'url': 'hf://owner1/repo1@revision1/model1'}]

    def test_should_fetch_nothing_for_a_local_model_or_an_llm(self):
        assert not list(iter_sequence_model_entries({'engine': 'delft', 'path': 'data/model1'}))
        assert not list(iter_sequence_model_entries({'engine': 'llm'}))


class TestIterCvModelEntries:
    def test_should_refuse_a_cv_model_without_a_revision(self):
        config = AppConfig({
            'processors': {'fulltext': {'use_cv_model': True}},
            'cv_models': {'default': {'path': 'owner1/model1'}}
        })
        with pytest.raises(ValueError, match='no revision'):
            list(iter_cv_model_entries(config))


class TestCopyFilesChangedSince:
    def test_should_copy_the_files_written_since_even_with_an_old_mtime(self, tmp_path: Path):
        source_dir = tmp_path / 'artefacts'
        (source_dir / 'downloads').mkdir(parents=True)
        (source_dir / 'downloads' / 'fetched.bin').write_bytes(b'fetched')
        time.sleep(0.05)
        since = time.time()
        time.sleep(0.05)
        (source_dir / 'downloads' / 'extracted').mkdir()
        (source_dir / 'downloads' / 'extracted' / 'source1.c').write_bytes(b'extracted')
        os.utime(source_dir / 'downloads' / 'extracted' / 'source1.c', (0, 0))

        copy_files_changed_since(str(source_dir), since, str(tmp_path / 'written'))

        assert sorted(
            p.relative_to(tmp_path / 'written').as_posix()
            for p in (tmp_path / 'written').rglob('*') if p.is_file()
        ) == ['downloads/extracted/source1.c']
