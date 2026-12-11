import json
import os
import time
from pathlib import Path

import pytest

from sciencebeam_parser.model_artefacts.cli import (
    copy_files_changed_since,
    get_licence_entries,
    iter_cv_model_entries,
    iter_sequence_model_entries,
    write_artefact_list
)
from sciencebeam_parser.model_artefacts.fetch import ArtefactKinds
from sciencebeam_parser.config.config import AppConfig


class TestWriteArtefactList:
    def test_should_list_the_shipped_configuration_without_a_network(self, tmp_path: Path):
        output_path = tmp_path / 'artefacts.json'
        write_artefact_list(str(output_path))
        artefacts = json.loads(output_path.read_text(encoding='utf-8'))
        assert {entry['kind'] for entry in artefacts['artefacts']} == {
            ArtefactKinds.FILE, ArtefactKinds.DELFT_MODEL, ArtefactKinds.HF_SNAPSHOT
        }
        assert artefacts['licences']


LICENCES_CONFIG = {
    'source1': {'text': 'https://host1/LICENSE', 'sources': ['https://host1/']},
    'source2': {'text': 'https://host2/LICENSE', 'sources': ['https://host2/', 'owner2/']}
}


class TestGetLicenceEntries:
    def test_should_list_each_source_once(self):
        assert get_licence_entries(LICENCES_CONFIG, [
            {'kind': 'file', 'urls': ['https://host2/model1/model.wapiti.gz']},
            {'kind': 'hf_snapshot', 'repo_id': 'owner2/model2', 'revision': 'revision1'}
        ]) == [{'name': 'source2', 'url': 'https://host2/LICENSE'}]

    def test_should_refuse_an_artefact_without_a_licence(self):
        with pytest.raises(ValueError, match='matches 0'):
            get_licence_entries(LICENCES_CONFIG, [
                {'kind': 'delft_model', 'url': 'https://host3/model1'}
            ])

    def test_should_refuse_an_artefact_with_two_licences(self):
        with pytest.raises(ValueError, match='matches 2'):
            get_licence_entries(
                {**LICENCES_CONFIG, 'source3': {'text': 'x', 'sources': ['https://host1/a']}},
                [{'kind': 'delft_model', 'url': 'https://host1/a/model1'}]
            )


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
