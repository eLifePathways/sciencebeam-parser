import json
import os
import time
from pathlib import Path

import pytest

from sciencebeam_parser.model_artefacts.cli import (
    ArtefactsWrittenError,
    copy_files_changed_since,
    get_artefact_entries,
    get_image_profile_names,
    get_licence_entries,
    iter_cv_model_entries,
    iter_sequence_model_entries,
    parse_args,
    warm_and_fail_if_written,
    write_artefact_list
)
from sciencebeam_parser.model_artefacts.fetch import ArtefactKinds
from sciencebeam_parser.config.config import AppConfig


@pytest.fixture(autouse=True)
def _without_config_environment_variables(monkeypatch: pytest.MonkeyPatch):
    for name in list(os.environ):
        if name.startswith('SCIENCEBEAM_PARSER__'):
            monkeypatch.delenv(name)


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
    'source2': {'text': 'https://host2/LICENSE', 'sources': ['https://host2/', 'owner2/model2/']}
}


class TestGetLicenceEntries:
    def test_should_list_each_source_once(self):
        assert get_licence_entries(LICENCES_CONFIG, [
            {'kind': 'file', 'urls': ['https://host2/model1/model.wapiti.gz']},
            {'kind': 'hf_snapshot', 'repo_id': 'owner2/model2', 'revision': 'revision1'}
        ]) == [{'name': 'source2', 'url': 'https://host2/LICENSE'}]

    def test_should_not_match_a_hub_repo_whose_name_extends_a_source(self):
        with pytest.raises(ValueError, match='matches 0'):
            get_licence_entries(LICENCES_CONFIG, [
                {'kind': 'hf_snapshot', 'repo_id': 'owner2/model2-v2', 'revision': 'revision1'}
            ])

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


WAPITI_INSTALL_SOURCE = 'https://host1/wapiti.tar.gz'
WAPITI_HEADER_MODEL = {'engine': 'wapiti', 'path': 'https://host1/header'}
DELFT_HEADER_MODEL = {'engine': 'delft', 'path': 'https://host1/delft-header'}


def get_base_config_with_profiles(profiles: dict, **props) -> AppConfig:
    return AppConfig({
        'models': {},
        'wapiti': {'install_source': WAPITI_INSTALL_SOURCE},
        'profiles': profiles,
        **props
    })


class TestGetArtefactEntries:
    def test_should_list_a_model_two_profiles_share_once(self):
        base_config = get_base_config_with_profiles({
            'profile1': {'models': {'header': WAPITI_HEADER_MODEL}},
            'profile2': {'models': {'header': WAPITI_HEADER_MODEL}}
        })
        entries = get_artefact_entries(base_config, ['profile1', 'profile2'])
        assert [entry['urls'][0] for entry in entries] == [
            'https://host1/header/model.wapiti.gz', WAPITI_INSTALL_SOURCE
        ]

    def test_should_not_list_the_wapiti_source_without_a_wapiti_model(self):
        base_config = get_base_config_with_profiles({
            'profile1': {'models': {'header': DELFT_HEADER_MODEL}}
        })
        assert get_artefact_entries(base_config, ['profile1']) == [
            {'kind': ArtefactKinds.DELFT_MODEL, 'url': DELFT_HEADER_MODEL['path']}
        ]

    def test_should_list_external_lookups(self):
        base_config = get_base_config_with_profiles(
            {}, lookup={'country': {'paths': ['https://host1/country.xml', 'local/city.xml']}}
        )
        assert get_artefact_entries(base_config, []) == [
            {'kind': ArtefactKinds.FILE, 'urls': ['https://host1/country.xml']}
        ]

    def test_should_refuse_a_pdfalto_binary_from_a_url(self):
        base_config = get_base_config_with_profiles(
            {}, pdfalto={'path': 'https://host1/pdfalto.zip'}
        )
        with pytest.raises(ValueError, match='pdfalto'):
            get_artefact_entries(base_config, [])


class TestGetImageProfileNames:
    def test_should_leave_out_a_profile_with_a_model_behind_credentials(self):
        base_config = get_base_config_with_profiles({
            'profile1': {'models': {'header': DELFT_HEADER_MODEL}},
            'profile2': {'models': {'header': {'path': 'gs://bucket1/header-model1'}}}
        }, selectable_profiles=['profile1', 'profile2'])
        assert get_image_profile_names(base_config) == ['profile1']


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


class TestWarmAndFailIfWritten:
    def test_should_fail_when_the_warm_up_writes_below_the_artefacts_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        def warm_writing_a_file():
            time.sleep(0.05)
            (tmp_path / 'built.bin').write_bytes(b'built')
        monkeypatch.setattr('sciencebeam_parser.model_artefacts.cli.warm', warm_writing_a_file)
        with pytest.raises(ArtefactsWrittenError, match='built.bin'):
            warm_and_fail_if_written(str(tmp_path))

    def test_should_pass_when_the_warm_up_writes_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        (tmp_path / 'fetched.bin').write_bytes(b'fetched')
        time.sleep(0.05)
        monkeypatch.setattr('sciencebeam_parser.model_artefacts.cli.warm', lambda: None)
        warm_and_fail_if_written(str(tmp_path))


class TestParseArgs:
    @pytest.mark.parametrize('option', [['--fail-if-written'], ['--written-files-dir', 'written']])
    def test_should_require_the_artefacts_dir_to_check_for_written_files(
        self, option: list, capsys: pytest.CaptureFixture
    ):
        with pytest.raises(SystemExit):
            parse_args(['warm', *option])
        assert 'need --artefacts-dir' in capsys.readouterr().err

    def test_should_check_for_written_files_below_the_artefacts_dir(self):
        args = parse_args(['warm', '--fail-if-written', '--artefacts-dir', 'artefacts'])
        assert (args.artefacts_dir, args.fail_if_written) == ('artefacts', True)
