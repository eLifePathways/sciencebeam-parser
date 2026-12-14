"""The model artefacts of the selectable profiles, and the warm-up that lays them out."""
import argparse
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from sciencebeam_trainer_delft.utils.io import is_external_location

from sciencebeam_parser.app.parser import ScienceBeamParser
from sciencebeam_parser.app.profiles import get_selectable_profile_names
from sciencebeam_parser.model_artefacts.fetch import ArtefactKinds
from sciencebeam_parser.config.config import AppConfig
from sciencebeam_parser.models.model_impl_factory import EngineNames, get_engine_name_for_config
from sciencebeam_parser.processors.fulltext.config import FullTextProcessorConfig
from sciencebeam_parser.service.server import (
    get_app_config,
    get_base_app_config,
    get_default_profile_name
)


LOGGER = logging.getLogger(__name__)


# the alternatives `WapitiModelAdapter.load_from` tries, in its order
WAPITI_MODEL_FILE_NAMES = ('model.wapiti.gz', 'model.wapiti')


# fetched at runtime with credentials the image build does not have
CREDENTIALED_LOCATION_PREFIXES = ('gs://',)


def has_model_behind_credentials(config: AppConfig) -> bool:
    return any(
        str(model_config.get('path') or '').startswith(CREDENTIALED_LOCATION_PREFIXES)
        for model_config in config['models'].values()
    )


def get_image_profile_names(base_config: AppConfig) -> List[str]:
    """The selectable profiles whose models the image can carry."""
    config = get_app_config(base_config)
    return [
        name
        for name in get_selectable_profile_names(config, get_default_profile_name(base_config))
        if not has_model_behind_credentials(base_config.resolve_profile(name))
    ]


def get_file_entry(urls: Sequence[str], auto_uncompress: bool = True) -> dict:
    entry: dict = {'kind': ArtefactKinds.FILE, 'urls': list(urls)}
    if not auto_uncompress:
        entry['auto_uncompress'] = False
    return entry


def iter_sequence_model_entries(model_config: dict) -> Iterable[dict]:
    engine_name = get_engine_name_for_config(model_config)
    if engine_name == EngineNames.LLM:
        return
    path = model_config['path']
    if not is_external_location(path):
        return
    if engine_name == EngineNames.WAPITI:
        yield get_file_entry([f'{path}/{name}' for name in WAPITI_MODEL_FILE_NAMES])
    elif engine_name == EngineNames.DELFT:
        yield {'kind': ArtefactKinds.DELFT_MODEL, 'url': path}
    else:
        raise ValueError(f'no artefacts known for engine {engine_name!r}')


def iter_cv_model_entries(config: AppConfig) -> Iterable[dict]:
    if not FullTextProcessorConfig.from_app_config(config).use_cv_model:
        return
    cv_model_config = config.get('cv_models', {}).get('default') or {}
    path = cv_model_config.get('path')
    if not path or os.path.exists(path):
        return
    revision = cv_model_config.get('revision')
    if not revision:
        raise ValueError(f'cv model {path!r} has no revision to pin in the image')
    yield {'kind': ArtefactKinds.HF_SNAPSHOT, 'repo_id': path, 'revision': revision}


def iter_lookup_entries(config: AppConfig) -> Iterable[dict]:
    for lookup_config in config.get('lookup', {}).values():
        for path in lookup_config.get('paths', []):
            if is_external_location(path):
                yield get_file_entry([path])


def iter_profile_entries(config: AppConfig) -> Iterable[dict]:
    model_configs = list(config['models'].values())
    for model_config in model_configs:
        yield from iter_sequence_model_entries(model_config)
    if any(get_engine_name_for_config(c) == EngineNames.WAPITI for c in model_configs):
        install_source = config.get('wapiti', {}).get('install_source')
        if install_source:
            yield get_file_entry([install_source], auto_uncompress=False)
    yield from iter_cv_model_entries(config)


def get_artefact_entries(base_config: AppConfig, profile_names: Sequence[str]) -> List[dict]:
    """The artefacts the parser fetches to serve `profile_names`, without duplicates."""
    entries_by_key: Dict[str, dict] = {}
    configs = [get_app_config(base_config)] + [
        base_config.resolve_profile(name) for name in profile_names
    ]
    if is_external_location(configs[0].get('pdfalto', {}).get('path') or ''):
        raise ValueError('a pdfalto binary fetched from a URL cannot be built into the image')
    for entry in iter_lookup_entries(configs[0]):
        entries_by_key.setdefault(json.dumps(entry, sort_keys=True), entry)
    for config in configs[1:]:
        for entry in iter_profile_entries(config):
            entries_by_key.setdefault(json.dumps(entry, sort_keys=True), entry)
    return list(entries_by_key.values())


def get_artefact_location(entry: dict) -> str:
    """The artefact's path as the configuration gives it."""
    if entry['kind'] == ArtefactKinds.FILE:
        return entry['urls'][0]
    if entry['kind'] == ArtefactKinds.HF_SNAPSHOT:
        return entry['repo_id'] + '/'
    return entry['url']


def get_licence_name_for_location(licences_config: dict, location: str) -> str:
    names = [
        name
        for name, licence_config in licences_config.items()
        if any(location.startswith(source) for source in licence_config['sources'])
    ]
    if len(names) != 1:
        raise ValueError(f'{location!r} matches {len(names)} of `licences`, not one: {names!r}')
    return names[0]


def get_licence_entries(licences_config: dict, artefact_entries: Sequence[dict]) -> List[dict]:
    """The licence text of each source the artefacts come from."""
    names = dict.fromkeys(
        get_licence_name_for_location(licences_config, get_artefact_location(entry))
        for entry in artefact_entries
    )
    return [{'name': name, 'url': licences_config[name]['text']} for name in names]


def write_artefact_list(output_path: str):
    base_config = get_base_app_config()
    artefact_entries = get_artefact_entries(base_config, get_image_profile_names(base_config))
    licence_entries = get_licence_entries(
        get_app_config(base_config).get('licences', {}), artefact_entries
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(
        json.dumps({'artefacts': artefact_entries, 'licences': licence_entries}, indent=2) + '\n',
        encoding='utf-8'
    )


class ArtefactsWrittenError(RuntimeError):
    pass


def iter_files_changed_since(source_dir: str, since: float) -> Iterable[str]:
    """The files below `source_dir` whose inode changed after `since`.

    By inode change time, which extracting an archive sets even where it keeps the
    archive's modification times.
    """
    for root, _, file_names in os.walk(source_dir):
        for file_name in file_names:
            path = os.path.join(root, file_name)
            if os.lstat(path).st_ctime >= since:
                yield path


def copy_files_changed_since(source_dir: str, since: float, target_dir: str):
    for source_path in iter_files_changed_since(source_dir, since):
        target_path = os.path.join(target_dir, os.path.relpath(source_path, source_dir))
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        shutil.copy2(source_path, target_path, follow_symlinks=False)


def warm():
    """Loads every model of every selectable profile, which builds what is built on first use."""
    base_config = get_base_app_config()
    parser = ScienceBeamParser.from_config(get_app_config(base_config), base_config=base_config)
    for profile_name in get_image_profile_names(base_config):
        LOGGER.info('warming profile: %r', profile_name)
        parser.profile_registry.get_bundle(profile_name).preload()


def warm_and_copy_written_files(artefacts_dir: str, written_files_dir: str):
    started = time.time()
    warm()
    os.makedirs(written_files_dir, exist_ok=True)
    copy_files_changed_since(artefacts_dir, started, written_files_dir)


def warm_and_fail_if_written(artefacts_dir: str):
    started = time.time()
    warm()
    written_files = list(iter_files_changed_since(artefacts_dir, started))
    if written_files:
        raise ArtefactsWrittenError(f'loading the models in the image wrote {written_files!r}')


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    list_parser = subparsers.add_parser(
        'list', help='write the artefacts the selectable profiles fetch, as JSON'
    )
    list_parser.add_argument('--output', required=True)
    subparsers.add_parser('profiles', help='print the profiles whose models are in the image')
    warm_parser = subparsers.add_parser('warm')
    warm_parser.add_argument('--artefacts-dir')
    warm_output_group = warm_parser.add_mutually_exclusive_group()
    warm_output_group.add_argument(
        '--written-files-dir',
        help='where to copy the files the warm-up wrote below --artefacts-dir'
    )
    warm_output_group.add_argument(
        '--fail-if-written',
        action='store_true',
        help='fail if the warm-up wrote anything below --artefacts-dir'
    )
    args = parser.parse_args(argv)
    if (args.command == 'warm' and not args.artefacts_dir
            and (args.written_files_dir or args.fail_if_written)):
        parser.error('--written-files-dir and --fail-if-written need --artefacts-dir')
    return args


def main(argv: Optional[Sequence[str]] = None):
    args = parse_args(argv)
    if args.command == 'list':
        write_artefact_list(args.output)
    elif args.command == 'profiles':
        print('\n'.join(get_image_profile_names(get_base_app_config())))
    elif args.written_files_dir:
        warm_and_copy_written_files(args.artefacts_dir, args.written_files_dir)
    elif args.fail_if_written:
        warm_and_fail_if_written(args.artefacts_dir)
    else:
        warm()


if __name__ == '__main__':
    logging.basicConfig(level='INFO')
    main()
