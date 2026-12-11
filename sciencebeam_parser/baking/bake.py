"""The artefacts an image bakes for its selectable profiles, and the warm-up that lays them out."""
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
from sciencebeam_parser.baking.fetch import ArtefactKinds, fetch_artefacts
from sciencebeam_parser.config.config import AppConfig
from sciencebeam_parser.models.model_impl_factory import EngineNames, get_engine_name_for_config
from sciencebeam_parser.processors.fulltext.config import FullTextProcessorConfig
from sciencebeam_parser.service.server import (
    get_app_config,
    get_base_app_config,
    get_default_profile_name
)


LOGGER = logging.getLogger(__name__)


DEFAULT_MANIFEST_PATH = 'docker/baked-artefacts.json'

# the alternatives `WapitiModelAdapter.load_from` tries, in its order
WAPITI_MODEL_FILE_NAMES = ('model.wapiti.gz', 'model.wapiti')


def get_baked_profile_names(base_config: AppConfig) -> List[str]:
    config = get_app_config(base_config)
    return get_selectable_profile_names(config, get_default_profile_name(base_config))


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
        raise ValueError(f'cv model {path!r} has no revision to bake')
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
        raise ValueError('a pdfalto binary fetched from a URL is not baked')
    for entry in iter_lookup_entries(configs[0]):
        entries_by_key.setdefault(json.dumps(entry, sort_keys=True), entry)
    for config in configs[1:]:
        for entry in iter_profile_entries(config):
            entries_by_key.setdefault(json.dumps(entry, sort_keys=True), entry)
    return list(entries_by_key.values())


def without_checksum(entry: dict) -> dict:
    return {key: value for key, value in entry.items() if key != 'sha256'}


def load_manifest(manifest_path: str) -> dict:
    return json.loads(Path(manifest_path).read_text(encoding='utf-8'))


def update_manifest(manifest_path: str, download_dir: str, hf_home: str, licence_dir: str):
    """Writes the artefacts the shipped configuration names, each with the sha256 fetched now.

    The licences are kept as the manifest lists them: nothing in the configuration names them.
    """
    base_config = get_base_app_config()
    manifest = load_manifest(manifest_path) if os.path.exists(manifest_path) else {}
    licence_entries = [
        without_checksum(entry)
        for entry in manifest.get('artefacts', [])
        if entry['kind'] == ArtefactKinds.LICENCE
    ]
    profile_names = get_baked_profile_names(base_config)
    entries = fetch_artefacts(
        get_artefact_entries(base_config, profile_names) + licence_entries,
        download_dir=download_dir,
        hf_home=hf_home,
        licence_dir=licence_dir,
        update_checksums=True
    )
    Path(manifest_path).write_text(
        json.dumps({'profiles': profile_names, 'artefacts': entries}, indent=2) + '\n',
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
    for profile_name in parser.profile_registry.get_available_profile_names():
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
        raise ArtefactsWrittenError(f'loading the baked models wrote {written_files!r}')


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    update_parser = subparsers.add_parser('update-manifest')
    update_parser.add_argument('--manifest', default=DEFAULT_MANIFEST_PATH)
    update_parser.add_argument('--download-dir', required=True)
    update_parser.add_argument('--hf-home', required=True)
    update_parser.add_argument('--licence-dir', required=True)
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
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None):
    args = parse_args(argv)
    if args.command == 'update-manifest':
        update_manifest(
            args.manifest,
            download_dir=args.download_dir,
            hf_home=args.hf_home,
            licence_dir=args.licence_dir
        )
    elif args.written_files_dir:
        warm_and_copy_written_files(args.artefacts_dir, args.written_files_dir)
    elif args.fail_if_written:
        warm_and_fail_if_written(args.artefacts_dir)
    else:
        warm()


if __name__ == '__main__':
    logging.basicConfig(level='INFO')
    main()
