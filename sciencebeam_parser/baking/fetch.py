"""Fetches baked artefacts, laid out as the parser caches them, and their licences.

Imports nothing from `sciencebeam_parser`: the image's fetch stage copies this
file alone, so that its layer survives changes to the rest of the package.
"""
import argparse
import json
import logging
import os
from pathlib import Path
from typing import List, Optional, Sequence

from sciencebeam_trainer_delft.sequence_labelling.saving import ModelLoader
from sciencebeam_trainer_delft.utils.download_manager import DownloadManager
from sciencebeam_trainer_delft.utils.io import copy_file


LOGGER = logging.getLogger(__name__)


class ArtefactKinds:
    FILE = 'file'
    DELFT_MODEL = 'delft_model'
    HF_SNAPSHOT = 'hf_snapshot'


def fetch_file_from_alternatives(
    download_manager: DownloadManager,
    urls: Sequence[str],
    auto_uncompress: bool = True
) -> str:
    """The first of `urls` there is, the way the parser tries them."""
    for url in urls:
        try:
            return download_manager.download(url, auto_uncompress=auto_uncompress)
        except FileNotFoundError:
            LOGGER.info('not found, trying the next alternative: %s', url)
    raise FileNotFoundError(f'none of {urls!r} found')


def fetch_hf_snapshot(repo_id: str, revision: str, hf_home: str) -> str:
    from huggingface_hub import snapshot_download  # pylint: disable=import-outside-toplevel
    return snapshot_download(
        repo_id, revision=revision, cache_dir=os.path.join(hf_home, 'hub')
    )


def fetch_artefact(entry: dict, download_dir: str, hf_home: str) -> str:
    """The local path of the artefact `entry` names, fetched when it is not there."""
    download_manager = DownloadManager(download_dir=download_dir)
    kind = entry['kind']
    if kind == ArtefactKinds.FILE:
        return fetch_file_from_alternatives(
            download_manager, entry['urls'], auto_uncompress=entry.get('auto_uncompress', True)
        )
    if kind == ArtefactKinds.DELFT_MODEL:
        return ModelLoader(download_manager=download_manager).download_model(entry['url'])
    if kind == ArtefactKinds.HF_SNAPSHOT:
        return fetch_hf_snapshot(entry['repo_id'], entry['revision'], hf_home=hf_home)
    raise ValueError(f'unknown artefact kind: {kind!r}')


def fetch_licences(licences: List[dict], licence_dir: str):
    for licence in licences:
        copy_file(licence['url'], os.path.join(licence_dir, licence['name']))


def load_json(path: str):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artefacts', required=True)
    parser.add_argument('--licences', required=True)
    parser.add_argument('--download-dir', required=True)
    parser.add_argument('--hf-home', required=True)
    parser.add_argument('--licence-dir', required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None):
    args = parse_args(argv)
    for entry in load_json(args.artefacts):
        LOGGER.info('fetching: %r', entry)
        fetch_artefact(entry, download_dir=args.download_dir, hf_home=args.hf_home)
    fetch_licences(load_json(args.licences), licence_dir=args.licence_dir)


if __name__ == '__main__':
    logging.basicConfig(level='INFO')
    main()
