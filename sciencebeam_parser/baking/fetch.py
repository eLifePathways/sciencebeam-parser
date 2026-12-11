"""Fetches what a manifest of baked artefacts lists, laid out as the parser caches it.

Imports nothing from `sciencebeam_parser`: the image's fetch stage copies this
file alone, so that its layer survives changes to the rest of the package.
"""
import argparse
import hashlib
import json
import logging
import os
import tarfile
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
    LICENCE = 'licence'


class ArtefactChecksumError(RuntimeError):
    pass


def get_file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def get_directory_sha256(path: str) -> str:
    """Of the relative path and content of every file below `path`, in path order."""
    digest = hashlib.sha256()
    root = Path(path)
    for file_path in sorted(p for p in root.rglob('*') if p.is_file()):
        relative_path = file_path.relative_to(root).as_posix()
        digest.update(f'{relative_path}\0{get_file_sha256(str(file_path))}\n'.encode('utf-8'))
    return digest.hexdigest()


def get_tar_contents_sha256(path: str) -> str:
    """Of the path and content of every file in the archive, in path order.

    GitHub generates a commit's archive on request, and its bytes differ between
    requests while its files do not.
    """
    digest = hashlib.sha256()
    with tarfile.open(path) as tar:
        for member in sorted((m for m in tar.getmembers() if m.isfile()), key=lambda m: m.name):
            fp = tar.extractfile(member)
            assert fp is not None
            content_sha256 = hashlib.sha256(fp.read()).hexdigest()
            digest.update(f'{member.name}\0{content_sha256}\n'.encode('utf-8'))
    return digest.hexdigest()


def get_sha256(path: str) -> str:
    if os.path.isdir(path):
        return get_directory_sha256(path)
    if tarfile.is_tarfile(path):
        return get_tar_contents_sha256(path)
    return get_file_sha256(path)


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


def fetch_artefact(
    entry: dict,
    download_dir: str,
    hf_home: str,
    licence_dir: str
) -> str:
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
    if kind == ArtefactKinds.LICENCE:
        local_path = os.path.join(licence_dir, entry['name'])
        copy_file(entry['url'], local_path)
        return local_path
    raise ValueError(f'unknown artefact kind: {kind!r}')


def fetch_artefacts(
    entries: List[dict],
    download_dir: str,
    hf_home: str,
    licence_dir: str,
    update_checksums: bool = False
) -> List[dict]:
    """Fetches every entry and checks it against its `sha256`, or sets it when updating."""
    updated_entries = []
    for entry in entries:
        LOGGER.info('fetching: %r', entry)
        local_path = fetch_artefact(
            entry, download_dir=download_dir, hf_home=hf_home, licence_dir=licence_dir
        )
        sha256 = get_sha256(local_path)
        if update_checksums:
            entry = {**entry, 'sha256': sha256}
        elif sha256 != entry.get('sha256'):
            raise ArtefactChecksumError(
                f'{entry!r} fetched to {local_path!r} with sha256 {sha256}'
            )
        updated_entries.append(entry)
    return updated_entries


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--download-dir', required=True)
    parser.add_argument('--hf-home', required=True)
    parser.add_argument('--licence-dir', required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None):
    args = parse_args(argv)
    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    fetch_artefacts(
        manifest['artefacts'],
        download_dir=args.download_dir,
        hf_home=args.hf_home,
        licence_dir=args.licence_dir
    )


if __name__ == '__main__':
    logging.basicConfig(level='INFO')
    main()
