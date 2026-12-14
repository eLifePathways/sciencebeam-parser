from pathlib import Path

from sciencebeam_trainer_delft.utils.download_manager import DownloadManager

from sciencebeam_parser.model_artefacts.fetch import fetch_file_from_alternatives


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
