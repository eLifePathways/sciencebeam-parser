import json
from pathlib import Path
from typing import Iterator
from unittest.mock import MagicMock, patch

import pytest
from lxml import etree

from sciencebeam_trainer_delft.sequence_labelling.reader import (
    load_data_and_labels_crf_file
)

from sciencebeam_parser.document.tei.common import TEI_E
import sciencebeam_parser.training.cli.generate_delft_data as generate_delft_data_module
from sciencebeam_parser.training.cli.generate_delft_data import main
from tests.test_utils import log_on_exception


@pytest.fixture(autouse=True)
def _patch_sciencebeam_parser_class_mock(
    sciencebeam_parser_class_mock: MagicMock
) -> Iterator[MagicMock]:
    with patch.object(
        generate_delft_data_module, 'ScienceBeamParser', sciencebeam_parser_class_mock
    ) as mock:
        yield mock


def _write_citation_tei(tei_path: Path, document_id: str, titles) -> None:
    tei_path.mkdir(parents=True, exist_ok=True)
    root = TEI_E('tei', TEI_E('text', TEI_E('back', TEI_E('listBibl', *[
        TEI_E('bibl', TEI_E('title', title)) for title in titles
    ]))))
    (tei_path / f'{document_id}.references.tei.xml').write_bytes(etree.tostring(root))


CONTENT_HASH = 'v2:sha256:0123'


def _write_record(records_path: Path, document_id: str, issues_list) -> str:
    records_path.mkdir(parents=True, exist_ok=True)
    (records_path / f'{document_id}.citation.quality.json').write_text(json.dumps({
        'document_id': document_id,
        'labelled_content_hash': CONTENT_HASH,
        'written': True,
        'jats': {'status': 'ok', 'reference_count': len(issues_list)},
        'entity_element_count': len(issues_list),
        'references': [
            {'issues': issues, 'unlabelled_share': 0.0} for issues in issues_list
        ],
    }), encoding='utf-8')
    return str(records_path / '*.quality.json')


@log_on_exception
class TestLowConfidenceReferences:
    def _run(
        self, tmp_path: Path, *extra: str,
        titles=('Tidal bay', 'Sediment drift', 'Harbour silt'),
        verdict=None
    ):
        corpus_path = tmp_path / 'train' / 'ore' / 'citation'
        _write_citation_tei(corpus_path / 'corpus' / 'tei', 'paper', titles)
        record_path = _write_record(corpus_path / 'quality', 'paper', [
            [], ["year '2019' not labelled"], []
        ])
        if verdict:
            (corpus_path / 'verdict').mkdir()
            (corpus_path / 'verdict' / 'paper.citation.verdict.json').write_text(json.dumps({
                'verdict': verdict, 'labelled_content_hash': CONTENT_HASH
            }), encoding='utf-8')
        output_path = tmp_path / 'output.data'
        main([
            '--model-name=citation',
            f'--tei-source-path={corpus_path}/corpus/tei/*.tei.xml',
            f'--quality-record-path={record_path}',
            f'--delft-output-path={output_path}',
            *extra
        ])
        texts, _labels, _features = load_data_and_labels_crf_file(str(output_path))
        return [list(text) for text in texts], output_path

    def test_should_leave_out_a_reference_generation_found_an_issue_with(self, tmp_path: Path):
        texts, output_path = self._run(tmp_path, '--quality-filter')
        assert texts == [['Tidal', 'bay'], ['Harbour', 'silt']]
        row = json.loads(
            Path(f'{output_path}.quality.jsonl').read_text(encoding='utf-8')
        )
        assert row['excluded_reference_count'] == 1

    def test_should_keep_every_reference_without_the_filter(self, tmp_path: Path):
        texts, _output_path = self._run(tmp_path, '--no-quality-filter')
        assert len(texts) == 3

    def test_should_keep_every_reference_where_the_tei_holds_a_different_number(
        self, tmp_path: Path
    ):
        texts, output_path = self._run(
            tmp_path, '--quality-filter',
            titles=('Tidal bay', 'Sediment drift', 'Harbour silt', 'Estuary mud')
        )
        assert len(texts) == 4
        row = json.loads(
            Path(f'{output_path}.quality.jsonl').read_text(encoding='utf-8')
        )
        assert 'excluded_reference_count' not in row

    def test_should_keep_every_reference_of_an_accepted_document(self, tmp_path: Path):
        texts, output_path = self._run(tmp_path, '--quality-filter', verdict='accepted')
        assert len(texts) == 3
        row = json.loads(
            Path(f'{output_path}.quality.jsonl').read_text(encoding='utf-8')
        )
        assert row['review'] == 'accepted'
