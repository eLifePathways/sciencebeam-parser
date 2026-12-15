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
from sciencebeam_parser.utils.xml_writer import XmlTreeWriter
from tests.test_utils import log_on_exception


@pytest.fixture(autouse=True)
def _patch_sciencebeam_parser_class_mock(
    sciencebeam_parser_class_mock: MagicMock
) -> Iterator[MagicMock]:
    with patch.object(
        generate_delft_data_module, 'ScienceBeamParser', sciencebeam_parser_class_mock
    ) as mock:
        yield mock


@log_on_exception
class TestRetokenizeSubdigits:
    def test_should_split_citation_tokens_at_subdigits_when_asked_to(
        self,
        tmp_path: Path
    ):
        tei_source_path = tmp_path / 'tei'
        tei_source_path.mkdir()
        output_path = tmp_path / 'output.data'
        xml_writer = XmlTreeWriter(TEI_E('tei'), element_maker=TEI_E)
        xml_writer.require_path(['text', 'back', 'listBibl', 'bibl'])
        xml_writer.append(TEI_E('biblScope', {'unit': 'page'}, 'e123'))
        (tei_source_path / 'sample.references.tei.xml').write_bytes(
            etree.tostring(xml_writer.root)
        )
        main([
            '--model-name=citation',
            f'--tei-source-path={tei_source_path}/*.tei.xml',
            f'--delft-output-path={output_path}',
            '--retokenize-subdigits'
        ])
        texts, labels, _features = load_data_and_labels_crf_file(str(output_path))
        assert [list(texts[0]), list(labels[0])] == [
            ['e', '123'], ['B-<pages>', 'I-<pages>']
        ]
        run_record = json.loads(Path(f'{output_path}.run.json').read_text(encoding='utf-8'))
        assert run_record['retokenize_subdigits'] is True

    def test_should_refuse_to_split_at_subdigits_for_another_model(
        self,
        tmp_path: Path
    ):
        with pytest.raises(ValueError, match='citation model only'):
            main([
                '--model-name=segmentation',
                f'--tei-source-path={tmp_path}/*.tei.xml',
                f'--delft-output-path={tmp_path}/output.data',
                '--retokenize-subdigits'
            ])
