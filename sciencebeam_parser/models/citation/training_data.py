import logging
from typing import Counter as CounterType, List, Optional

from lxml import etree

from sciencebeam_parser.document.tei.common import tei_xpath
from sciencebeam_parser.models.training_data import (
    AbstractTeiTrainingDataGenerator,
    AbstractTrainingTeiParser,
    TeiTrainingElementPath
)
from sciencebeam_parser.models.citation.extract import (
    get_detected_external_identifier_type_for_text
)
from sciencebeam_parser.models.citation.labels import IDENTIFIER_LABEL
from sciencebeam_parser.utils.tokenizer import (
    get_subdigit_tokenized_tokens,
    get_tokenized_tokens
)
from sciencebeam_parser.utils.xml import get_text_content

# training TEI element paths carry local names, whichever dialect was written
_IDNO_TAG = 'idno'


LOGGER = logging.getLogger(__name__)


# based on:
# https://github.com/kermitt2/grobid/blob/0.7.0/grobid-core/src/main/java/org/grobid/core/engines/CitationParser.java

ROOT_TRAINING_XML_ELEMENT_PATH = ['text', 'back', 'listBibl', 'bibl']

TRAINING_XML_ELEMENT_PATH_BY_LABEL = {
    '<title>': ROOT_TRAINING_XML_ELEMENT_PATH + ['title[@level="a"]'],
    '<author>': ROOT_TRAINING_XML_ELEMENT_PATH + ['author'],
    '<editor>': ROOT_TRAINING_XML_ELEMENT_PATH + ['editor'],
    '<institution>': ROOT_TRAINING_XML_ELEMENT_PATH + ['orgName'],
    '<collaboration>': ROOT_TRAINING_XML_ELEMENT_PATH + ['orgName[@type="collaboration"]'],
    '<journal>': ROOT_TRAINING_XML_ELEMENT_PATH + ['title[@level="j"]'],
    '<series>': ROOT_TRAINING_XML_ELEMENT_PATH + ['title[@level="s"]'],
    '<booktitle>': ROOT_TRAINING_XML_ELEMENT_PATH + ['title[@level="m"]'],
    '<date>': ROOT_TRAINING_XML_ELEMENT_PATH + ['date'],
    '<volume>': ROOT_TRAINING_XML_ELEMENT_PATH + ['biblScope[@unit="volume"]'],
    '<issue>': ROOT_TRAINING_XML_ELEMENT_PATH + ['biblScope[@unit="issue"]'],
    '<pages>': ROOT_TRAINING_XML_ELEMENT_PATH + ['biblScope[@unit="page"]'],
    '<publisher>': ROOT_TRAINING_XML_ELEMENT_PATH + ['publisher'],
    '<location>': ROOT_TRAINING_XML_ELEMENT_PATH + ['pubPlace'],
    '<tech>': ROOT_TRAINING_XML_ELEMENT_PATH + ['note[@type="report"]'],
    '<web>': ROOT_TRAINING_XML_ELEMENT_PATH + ['ptr[@type="web"]'],
    IDENTIFIER_LABEL: ROOT_TRAINING_XML_ELEMENT_PATH + ['idno'],
    '<note>': ROOT_TRAINING_XML_ELEMENT_PATH + ['note']
}


def _is_idno_path_step(path_step: str) -> bool:
    return path_step == _IDNO_TAG or path_step.startswith(_IDNO_TAG + '[')


class CitationTeiTrainingDataGenerator(AbstractTeiTrainingDataGenerator):
    DEFAULT_TEI_FILENAME_SUFFIX = '.references.tei.xml'

    def __init__(self):
        super().__init__(
            root_training_xml_element_path=ROOT_TRAINING_XML_ELEMENT_PATH,
            training_xml_element_path_by_label=TRAINING_XML_ELEMENT_PATH_BY_LABEL,
            use_tei_namespace=True,
            root_tag='TEI',
            default_tei_filename_suffix=(
                CitationTeiTrainingDataGenerator.DEFAULT_TEI_FILENAME_SUFFIX
            ),
            default_data_filename_suffix=None,
            default_tei_sub_directory='citation/corpus'
        )

    def get_post_processed_xml_root(self, xml_root: etree.ElementBase):
        for idno_element in tei_xpath(xml_root, '//tei:idno'):
            external_identifier_type = get_detected_external_identifier_type_for_text(
                get_text_content(idno_element)
            )
            if not external_identifier_type:
                continue
            idno_element.attrib['type'] = external_identifier_type
        return xml_root


def get_subdigit_retokenized_tokens(text: str) -> List[str]:
    """The tokens of `text`, each split again where the citation model splits it at inference."""
    return [
        subtoken
        for token in get_tokenized_tokens(text)
        for subtoken in get_subdigit_tokenized_tokens(token)
    ]


class CitationTrainingTeiParser(AbstractTrainingTeiParser):
    def __init__(self, retokenize_subdigits: bool = False) -> None:
        super().__init__(
            root_training_xml_element_path=ROOT_TRAINING_XML_ELEMENT_PATH,
            training_xml_element_path_by_label=(
                TRAINING_XML_ELEMENT_PATH_BY_LABEL
            ),
            tokenize_fn=(
                get_subdigit_retokenized_tokens
                if retokenize_subdigits
                else get_tokenized_tokens
            ),
        )

    def get_label_for_element_path(
        self,
        tei_training_element_path: TeiTrainingElementPath,
        text: str,
        unrecognised_path_counts: Optional[CounterType[str]] = None
    ) -> str:
        element_path = tei_training_element_path.get_path()
        if element_path and _is_idno_path_step(element_path[-1]):
            return IDENTIFIER_LABEL
        return super().get_label_for_element_path(
            tei_training_element_path,
            text=text,
            unrecognised_path_counts=unrecognised_path_counts
        )
