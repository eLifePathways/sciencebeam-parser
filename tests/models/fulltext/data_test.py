from typing import Dict

from sciencebeam_parser.document.layout_document import LayoutBlock, LayoutDocument
from sciencebeam_parser.models.data import (
    DEFAULT_DOCUMENT_FEATURES_CONTEXT,
    CalloutTypes,
    DocumentFeaturesContext,
    ReferenceCallouts
)
from sciencebeam_parser.models.fulltext.data import FullTextDataGenerator


def _get_feature_by_token(
    text: str,
    feature_name: str,
    document_features_context: DocumentFeaturesContext
) -> Dict[str, str]:
    generator = FullTextDataGenerator(document_features_context)
    index = generator.feature_names.index(feature_name)
    return {
        model_data.data_line.split()[0]: model_data.data_line.split()[index]
        for model_data in generator.iter_model_data_for_layout_document(
            LayoutDocument.for_blocks([LayoutBlock.for_text(text)])
        )
    }


QUILL_AND_12 = DocumentFeaturesContext(reference_callouts=ReferenceCallouts(
    known_texts=frozenset({'Quill', '12'}),
    callout_type=CalloutTypes.NUMBER
))


class TestFullTextDataGeneratorCalloutFeatures:
    def test_should_mark_nothing_known_without_reference_callouts(self):
        assert set(_get_feature_by_token(
            'Quill found 12 beetles', 'is_callout_known', DEFAULT_DOCUMENT_FEATURES_CONTEXT
        ).values()) == {'0'}

    def test_should_mark_tokens_the_references_know(self):
        assert _get_feature_by_token(
            'Quill found 12 beetles', 'is_callout_known', QUILL_AND_12
        ) == {'Quill': '1', 'found': '0', '12': '1', 'beetles': '0'}

    def test_should_give_every_token_the_documents_callout_type(self):
        assert set(_get_feature_by_token(
            'Quill found 12 beetles', 'callout_type', QUILL_AND_12
        ).values()) == {CalloutTypes.NUMBER}

    def test_should_default_to_unknown_callout_type(self):
        assert set(_get_feature_by_token(
            'Quill found 12 beetles', 'callout_type', DEFAULT_DOCUMENT_FEATURES_CONTEXT
        ).values()) == {CalloutTypes.UNKNOWN}
