import copy
from functools import cache
from pathlib import Path
from typing import Dict, List

import pytest
import yaml

from sciencebeam_parser.config.config import AppConfig
from sciencebeam_parser.models.llm.config import LlmEngineConfig
from sciencebeam_parser.models.llm.prompt import get_prompt_template
from sciencebeam_parser.processors.fulltext.config import FullTextProcessorConfig


CONFIG_PATH = (
    Path(__file__).parent.parent.parent.parent
    / 'sciencebeam_parser' / 'resources' / 'default_config' / 'config.yml'
)

LLM_MODELS_BY_PROFILE: Dict[str, List[str]] = {
    'llm_reference_segmenter': ['reference_segmenter'],
    'llm_citation': ['citation'],
    'llm_references': ['citation', 'reference_segmenter'],
}

LLM_PROFILES = [
    'llm_all',
    'llm_citation',
    'llm_reference_segmenter',
    'llm_references',
    'llm_segmentation',
]

RECOMMENDED_PROFILE = 'recommended'

SHAPE_BY_TASK = {'reference_segmenter': 'lines', 'citation': 'values'}

# The schemes a model path may use in the shipped config, each naming somewhere
# anyone can fetch from. Anything else is a path on the machine it was written on.
# `hf://` is the Hugging Face Hub, which the delft engine resolves itself.
PUBLIC_MODEL_LOCATION_PREFIXES = ('http://', 'https://', 'hf://')


@cache
def _parsed_shipped_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding='utf-8'))


def get_shipped_config() -> dict:
    """A copy of the shipped config, parsed once however many tests ask for it."""
    return copy.deepcopy(_parsed_shipped_config())


def get_resolved_models(profile_name: str) -> dict:
    return AppConfig(get_shipped_config()).resolve_profile(profile_name)['models']


def get_fulltext_processor_config(profile_name: str) -> FullTextProcessorConfig:
    return FullTextProcessorConfig.from_app_config(
        AppConfig(get_shipped_config()).resolve_profile(profile_name)
    )


class TestShippedDefaults:
    def test_should_not_serve_the_llm_engine_by_default(self):
        """An image started with no API key still converts a document."""
        shipped_config = get_shipped_config()
        engines = {
            model_config.get('engine')
            for model_config in get_resolved_models(shipped_config['profile']).values()
            if isinstance(model_config, dict)
        }
        assert 'llm' not in engines

    def test_should_not_use_the_llm_engine_in_the_default_models(self):
        engines = {
            model_config.get('engine')
            for model_config in get_shipped_config()['models'].values()
            if isinstance(model_config, dict)
        }
        assert 'llm' not in engines

    def test_should_not_resolve_any_profile_to_a_private_model_location(self):
        shipped_config = get_shipped_config()
        paths_by_profile = {
            profile_name: sorted(
                model_config['path']
                for model_config in get_resolved_models(profile_name).values()
                if isinstance(model_config, dict) and 'path' in model_config
                and not model_config['path'].startswith(PUBLIC_MODEL_LOCATION_PREFIXES)
            )
            for profile_name in sorted(shipped_config['profiles'])
        }
        assert not {
            profile_name: paths
            for profile_name, paths in paths_by_profile.items()
            if paths
        }


class TestShippedPrompts:
    @pytest.mark.parametrize('profile_name', sorted(LLM_MODELS_BY_PROFILE))
    def test_should_tell_the_segmenter_to_skip_non_reference_content(
        self, profile_name: str
    ):
        models = get_resolved_models(profile_name)
        if 'reference_segmenter' not in LLM_MODELS_BY_PROFILE[profile_name]:
            return
        config = LlmEngineConfig.from_model_config(models['reference_segmenter'])
        prompt = get_prompt_template(config.task, config.prompt_version)
        assert 'not references' in prompt

    @pytest.mark.parametrize('profile_name', sorted(LLM_MODELS_BY_PROFILE))
    def test_should_tell_citation_the_marker_is_not_content(self, profile_name: str):
        models = get_resolved_models(profile_name)
        if 'citation' not in LLM_MODELS_BY_PROFILE[profile_name]:
            return
        config = LlmEngineConfig.from_model_config(models['citation'])
        prompt = get_prompt_template(config.task, config.prompt_version)
        assert 'not part of the reference' in prompt


class TestShippedBatchingSettings:
    @pytest.mark.parametrize('profile_name', sorted(LLM_MODELS_BY_PROFILE))
    def test_should_expose_batching_and_concurrency_for_citation(
        self, profile_name: str
    ):
        if 'citation' not in LLM_MODELS_BY_PROFILE[profile_name]:
            return
        model_config = get_resolved_models(profile_name)['citation']
        assert model_config['max_references_per_request'] >= 1
        assert model_config['max_concurrent_requests'] >= 1

    @pytest.mark.parametrize('profile_name', sorted(LLM_MODELS_BY_PROFILE))
    def test_should_read_them_into_the_engine_config(self, profile_name: str):
        if 'citation' not in LLM_MODELS_BY_PROFILE[profile_name]:
            return
        config = LlmEngineConfig.from_model_config(
            get_resolved_models(profile_name)['citation']
        )
        assert config.max_references_per_request == 10
        assert config.max_concurrent_requests == 4


class TestShippedLlmProfiles:
    @pytest.mark.parametrize('profile_name', sorted(LLM_MODELS_BY_PROFILE))
    def test_should_define_the_profile(self, profile_name: str):
        config = get_shipped_config()
        assert profile_name in config['sequence_model_profiles']
        assert config['profiles'][profile_name]['sequence_models'] == profile_name

    @pytest.mark.parametrize('profile_name,expected', sorted(LLM_MODELS_BY_PROFILE.items()))
    def test_should_use_the_llm_engine_for_those_models_only(
        self, profile_name: str, expected: List[str]
    ):
        models = get_resolved_models(profile_name)
        llm_models = sorted(
            name for name, model_config in models.items()
            if isinstance(model_config, dict) and model_config.get('engine') == 'llm'
        )
        assert llm_models == expected

    @pytest.mark.parametrize('profile_name', LLM_PROFILES)
    def test_should_serve_the_recommended_models_for_every_other_model(self, profile_name: str):
        models = get_resolved_models(profile_name)
        recommended_models = get_resolved_models(RECOMMENDED_PROFILE)
        llm_models = {
            name for name, model_config in models.items()
            if isinstance(model_config, dict) and model_config.get('engine') == 'llm'
        }
        assert llm_models
        assert {
            name: model_config for name, model_config in models.items() if name not in llm_models
        } == {
            name: model_config
            for name, model_config in recommended_models.items() if name not in llm_models
        }

    @pytest.mark.parametrize('profile_name', LLM_PROFILES)
    def test_should_process_a_document_as_recommended_does_apart_from_the_noise_filter(
        self, profile_name: str
    ):
        config = get_fulltext_processor_config(profile_name)
        recommended_config = get_fulltext_processor_config(RECOMMENDED_PROFILE)
        assert config._replace(  # pylint: disable=protected-access
            noise_filter=recommended_config.noise_filter
        ) == recommended_config

    @pytest.mark.parametrize('profile_name', sorted(LLM_MODELS_BY_PROFILE))
    def test_should_ask_every_shipped_model_not_to_reason(self, profile_name: str):
        models = get_resolved_models(profile_name)
        for task in LLM_MODELS_BY_PROFILE[profile_name]:
            config = LlmEngineConfig.from_model_config(models[task])
            assert config.reasoning_enabled is False

    @pytest.mark.parametrize('profile_name', sorted(LLM_MODELS_BY_PROFILE))
    def test_should_parse_and_reference_a_prompt_that_exists(self, profile_name: str):
        models = get_resolved_models(profile_name)
        for task in LLM_MODELS_BY_PROFILE[profile_name]:
            config = LlmEngineConfig.from_model_config(models[task])
            assert config.task == task
            assert config.response_shape == SHAPE_BY_TASK[task]
            assert config.provider
            assert get_prompt_template(config.task, config.prompt_version)
