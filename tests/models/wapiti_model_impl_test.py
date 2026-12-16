import threading
from threading import Timer
from typing import List, Set, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from sciencebeam_parser.app.context import AppContext
from sciencebeam_parser.config.config import AppConfig
from sciencebeam_parser.models.wapiti_model_impl import (
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_TRIAL_COUNT,
    WapitiModelImpl,
    WapitiServiceModelAdapter
)


TAG_RESULT: List[List[Tuple[str, str]]] = [[('token1', 'label1')]]

X = np.array([['token1']], dtype=object)
FEATURES = np.array([[['feature1']]], dtype=object)


def _alive_timers() -> Set[Timer]:
    return {
        thread for thread in threading.enumerate()
        if isinstance(thread, Timer) and thread.is_alive()
    }


def _alive_non_daemon_timers() -> Set[Timer]:
    return {thread for thread in _alive_timers() if not thread.daemon}


def _timers_outliving(before: Set[Timer]) -> Set[Timer]:
    """Timers started since `before` that are still alive, giving a cancelled one time to end."""
    for timer in _alive_timers() - before:
        timer.join(timeout=5)
    return _alive_timers() - before


def _get_adapter(trial_count: int = 1, **kwargs) -> WapitiServiceModelAdapter:
    return WapitiServiceModelAdapter(
        MagicMock(name='wapiti_wrapper'),
        model_file_path='model.wapiti',
        # long enough that a timer left behind is still alive when asserted on
        timeout_seconds=kwargs.pop('timeout_seconds', 30.0),
        trial_count=trial_count,
        **kwargs
    )


def _get_model_impl(config_props: dict) -> WapitiModelImpl:
    return WapitiModelImpl('model-url', app_context=AppContext(
        app_config=AppConfig(props=config_props),
        download_manager=MagicMock(name='download_manager'),
        lazy_wapiti_binary_wrapper=MagicMock(name='lazy_wapiti_binary_wrapper')
    ))


class TestWapitiServiceModelAdapterTimeoutTimer:
    def test_should_cancel_the_timer_when_tagging_fails(self):
        adapter = _get_adapter()
        before = _alive_timers()
        tagging_failed = RuntimeError('tagging failed')
        with patch.object(adapter, 'iter_tag_using_model', side_effect=tagging_failed):
            with pytest.raises(RuntimeError):
                list(adapter.iter_tag(X, FEATURES))
        assert not _timers_outliving(before)

    def test_should_cancel_the_timer_when_tagging_succeeds(self):
        adapter = _get_adapter()
        before = _alive_timers()
        with patch.object(adapter, 'iter_tag_using_model', return_value=iter(TAG_RESULT)):
            assert list(adapter.iter_tag(X, FEATURES)) == TAG_RESULT
        assert not _timers_outliving(before)

    def test_should_not_hold_the_interpreter_open_while_tagging(self):
        adapter = _get_adapter()
        before = _alive_non_daemon_timers()
        seen: Set[Timer] = set()

        def _iter_tag_using_model(*_args, **_kwargs):
            seen.update(_alive_non_daemon_timers() - before)
            return iter(TAG_RESULT)

        with patch.object(adapter, 'iter_tag_using_model', side_effect=_iter_tag_using_model):
            assert list(adapter.iter_tag(X, FEATURES)) == TAG_RESULT
        assert not seen


class TestWapitiServiceModelAdapterWithoutTimeout:
    def test_should_tag_without_starting_a_timer(self):
        adapter = _get_adapter(timeout_seconds=None)
        before = _alive_timers()
        with patch.object(adapter, 'iter_tag_using_model', return_value=iter(TAG_RESULT)):
            assert list(adapter.iter_tag(X, FEATURES)) == TAG_RESULT
        assert not _alive_timers() - before


class TestWapitiModelImplConfig:
    def test_should_use_the_defaults_without_a_wapiti_section(self):
        with patch.object(WapitiServiceModelAdapter, 'load_from') as load_from_mock:
            _get_model_impl({}).preload()
        _, kwargs = load_from_mock.call_args
        assert kwargs['timeout_seconds'] == DEFAULT_TIMEOUT_SECONDS
        assert kwargs['trial_count'] == DEFAULT_TRIAL_COUNT

    def test_should_use_the_configured_timeout_and_trial_count(self):
        with patch.object(WapitiServiceModelAdapter, 'load_from') as load_from_mock:
            _get_model_impl({
                'wapiti': {'timeout_seconds': 5, 'trial_count': 2}
            }).preload()
        _, kwargs = load_from_mock.call_args
        assert kwargs['timeout_seconds'] == 5.0
        assert kwargs['trial_count'] == 2

    @pytest.mark.parametrize('configured_timeout', [0, None])
    def test_should_pass_no_timeout_for_a_falsy_configured_timeout(self, configured_timeout):
        with patch.object(WapitiServiceModelAdapter, 'load_from') as load_from_mock:
            _get_model_impl({
                'wapiti': {'timeout_seconds': configured_timeout}
            }).preload()
        _, kwargs = load_from_mock.call_args
        assert kwargs['timeout_seconds'] is None
