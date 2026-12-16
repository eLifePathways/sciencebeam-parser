import threading
from threading import Timer
from typing import List, Set, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from sciencebeam_parser.models.wapiti_model_impl import WapitiServiceModelAdapter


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


def _get_adapter(trial_count: int = 1) -> WapitiServiceModelAdapter:
    adapter = WapitiServiceModelAdapter(
        MagicMock(name='wapiti_wrapper'),
        model_file_path='model.wapiti'
    )
    # pylint: disable=protected-access
    # long enough that a timer left behind is still alive when asserted on
    adapter._wapiti_timeout = 30.0
    adapter._wapiti_trial_count = trial_count
    return adapter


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
