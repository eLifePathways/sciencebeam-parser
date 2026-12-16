import subprocess
import threading
from threading import Timer
from unittest.mock import MagicMock

import pytest

from sciencebeam_parser.utils.background_process import (
    BackgroundProcess,
    ChildProcessTimeoutError,
    exec_with_logging
)


def _alive_non_daemon_timers():
    return {
        thread for thread in threading.enumerate()
        if isinstance(thread, Timer) and thread.is_alive() and not thread.daemon
    }


@pytest.fixture(name='process_mock')
def _process_mock():
    return MagicMock(name='process')


class TestBackgroundProcess:
    def test_should_implement_repr(self, process_mock: MagicMock):
        process_mock.pid = 123
        process_mock.returncode = 42
        assert repr(BackgroundProcess(process_mock)) == (
            'BackgroundProcess(pid=123, returncode=42)'
        )


class TestExecWithLoggingProcessTimeout:
    def test_should_raise_timeout_error_for_a_process_that_outlasts_the_timeout(self):
        with pytest.raises(ChildProcessTimeoutError):
            exec_with_logging(['sleep', '30'], process_timeout=0.1)

    def test_should_not_leave_a_thread_that_delays_interpreter_exit(self):
        before = _alive_non_daemon_timers()
        with pytest.raises(ChildProcessTimeoutError):
            exec_with_logging(['sleep', '30'], process_timeout=0.1)
        assert not _alive_non_daemon_timers() - before


class TestBackgroundProcessStop:
    def test_should_not_leave_a_kill_timer_that_delays_interpreter_exit(self):
        before = _alive_non_daemon_timers()
        with subprocess.Popen(['sleep', '30']) as popen:
            process = BackgroundProcess(popen)
            # not waiting, so the kill timer is still pending rather than cancelled
            process.stop(wait=False)
            assert not _alive_non_daemon_timers() - before
            process.kill()


class TestBackgroundProcessStopDueToTimeout:
    def test_should_not_report_a_timeout_for_an_already_finished_process(self):
        with subprocess.Popen(['true']) as popen:
            process = BackgroundProcess(popen)
            process.wait()
            process.stop_due_to_timeout()
            assert not process.is_stopped_by_timeout()
            process.check_returncode()
