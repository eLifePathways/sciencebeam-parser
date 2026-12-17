import logging
from pathlib import Path
from typing import Iterator

import pytest

from sciencebeam_parser.service.server import (
    apply_logging_config,
    get_app_config,
    get_base_app_config,
    get_logging_config_without_disabled_handlers
)


# What the image sets, spelled as the Dockerfile spells it.
LOG_FILE_ENABLED_ENV_NAME = 'SCIENCEBEAM_PARSER__LOGGING__HANDLERS__LOG_FILE__ENABLED'


@pytest.fixture(name='restored_logging', autouse=True)
def _restored_logging() -> Iterator[None]:
    """`dictConfig` configures the process, which the rest of the suite logs through."""
    root_logger = logging.getLogger()
    previous_handlers = list(root_logger.handlers)
    previous_level = root_logger.level
    try:
        yield
    finally:
        root_logger.handlers = previous_handlers
        root_logger.setLevel(previous_level)


def _get_logging_config(log_file_props: dict, filename: str = 'logs/server.log') -> dict:
    return {
        'version': 1,
        'disable_existing_loggers': False,
        'handlers': {
            'console': {'class': 'logging.StreamHandler'},
            'log_file': {
                'class': 'logging.handlers.RotatingFileHandler',
                'filename': filename,
                **log_file_props
            }
        },
        'loggers': {
            '': {'level': 'INFO', 'handlers': ['console', 'log_file']},
            'other': {'level': 'INFO'}
        }
    }


class TestGetLoggingConfigWithoutDisabledHandlers:
    def test_should_keep_a_handler_that_says_nothing_about_being_enabled(self):
        logging_config = get_logging_config_without_disabled_handlers(_get_logging_config({}))
        assert set(logging_config['handlers']) == {'console', 'log_file'}
        assert logging_config['loggers']['']['handlers'] == ['console', 'log_file']

    def test_should_keep_an_enabled_handler_and_take_the_key_off_it(self):
        logging_config = get_logging_config_without_disabled_handlers(
            _get_logging_config({'enabled': True})
        )
        assert set(logging_config['handlers']) == {'console', 'log_file'}
        assert 'enabled' not in logging_config['handlers']['log_file']

    def test_should_remove_a_disabled_handler_and_the_loggers_referencing_it(self):
        logging_config = get_logging_config_without_disabled_handlers(
            _get_logging_config({'enabled': False})
        )
        assert set(logging_config['handlers']) == {'console'}
        assert logging_config['loggers']['']['handlers'] == ['console']

    def test_should_leave_a_logger_without_handlers_alone(self):
        logging_config = get_logging_config_without_disabled_handlers(
            _get_logging_config({'enabled': False})
        )
        assert logging_config['loggers']['other'] == {'level': 'INFO'}

    def test_should_remove_a_disabled_handler_from_the_root_logger_entry(self):
        logging_config = _get_logging_config({'enabled': False})
        logging_config['root'] = {'level': 'INFO', 'handlers': ['console', 'log_file']}
        logging_config = get_logging_config_without_disabled_handlers(logging_config)
        assert logging_config['root']['handlers'] == ['console']

    def test_should_leave_a_config_declaring_no_handlers_as_it_is(self):
        logging_config = {'version': 1, 'loggers': {'': {'level': 'INFO'}}}
        assert get_logging_config_without_disabled_handlers(logging_config) == logging_config


class TestApplyLoggingConfig:
    def test_should_create_the_directory_of_an_enabled_file_handler(self, tmp_path: Path):
        log_file_path = tmp_path / 'logs' / 'server.log'
        apply_logging_config(_get_logging_config({'enabled': True}, filename=str(log_file_path)))
        assert log_file_path.parent.exists()

    def test_should_not_create_the_directory_of_a_disabled_file_handler(self, tmp_path: Path):
        log_file_path = tmp_path / 'logs' / 'server.log'
        apply_logging_config(_get_logging_config({'enabled': False}, filename=str(log_file_path)))
        assert not log_file_path.parent.exists()


class TestShippedLoggingConfig:
    def test_should_enable_the_log_file_handler(self):
        logging_config = get_app_config(get_base_app_config()).get('logging')
        assert logging_config['handlers']['log_file']['enabled'] is True

    def test_should_let_the_environment_variable_the_image_sets_disable_it(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv(LOG_FILE_ENABLED_ENV_NAME, 'false')
        logging_config = get_app_config(get_base_app_config()).get('logging')
        assert get_logging_config_without_disabled_handlers(logging_config)['handlers'] == {
            'console': logging_config['handlers']['console']
        }
