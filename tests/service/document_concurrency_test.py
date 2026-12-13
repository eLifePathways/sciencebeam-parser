from io import BytesIO
from typing import Iterator
from unittest.mock import MagicMock

import anyio
import httpx2
import pytest
from fastapi.testclient import TestClient

from sciencebeam_parser.app.profiles import ProfileBundle
from sciencebeam_parser.config.config import AppConfig, UnknownProfileError
from sciencebeam_parser.processors.fulltext.config import FullTextProcessorConfig
from sciencebeam_parser.resources.default_config import DEFAULT_CONFIG_FILE
from sciencebeam_parser.service.api.app import create_api_app
from sciencebeam_parser.service.document_concurrency import (
    DocumentConcurrencyConfig,
    DocumentConcurrencyLimitError,
    DocumentConcurrencyLimiter,
    add_document_concurrency_limit,
    get_document_concurrency_config
)


SHORT_TIMEOUT = 0.05


def get_limiter(
    max_active: int = 1,
    max_queued: int = 0,
    queue_timeout_seconds: float = SHORT_TIMEOUT
) -> DocumentConcurrencyLimiter:
    return DocumentConcurrencyLimiter(DocumentConcurrencyConfig(
        max_active=max_active,
        max_queued=max_queued,
        queue_timeout_seconds=queue_timeout_seconds
    ))


class TestGetDocumentConcurrencyConfig:
    def test_should_ship_without_a_limit(self):
        assert get_document_concurrency_config(
            AppConfig.load_yaml(DEFAULT_CONFIG_FILE)
        ) is None

    def test_should_apply_no_limit_for_an_absent_key(self):
        assert get_document_concurrency_config(AppConfig({})) is None

    def test_should_apply_no_limit_for_a_blank_max_active(self):
        """What `SCIENCEBEAM_PARSER__DOCUMENT_CONCURRENCY__MAX_ACTIVE=` parses to."""
        assert get_document_concurrency_config(AppConfig({
            'document_concurrency': {'max_active': None}
        })) is None

    def test_should_keep_a_zero_timeout(self):
        assert get_document_concurrency_config(AppConfig({
            'document_concurrency': {'max_active': 1, 'queue_timeout_seconds': 0}
        })).queue_timeout_seconds == 0  # type: ignore[union-attr]

    @pytest.mark.parametrize('section', [
        {'max_active': -1},
        {'max_active': 1, 'max_queued': -1},
        {'max_active': 1, 'queue_timeout_seconds': -1},
        {'max_active': 1, 'queue_timeout_seconds': 'inf'},
        {'max_active': 1, 'queue_timeout_seconds': 'nan'},
    ], ids=['negative-active', 'negative-queued', 'negative-timeout', 'inf', 'nan'])
    def test_should_reject_an_invalid_limit(self, section: dict):
        with pytest.raises(ValueError):
            get_document_concurrency_config(AppConfig({'document_concurrency': section}))

    def test_should_read_a_configured_limit(self):
        assert get_document_concurrency_config(AppConfig({
            'document_concurrency': {
                'max_active': '1', 'max_queued': '4', 'queue_timeout_seconds': '120'
            }
        })) == DocumentConcurrencyConfig(
            max_active=1, max_queued=4, queue_timeout_seconds=120
        )


async def wait_for_waiters(limiter: DocumentConcurrencyLimiter, count: int) -> None:
    with anyio.fail_after(5):
        while limiter._slots.statistics().tasks_waiting < count:  # pylint: disable=protected-access
            await anyio.sleep(0)


class TestDocumentConcurrencyLimiter:
    def test_should_admit_up_to_the_limit(self):
        async def run():
            limiter = get_limiter(max_active=2)
            await limiter.acquire()
            await limiter.acquire()
        anyio.run(run)

    def test_should_refuse_past_the_limit_with_no_queue(self):
        async def run():
            limiter = get_limiter(max_active=1, max_queued=0)
            await limiter.acquire()
            with pytest.raises(DocumentConcurrencyLimitError, match='waiting'):
                await limiter.acquire()
        anyio.run(run)

    def test_should_admit_again_once_released(self):
        async def run():
            limiter = get_limiter(max_active=1)
            await limiter.acquire()
            limiter.release()
            await limiter.acquire()
        anyio.run(run)

    def test_should_admit_a_free_slot_with_a_zero_timeout(self):
        async def run():
            await get_limiter(queue_timeout_seconds=0).acquire()
        anyio.run(run)

    def test_should_refuse_a_queued_request_that_waits_too_long(self):
        async def run():
            limiter = get_limiter(max_active=1, max_queued=1)
            await limiter.acquire()
            with pytest.raises(DocumentConcurrencyLimitError, match='within'):
                await limiter.acquire()
        anyio.run(run)

    def test_should_admit_a_queued_request_when_a_slot_frees(self):
        async def run():
            limiter = get_limiter(max_active=1, max_queued=1, queue_timeout_seconds=5)
            await limiter.acquire()
            async with anyio.create_task_group() as task_group:
                task_group.start_soon(limiter.acquire)
                await wait_for_waiters(limiter, 1)
                limiter.release()
        anyio.run(run)

    def test_should_refuse_at_once_when_the_queue_is_full(self):
        async def run():
            limiter = get_limiter(max_active=1, max_queued=1, queue_timeout_seconds=5)
            await limiter.acquire()
            async with anyio.create_task_group() as task_group:
                task_group.start_soon(limiter.acquire)
                await wait_for_waiters(limiter, 1)
                with anyio.fail_after(1):
                    with pytest.raises(DocumentConcurrencyLimitError, match='waiting'):
                        await limiter.acquire()
                limiter.release()
        anyio.run(run)

    def test_should_serve_waiters_in_the_order_they_arrived(self):
        async def run():
            limiter = get_limiter(max_active=1, max_queued=2, queue_timeout_seconds=5)
            served: list = []

            async def wait_and_record(name: str) -> None:
                await limiter.acquire()
                served.append(name)
                limiter.release()

            await limiter.acquire()
            async with anyio.create_task_group() as task_group:
                task_group.start_soon(wait_and_record, 'first')
                await wait_for_waiters(limiter, 1)
                task_group.start_soon(wait_and_record, 'second')
                await wait_for_waiters(limiter, 2)
                limiter.release()
            assert served == ['first', 'second']
        anyio.run(run)


@pytest.fixture(name='sciencebeam_parser_mock')
def _sciencebeam_parser_mock() -> MagicMock:
    mock = MagicMock(name='sciencebeam_parser_mock')
    mock.profile_registry.get_bundle.return_value = ProfileBundle(
        name='profile1',
        fulltext_models=MagicMock(name='fulltext_models'),
        fulltext_processor_config=FullTextProcessorConfig(),
        models_digest='profile1-digest'
    )
    mock.profile_registry.get_available_profile_names.return_value = ['profile1']
    return mock


@pytest.fixture(name='test_client')
def _test_client(sciencebeam_parser_mock: MagicMock) -> Iterator[TestClient]:
    app = create_api_app(sciencebeam_parser_mock)
    add_document_concurrency_limit(app, AppConfig({
        'document_concurrency': {
            'max_active': 1, 'max_queued': 0, 'queue_timeout_seconds': SHORT_TIMEOUT
        }
    }))
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def take_the_only_slot(test_client: TestClient) -> None:
    limiter = test_client.app.state.document_concurrency_limiter  # type: ignore[attr-defined]
    test_client.portal.call(limiter.acquire)  # type: ignore[union-attr]


def post_document(test_client: TestClient, path: str, **kwargs) -> httpx2.Response:
    return test_client.post(
        path,
        files={'input': ('test.pdf', BytesIO(b'%PDF'), 'application/pdf')},
        **kwargs
    )


class TestDocumentConcurrencyLimitInTheApp:
    @pytest.mark.parametrize('path', [
        '/convert', '/pdfalto', '/processFulltextDocument'
    ])
    def test_should_refuse_a_document_while_the_limit_is_reached(
        self, test_client: TestClient, path: str
    ):
        take_the_only_slot(test_client)
        response = post_document(test_client, path)
        assert response.status_code == 503
        assert response.headers['Retry-After'] == '1'

    def test_should_not_count_health_checks(self, test_client: TestClient):
        take_the_only_slot(test_client)
        assert test_client.get('/isalive').status_code == 200

    def test_should_refuse_an_unacceptable_request_before_waiting(
        self, test_client: TestClient
    ):
        take_the_only_slot(test_client)
        response = post_document(
            test_client, '/convert', headers={'Accept': 'text/plain'}
        )
        assert response.status_code == 406

    def test_should_refuse_an_unknown_profile_before_waiting(
        self, test_client: TestClient, sciencebeam_parser_mock: MagicMock
    ):
        sciencebeam_parser_mock.profile_registry.get_bundle.side_effect = (
            UnknownProfileError("Unknown profile 'nope'")
        )
        take_the_only_slot(test_client)
        response = post_document(test_client, '/convert', params={'profile': 'nope'})
        assert response.status_code == 400

    def test_should_refuse_a_missing_upload_before_waiting(
        self, test_client: TestClient
    ):
        take_the_only_slot(test_client)
        assert test_client.post('/convert', files={'other': ('x', b'x')}).status_code == 400

    def test_should_refuse_an_empty_raw_body_before_waiting(
        self, test_client: TestClient
    ):
        take_the_only_slot(test_client)
        response = test_client.post(
            '/convert', content=b'', headers={'Content-Type': 'application/pdf'}
        )
        assert response.status_code == 400

    @pytest.mark.parametrize('path, params', [
        ('/convert', {'first_page': 'abc'}),
        ('/pdfalto', {'first_page': 'abc'}),
    ], ids=['convert', 'pdfalto'])
    def test_should_refuse_an_invalid_parameter_before_waiting(
        self, test_client: TestClient, path: str, params: dict
    ):
        take_the_only_slot(test_client)
        response = post_document(test_client, path, params=params)
        assert response.status_code == 422

    def test_should_free_the_slot_after_a_document(
        self, test_client: TestClient
    ):
        assert post_document(test_client, '/pdfalto').status_code != 503
        assert post_document(test_client, '/pdfalto').status_code != 503
