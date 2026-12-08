import logging
import math
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncIterator, Optional

import anyio
from fastapi import FastAPI, HTTPException, Request, status

from sciencebeam_parser.config.config import AppConfig


LOGGER = logging.getLogger(__name__)


CONFIG_KEY = 'document_concurrency'

DEFAULT_QUEUE_TIMEOUT_SECONDS = 60.0


class DocumentConcurrencyLimitError(RuntimeError):
    pass


@dataclass(frozen=True)
class DocumentConcurrencyConfig:
    max_active: int
    max_queued: int
    queue_timeout_seconds: float

    def __post_init__(self):
        # Checked at startup, so a bad value fails the deployment rather than requests.
        if self.max_active < 0 or self.max_queued < 0:
            raise ValueError(f'{CONFIG_KEY} counts must not be negative: {self}')
        if not 0 <= self.queue_timeout_seconds < math.inf:
            raise ValueError(
                f'{CONFIG_KEY} queue_timeout_seconds must be a finite number'
                f' of seconds, 0 or more: {self}'
            )


def get_document_concurrency_config(
    config: AppConfig
) -> Optional[DocumentConcurrencyConfig]:
    """The configured limit, or `None` for no limit."""
    section = config.get(CONFIG_KEY) or {}
    max_active = int(section.get('max_active') or 0)
    if not max_active:
        return None
    configured_timeout = section.get('queue_timeout_seconds')
    return DocumentConcurrencyConfig(
        max_active=max_active,
        max_queued=int(section.get('max_queued') or 0),
        queue_timeout_seconds=(
            DEFAULT_QUEUE_TIMEOUT_SECONDS
            if configured_timeout is None or configured_timeout == ''
            else float(configured_timeout)
        )
    )


class DocumentConcurrencyLimiter:
    """A semaphore whose waiters are limited in number and in how long they wait.

    Runs on the event loop, so nothing else runs between counting the waiters and
    joining them. A released slot goes to the longest waiter. A waiter that has
    just timed out is still counted until its task next runs, so a request
    arriving at that moment may be refused as if the queue were full.
    """
    def __init__(self, config: DocumentConcurrencyConfig):
        self.config = config
        self._slots = anyio.Semaphore(config.max_active, max_value=config.max_active)

    async def acquire(self) -> None:
        try:
            self._slots.acquire_nowait()
            return
        except anyio.WouldBlock:
            pass
        if self._slots.statistics().tasks_waiting >= self.config.max_queued:
            raise DocumentConcurrencyLimitError(
                f'{self.config.max_active} documents are being processed'
                f' and {self.config.max_queued} are waiting'
            )
        with anyio.move_on_after(self.config.queue_timeout_seconds):
            await self._slots.acquire()
            return
        raise DocumentConcurrencyLimitError(
            f'no document slot became free within'
            f' {self.config.queue_timeout_seconds:g} seconds'
        )

    def release(self) -> None:
        self._slots.release()


def add_document_concurrency_limit(app: FastAPI, config: AppConfig) -> None:
    concurrency_config = get_document_concurrency_config(config)
    LOGGER.info('document concurrency limit: %s', concurrency_config or 'none')
    app.state.document_concurrency_limiter = (
        DocumentConcurrencyLimiter(concurrency_config) if concurrency_config else None
    )


@asynccontextmanager
async def hold_document_slot(request: Request) -> AsyncIterator[None]:
    """Holds a document slot, if there is a limit, or refuses the request with a 503."""
    limiter: Optional[DocumentConcurrencyLimiter] = getattr(
        request.app.state, 'document_concurrency_limiter', None
    )
    if limiter is None:
        yield
        return
    try:
        await limiter.acquire()
    except DocumentConcurrencyLimitError as exc:
        LOGGER.warning('refusing document: %s', exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f'The parser is busy: {exc}.',
            headers={
                'Retry-After': str(max(1, math.ceil(limiter.config.queue_timeout_seconds)))
            }
        ) from exc
    try:
        yield
    finally:
        limiter.release()
