"""Local in-process background worker (no Redis required)."""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, Dict, Optional

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class LocalWorker:
    def __init__(self, max_workers: int = 1):
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="dub-worker")
        self._futures: Dict[str, Future] = {}
        self._lock = threading.Lock()

    def submit(self, job_id: str, fn: Callable, *args, **kwargs) -> Future:
        with self._lock:
            existing = self._futures.get(job_id)
            if existing and not existing.done():
                logger.warning("job_already_running", job_id=job_id)
                return existing

            def _wrap():
                try:
                    return fn(*args, **kwargs)
                finally:
                    with self._lock:
                        self._futures.pop(job_id, None)

            fut = self._executor.submit(_wrap)
            self._futures[job_id] = fut
            logger.info("job_submitted", job_id=job_id)
            return fut

    def is_running(self, job_id: str) -> bool:
        fut = self._futures.get(job_id)
        return bool(fut and not fut.done())

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


_worker: Optional[LocalWorker] = None


def get_worker() -> LocalWorker:
    global _worker
    if _worker is None:
        settings = get_settings()
        _worker = LocalWorker(max_workers=max(1, settings.job_concurrency))
    return _worker
