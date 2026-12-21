"""Finds car photos in the background, so the app never waits for them."""
from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Hashable

from src.images import COOLDOWN_S, PhotoSearchUnavailable

log = logging.getLogger(__name__)

READY, PENDING, NONE = "ready", "pending", "none"

CACHE_TTL_S = 86_400
RETRY_AFTER_S = COOLDOWN_S
STALE_AFTER_S = 10
MAX_ENTRIES = 200
WORKERS = 2


class PhotoLoader:
    def __init__(self, fetch: Callable[..., bytes | None], clock: Callable[[], float] = time.monotonic,
                 executor=None):
        """fetch(*key) returns JPEG bytes or None, or raises PhotoSearchUnavailable."""
        self._fetch, self._clock = fetch, clock
        self._executor = executor or ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="car-photo")
        self._lock = threading.Lock()
        self._results: OrderedDict[Hashable, tuple[bytes | None, float]] = OrderedDict()
        self._pending: set[Hashable] = set()
        self._last_asked: dict[Hashable, float] = {}

    def get(self, key: Hashable) -> tuple[str, bytes | None]:
        """(READY, photo), (PENDING, None) or (NONE, None); never blocks on the network."""
        now = self._clock()
        with self._lock:
            self._last_asked[key] = now
            if key in self._results:
                photo, expiry = self._results[key]
                if now < expiry:
                    self._results.move_to_end(key)
                    return (READY, photo) if photo else (NONE, None)
                del self._results[key]
            if key not in self._pending:
                self._pending.add(key)
                self._executor.submit(self._load, key)
            return PENDING, None

    def _load(self, key: Hashable) -> None:
        with self._lock:
            if self._clock() - self._last_asked.get(key, float("-inf")) > STALE_AFTER_S:
                self._pending.discard(key)  # nobody is looking at this car any more
                self._last_asked.pop(key, None)
                return
        try:
            photo, keep_s = self._fetch(*key), CACHE_TTL_S
        except PhotoSearchUnavailable as error:
            log.info("Photo search unavailable for %s: %s", key, error)
            photo, keep_s = None, RETRY_AFTER_S
        except Exception:  # a bug must not leave the car "pending" forever
            log.exception("Photo lookup failed for %s", key)
            photo, keep_s = None, RETRY_AFTER_S
        with self._lock:
            self._pending.discard(key)
            self._results[key] = (photo, self._clock() + keep_s)
            self._results.move_to_end(key)
            while len(self._results) > MAX_ENTRIES:
                old_key, _ = self._results.popitem(last=False)
                self._last_asked.pop(old_key, None)
