"""Tests for the background photo loader."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from src import photo_loader
from src.images import PhotoSearchUnavailable
from src.photo_loader import NONE, PENDING, READY, PhotoLoader

GOLF = ("Volkswagen", "Golf", 2022)
FABIA = ("Skoda", "Fabia", 2007)


class ManualExecutor:
    def __init__(self):
        self.tasks = []

    def submit(self, fn, *args):
        self.tasks.append((fn, args))

    def run_all(self):
        tasks, self.tasks = self.tasks, []
        for fn, args in tasks:
            fn(*args)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def setup():
    executor, clock, answers, calls = ManualExecutor(), Clock(), {}, []

    def fetch(*key):
        calls.append(key)
        answer = answers.get(key, b"JPEG:" + str(key).encode())
        if isinstance(answer, Exception):
            raise answer
        return answer

    loader = PhotoLoader(fetch, clock=clock, executor=executor)
    return loader, executor, clock, answers, calls


def test_first_get_is_pending_and_starts_one_background_fetch(setup):
    loader, executor, _, _, calls = setup
    assert loader.get(GOLF) == (PENDING, None)
    assert loader.get(GOLF) == (PENDING, None)
    assert len(executor.tasks) == 1 and calls == []
    executor.run_all()
    assert loader.get(GOLF) == (READY, b"JPEG:" + str(GOLF).encode())
    assert calls == [GOLF]


def test_ready_photos_are_kept_for_a_day(setup):
    loader, executor, clock, _, calls = setup
    loader.get(GOLF); executor.run_all()
    clock.now += photo_loader.CACHE_TTL_S - 1
    assert loader.get(GOLF)[0] == READY and calls == [GOLF]
    clock.now += 2
    assert loader.get(GOLF) == (PENDING, None)
    executor.run_all()
    assert calls == [GOLF, GOLF]


def test_no_photo_found_is_remembered(setup):
    loader, executor, clock, answers, calls = setup
    answers[FABIA] = None
    loader.get(FABIA); executor.run_all()
    clock.now += 3600
    assert loader.get(FABIA) == (NONE, None) and calls == [FABIA]


@pytest.mark.parametrize("error", [PhotoSearchUnavailable("RatelimitException: 202 Ratelimit"),
                                   RuntimeError("a bug")])
def test_a_failed_search_shows_nothing_then_is_retried(setup, error):
    loader, executor, clock, answers, calls = setup
    answers[GOLF] = error
    loader.get(GOLF); executor.run_all()
    assert loader.get(GOLF) == (NONE, None)
    clock.now += photo_loader.RETRY_AFTER_S - 1
    assert loader.get(GOLF) == (NONE, None) and executor.tasks == []
    clock.now += 2
    del answers[GOLF]
    assert loader.get(GOLF) == (PENDING, None)
    executor.run_all()
    assert loader.get(GOLF)[0] == READY and calls == [GOLF, GOLF]


def test_work_for_a_car_nobody_looks_at_any_more_is_skipped(setup):
    loader, executor, clock, _, calls = setup
    loader.get(("Volkswagen", "Golf", 2005))
    clock.now += photo_loader.STALE_AFTER_S + 1
    loader.get(GOLF)
    executor.run_all()
    assert calls == [GOLF]
    assert loader.get(("Volkswagen", "Golf", 2005)) == (PENDING, None)


def test_memory_is_capped(setup, monkeypatch):
    monkeypatch.setattr(photo_loader, "MAX_ENTRIES", 2)
    loader, executor, _, _, calls = setup
    for year in (2001, 2002, 2003):
        loader.get(("Skoda", "Fabia", year)); executor.run_all()
    assert loader.get(("Skoda", "Fabia", 2001)) == (PENDING, None)
    assert loader.get(("Skoda", "Fabia", 2003))[0] == READY


def test_get_never_waits_for_a_slow_fetch():
    release = threading.Event()

    def slow_fetch(*key):
        release.wait(5)
        return b"JPEG"

    executor = ThreadPoolExecutor(max_workers=1)
    loader = PhotoLoader(slow_fetch, executor=executor)
    try:
        start = time.perf_counter()
        assert loader.get(GOLF) == (PENDING, None)
        assert loader.get(GOLF) == (PENDING, None)
        assert time.perf_counter() - start < 0.2
        release.set()
        deadline = time.monotonic() + 5
        while loader.get(GOLF)[0] == PENDING and time.monotonic() < deadline:
            time.sleep(0.01)
        assert loader.get(GOLF) == (READY, b"JPEG")
    finally:
        release.set()
        executor.shutdown(wait=True)
