"""Tests for the real-photo lookup (src/images.py)."""
from __future__ import annotations

import io
import time
import types

import pytest
from PIL import Image
import requests
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

from src import images
from src.images import (
    PhotoSearchUnavailable,
    download_photo,
    fetch_real_car_photo,
    find_real_car_photo,
    get_real_car_photo,
    is_usable_url,
    photo_query,
    shrink_photo,
)


class FakeDDGS:
    queries: list = []
    results: list = []
    error: Exception | None = None

    def __init__(self, timeout=None):
        self.timeout = timeout

    def images(self, query, max_results=None):
        FakeDDGS.queries.append((query, max_results, self.timeout))
        if FakeDDGS.error:
            raise FakeDDGS.error
        return FakeDDGS.results


def picture(width=1600, height=1000, fmt="PNG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (40, 90, 160)).save(buffer, format=fmt)
    return buffer.getvalue()


class FakeResponse:
    def __init__(self, status=200, content_type="image/jpeg", body=b"", length=None):
        self.status_code, self.body = status, body
        self.headers = {"content-type": content_type} if content_type else {}
        if length is not None:
            self.headers["content-length"] = str(length)

    def iter_content(self, chunk_size=1):
        for start in range(0, len(self.body), chunk_size):
            yield self.body[start:start + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeWeb:
    def __init__(self):
        self.head_answers, self.get_answers, self.calls = {}, {}, []

    def _answer(self, method, answers, url, kwargs):
        self.calls.append((method, url))
        assert kwargs["timeout"] in (images.CHECK_TIMEOUT_S, images.DOWNLOAD_TIMEOUT_S)
        if method == "HEAD":
            assert kwargs["allow_redirects"] is True
        else:
            assert kwargs["stream"] is True
        answer = answers.get(url, FakeResponse())
        if isinstance(answer, Exception):
            raise answer
        return answer

    def head(self, url, **kwargs):
        return self._answer("HEAD", self.head_answers, url, kwargs)

    def get(self, url, **kwargs):
        return self._answer("GET", self.get_answers, url, kwargs)


def result(url, title="photo"):
    return {"image": url, "title": title, "thumbnail": "https://tse.example.com/th", "width": "1200"}


@pytest.fixture
def search(monkeypatch):
    FakeDDGS.queries, FakeDDGS.results, FakeDDGS.error = [], [], None
    monkeypatch.setattr(images, "DDGS", FakeDDGS)
    monkeypatch.setattr(images, "_cooldown_until", 0.0)
    return FakeDDGS


@pytest.fixture
def web(monkeypatch):
    fake = FakeWeb()
    monkeypatch.setattr(images.requests, "head", fake.head)
    monkeypatch.setattr(images.requests, "get", fake.get)
    return fake


def test_returns_the_first_photo_that_loads(search, web):
    search.results = [result("https://cars.example.com/2007-skoda-fabia.jpg")]
    assert get_real_car_photo("Skoda", "Fabia", 2007) == "https://cars.example.com/2007-skoda-fabia.jpg"
    assert search.queries == [("2007 Skoda Fabia exterior", 5, 5)]
    assert web.calls == [("HEAD", "https://cars.example.com/2007-skoda-fabia.jpg")]


def test_skips_a_403_hotlink_and_returns_the_next_jpeg(search, web):
    blocked, good = "https://blocked.example.com/fabia.jpg", "https://ok.example.com/fabia.jpg"
    search.results = [result(blocked), result(good)]
    web.head_answers[blocked] = FakeResponse(403, "text/html")
    web.get_answers[blocked] = FakeResponse(403, "text/html")
    web.head_answers[good] = FakeResponse(200, "image/jpeg")
    assert get_real_car_photo("Skoda", "Fabia", 2007) == good
    assert web.calls == [("HEAD", blocked), ("GET", blocked), ("HEAD", good)]


def test_skips_a_web_page_and_returns_the_next_jpeg(search, web):
    page, good = "https://cars.example.com/fabia-review", "https://cars.example.com/fabia.jpg"
    search.results = [result(page), result(good)]
    web.head_answers[page] = FakeResponse(200, "text/html; charset=utf-8")
    assert get_real_car_photo("Skoda", "Fabia", 2007) == good
    assert ("GET", page) not in web.calls


def test_skips_svg_logo_heic_and_non_http_links_without_requests(search, web):
    good = "https://cars.example.com/2007-skoda-fabia.jpg"
    search.results = [
        result("https://cdn.example.com/brand/skoda-logo.png"),
        result("https://cdn.example.com/fabia-outline.svg"),
        result("https://cars.example.com/2007-skoda-fabia.heic"),
        result("data:image/png;base64,AAAA"),
        result(good),
    ]
    assert get_real_car_photo("Skoda", "Fabia", 2007) == good
    assert web.calls == [("HEAD", good)]


def test_returns_none_when_no_candidate_loads(search, web):
    urls = [f"https://dead{i}.example.com/fabia.jpg" for i in range(3)]
    search.results = [result(url) for url in urls]
    for url in urls:
        web.head_answers[url] = FakeResponse(404, "text/html")
    assert get_real_car_photo("Skoda", "Fabia", 2007) is None
    assert [method for method, _ in web.calls] == ["HEAD"] * 3


def test_stops_checking_when_the_time_budget_is_spent(search, web, monkeypatch):
    clock = types.SimpleNamespace(now=100.0)
    monkeypatch.setattr(images, "time", types.SimpleNamespace(monotonic=lambda: clock.now))
    urls = [f"https://slow{i}.example.com/fabia.jpg" for i in range(5)]
    search.results = [result(url) for url in urls]

    def slow_head(url, **kwargs):
        web.calls.append(("HEAD", url))
        clock.now += 4
        return FakeResponse(403, "text/html")

    monkeypatch.setattr(images.requests, "head", slow_head)
    web.get_answers = {url: FakeResponse(403, "text/html") for url in urls}
    assert get_real_car_photo("Skoda", "Fabia", 2007) is None
    assert len([c for c in web.calls if c[0] == "HEAD"]) == 2  # 0 s and 4 s: checked; 8 s > 6 s budget: stop


@pytest.mark.parametrize("results", [[], None, [{"title": "no image key"}], [{"image": None}], ["not a dict"]])
def test_no_usable_result_returns_none(search, web, results):
    search.results = results
    assert get_real_car_photo("Skoda", "Fabia", 2007) is None


URL = "https://cars.example.com/fabia.jpg"


@pytest.mark.parametrize("head, get, ok, used_get", [
    (FakeResponse(200, "image/jpeg"), None, True, False),
    (FakeResponse(200, "image/webp; charset=binary"), None, True, False),
    (FakeResponse(200, "image/svg+xml"), None, False, False),
    (FakeResponse(200, "image/heic"), None, False, False),
    (FakeResponse(200, "text/html"), None, False, False),
    (FakeResponse(404, "text/html"), None, False, False),
    (FakeResponse(405, "text/html"), FakeResponse(200, "image/jpeg"), True, True),
    (FakeResponse(403, "text/html"), FakeResponse(200, "image/jpeg"), True, True),
    (FakeResponse(403, "text/html"), FakeResponse(403, "text/html"), False, True),
    (FakeResponse(200, None), FakeResponse(200, "image/png"), True, True),
    (requests.ConnectionError("HEAD dropped"), FakeResponse(200, "image/jpeg"), True, True),
    (requests.ReadTimeout("slow"), FakeResponse(200, "image/jpeg"), False, False),
    (requests.ConnectTimeout("unreachable"), None, False, False),
    (FakeResponse(405, "text/html"), requests.Timeout("slow"), False, True),
])
def test_loads_as_image(web, head, get, ok, used_get):
    web.head_answers[URL] = head
    if get is not None:
        web.get_answers[URL] = get
    assert images.loads_as_image(URL) is ok
    assert (("GET", URL) in web.calls) is used_get


@pytest.mark.parametrize("error", [
    RatelimitException("https://duckduckgo.com/i.js 202 Ratelimit"),
    TimeoutException("timed out"),
    DDGSException("RatelimitException('202 Ratelimit')"),
    requests.ConnectionError("offline"),
    OSError("network is unreachable"),
    ValueError("unexpected answer"),
])
def test_rate_limits_and_network_errors_return_none_silently(search, web, error):
    search.error = error
    assert get_real_car_photo("Skoda", "Fabia", 2007) is None
    with pytest.raises(PhotoSearchUnavailable):
        find_real_car_photo("Skoda", "Fabia", 2021)
    assert web.calls == []


def test_after_a_rate_limit_searches_pause_then_resume(search, web, monkeypatch):
    clock = types.SimpleNamespace(now=1000.0)
    monkeypatch.setattr(images, "time", types.SimpleNamespace(monotonic=lambda: clock.now))
    search.error = RatelimitException("202 Ratelimit")
    assert get_real_car_photo("Skoda", "Fabia", 2007) is None
    search.error = None
    search.results = [result("https://cars.example.com/fabia.jpg")]
    clock.now += 30
    assert get_real_car_photo("Skoda", "Fabia", 2007) is None
    assert len(search.queries) == 1
    clock.now += 31
    assert get_real_car_photo("Skoda", "Fabia", 2007) == "https://cars.example.com/fabia.jpg"
    assert len(search.queries) == 2


def test_no_results_is_an_answer_not_a_failure(search, web):
    search.error = DDGSException("No results found.")
    assert find_real_car_photo("Skoda", "Fabia", 2007) is None
    assert images._cooldown_until == 0.0


def test_query_leaves_out_an_empty_model():
    assert photo_query("Skoda", "Fabia", 2007) == "2007 Skoda Fabia exterior"
    assert photo_query("Skoda", "", 2007) == "2007 Skoda exterior"


@pytest.mark.parametrize("url, usable", [
    ("https://a.example.com/car.jpg", True),
    ("http://a.example.com/car.webp?w=800", True),
    ("ftp://a.example.com/car.jpg", False),
    ("/relative/car.jpg", False),
    ("https://a.example.com/car.SVG", False),
    ("https://a.example.com/vw-logo.jpg", False),
    ("https://a.example.com/icons/car.png", False),
    (None, False),
])
def test_is_usable_url(url, usable):
    assert is_usable_url(url) is usable


def test_shrink_photo_makes_a_jpeg_that_fits_1280():
    jpeg = shrink_photo(picture(2600, 1300, "PNG"))
    with Image.open(io.BytesIO(jpeg)) as image:
        assert image.format == "JPEG" and image.size == (1280, 640)


@pytest.mark.parametrize("data", [b"<html>not a picture</html>", b"", picture(300, 200), picture(2000, 1300)[:400]])
def test_shrink_photo_rejects_non_pictures_thumbnails_and_truncated_files(data):
    assert shrink_photo(data) is None


def test_download_photo_returns_a_shrunk_jpeg(web):
    web.get_answers[URL] = FakeResponse(200, "image/webp", body=picture(1600, 1000, "WEBP"))
    jpeg = download_photo(URL)
    assert jpeg[:3] == b"\xff\xd8\xff"
    assert web.calls == [("GET", URL)]


@pytest.mark.parametrize("response", [
    FakeResponse(403, "text/html", body=b"Forbidden"),
    FakeResponse(200, "text/html", body=b"<html></html>"),
    FakeResponse(200, "image/svg+xml", body=b"<svg/>"),
    FakeResponse(200, "image/jpeg", body=b"not really a jpeg"),
    FakeResponse(200, "image/jpeg", body=b"x", length=50 * 1024 * 1024),
    requests.ReadTimeout("slow"),
])
def test_download_photo_rejects_unusable_answers(web, response):
    web.get_answers[URL] = response
    assert download_photo(URL) is None


def test_download_stops_reading_a_file_that_is_too_big(web, monkeypatch):
    monkeypatch.setattr(images, "MAX_DOWNLOAD_BYTES", 1000)
    web.get_answers[URL] = FakeResponse(200, "image/png", body=picture(1600, 1000))
    assert download_photo(URL) is None


def test_fetch_skips_a_403_and_returns_the_next_photo(search, web):
    blocked, good = "https://blocked.example.com/fabia.jpg", "https://ok.example.com/fabia.jpg"
    search.results = [result(blocked), result(good)]
    web.get_answers[blocked] = FakeResponse(403, "text/html", body=b"Forbidden")
    web.get_answers[good] = FakeResponse(200, "image/jpeg", body=picture(1600, 1000, "JPEG"))
    photo = fetch_real_car_photo("Skoda", "Fabia", 2007)
    assert photo[:3] == b"\xff\xd8\xff"
    assert sorted(web.calls) == [("GET", blocked), ("GET", good)]


def test_fetch_downloads_candidates_at_once_and_keeps_the_ranking(search, monkeypatch):
    urls = [f"https://site{i}.example.com/fabia.jpg" for i in range(5)]
    search.results = [result(url) for url in urls]

    def fake_download(url):
        time.sleep(0.3)
        return None if url == urls[0] else url.encode()

    monkeypatch.setattr(images, "download_photo", fake_download)
    start = time.perf_counter()
    assert fetch_real_car_photo("Skoda", "Fabia", 2007) == urls[1].encode()
    assert time.perf_counter() - start < 0.9


def test_download_gives_up_on_a_photo_that_trickles_in(web, monkeypatch):
    clock = types.SimpleNamespace(now=0.0)

    def tick():
        clock.now += 11
        return clock.now

    monkeypatch.setattr(images, "time", types.SimpleNamespace(monotonic=tick))
    web.get_answers[URL] = FakeResponse(200, "image/png", body=picture(1600, 1000))
    assert download_photo(URL) is None


def test_fetch_returns_none_when_nothing_downloads(search, web):
    search.results = [result("https://dead.example.com/fabia.jpg")]
    web.get_answers["https://dead.example.com/fabia.jpg"] = FakeResponse(404, "text/html")
    assert fetch_real_car_photo("Skoda", "Fabia", 2007) is None


def test_fetch_raises_on_a_rate_limit_so_the_app_can_retry_later(search, web):
    search.error = RatelimitException("202 Ratelimit")
    with pytest.raises(PhotoSearchUnavailable):
        fetch_real_car_photo("Skoda", "Fabia", 2007)
    assert web.calls == []
