"""Real photos of a car, found with DuckDuckGo image search (free, no API key)."""
from __future__ import annotations

import io
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import requests
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from PIL import Image, ImageOps

log = logging.getLogger(__name__)

MAX_RESULTS = 5
SEARCH_TIMEOUT_S = 5
CHECK_TIMEOUT_S = 3
CHECK_BUDGET_S = 6
COOLDOWN_S = 60
DOWNLOAD_TIMEOUT_S = 5
DOWNLOAD_BUDGET_S = 10
MAX_DOWNLOAD_BYTES = 10 * 1024 * 1024
MAX_PHOTO_SIDE = 1280
MIN_PHOTO_WIDTH = 400
JPEG_QUALITY = 85
NO_RESULTS_MESSAGE = "No results found"  # ddgs's message when the search worked but was empty

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/130.0 Safari/537.36",
    "Accept": "image/avif,image/webp,image/png,image/jpeg,image/*;q=0.8",
}

SKIPPED_EXTENSIONS = (".svg", ".heic", ".heif", ".tif", ".tiff", ".ico", ".gif")
SKIPPED_WORDS = ("logo", "icon", "badge", "emblem")
SKIPPED_IMAGE_TYPES = {"image/svg+xml", "image/heic", "image/heif", "image/tiff", "image/x-icon",
                       "image/vnd.microsoft.icon", "image/gif"}
GONE = {404, 410}

_cooldown_lock = threading.Lock()
_cooldown_until = 0.0


class PhotoSearchUnavailable(Exception):
    """The photo search could not run (rate limit, network, timeout); try again later."""


def photo_query(make: str, model: str, year: int) -> str:
    """ "2007 Skoda Fabia exterior"; an empty model is left out."""
    return " ".join(part for part in (str(year), make, model, "exterior") if part)


def is_usable_url(url: object) -> bool:
    """An http(s) link to what looks like a photo (not an SVG, logo or icon)."""
    if not isinstance(url, str):
        return False
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    path = parsed.path.lower()
    return not path.endswith(SKIPPED_EXTENSIONS) and not any(word in url.lower() for word in SKIPPED_WORDS)


def _content_type(response) -> str:
    return response.headers.get("content-type", "").split(";")[0].strip().lower()


def _is_photo_response(response) -> bool:
    content_type = _content_type(response)
    return (response.status_code == 200 and content_type.startswith("image/")
            and content_type not in SKIPPED_IMAGE_TYPES)


def loads_as_image(url: str) -> bool:
    """True if the link answers 200 with a picture a browser can show."""
    try:
        head = requests.head(url, timeout=CHECK_TIMEOUT_S, allow_redirects=True, headers=HEADERS)
        if _is_photo_response(head):
            return True
        if head.status_code in GONE or (head.status_code == 200 and _content_type(head)):
            return False
    except requests.Timeout:
        return False
    except requests.RequestException:
        pass  # some servers drop HEAD requests: try GET
    try:
        with requests.get(url, stream=True, timeout=CHECK_TIMEOUT_S, headers=HEADERS) as response:
            return _is_photo_response(response)
    except requests.RequestException:
        return False


def _start_cooldown() -> None:
    global _cooldown_until
    with _cooldown_lock:
        _cooldown_until = time.monotonic() + COOLDOWN_S


def _cooling_down() -> bool:
    with _cooldown_lock:
        return time.monotonic() < _cooldown_until


def _candidate_urls(make: str, model: str, year: int) -> list[str]:
    """Usable photo links from the search, best first; [] if it found nothing."""
    query = photo_query(make, model, year)
    if _cooling_down():
        raise PhotoSearchUnavailable("cooling down after a failed search")
    try:
        results = DDGS(timeout=SEARCH_TIMEOUT_S).images(query, max_results=MAX_RESULTS)
    except DDGSException as error:  # includes RatelimitException and TimeoutException
        if NO_RESULTS_MESSAGE.lower() in str(error).lower():
            return []
        _start_cooldown()
        raise PhotoSearchUnavailable(f"{type(error).__name__}: {error}") from error
    except Exception as error:
        _start_cooldown()
        raise PhotoSearchUnavailable(f"{type(error).__name__}: {error}") from error
    urls = [result.get("image") if isinstance(result, dict) else None for result in results or []]
    return [url for url in urls if is_usable_url(url)]


def _first(candidates: list[str], accept, budget_s: float, what: str):
    """accept(url) for each candidate in turn until one gives a result, within budget_s."""
    deadline = time.monotonic() + budget_s
    for url in candidates:
        if time.monotonic() > deadline:
            log.info("Photo %s ran out of time", what)
            break
        found = accept(url)
        if found:
            return found
    return None


def find_real_car_photo(make: str, model: str, year: int) -> str | None:
    """URL of a real photo of this car, or None if the search found no usable photo."""
    candidates = _candidate_urls(make, model, year)
    return _first(candidates, lambda url: url if loads_as_image(url) else None, CHECK_BUDGET_S, "check")


def shrink_photo(data: bytes) -> bytes | None:
    """JPEG that fits MAX_PHOTO_SIDE, or None if undecodable or too small to show."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image)  # phone photos: honour the rotation tag
            if image.width < MIN_PHOTO_WIDTH:
                return None
            image = image.convert("RGB")
            image.thumbnail((MAX_PHOTO_SIDE, MAX_PHOTO_SIDE))
            out = io.BytesIO()
            image.save(out, format="JPEG", quality=JPEG_QUALITY, optimize=True)
            return out.getvalue()
    except Exception:
        return None


def download_photo(url: str) -> bytes | None:
    """The candidate as a shrunk JPEG, or None if it isn't a usable picture."""
    started = time.monotonic()
    try:
        with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT_S, headers=HEADERS) as response:
            if not _is_photo_response(response):
                return None
            declared = response.headers.get("content-length", "")
            if declared.isdigit() and int(declared) > MAX_DOWNLOAD_BYTES:
                return None
            data = bytearray()
            for chunk in response.iter_content(chunk_size=64 * 1024):
                data += chunk
                if len(data) > MAX_DOWNLOAD_BYTES or time.monotonic() - started > DOWNLOAD_BUDGET_S:
                    return None
    except requests.RequestException:
        return None
    return shrink_photo(bytes(data))


def fetch_real_car_photo(make: str, model: str, year: int) -> bytes | None:
    """JPEG bytes or None; candidates download in parallel and the best-ranked wins."""
    candidates = _candidate_urls(make, model, year)
    if not candidates:
        return None
    pool = ThreadPoolExecutor(max_workers=len(candidates), thread_name_prefix="photo-download")
    try:
        downloads = [pool.submit(download_photo, url) for url in candidates]
        for download in downloads:  # best-ranked first; they all run at the same time
            photo = download.result()
            if photo:
                return photo
        return None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def get_real_car_photo(make: str, model: str, year: int) -> str | None:
    """URL of a real photo of this car, or None; never raises."""
    try:
        return find_real_car_photo(make, model, year)
    except PhotoSearchUnavailable as error:
        log.info("Photo search unavailable for %s %s %s: %s", year, make, model, error)
        return None
