"""Polite scraper for Bulgarian used-car listings on mobile.bg (search result cards only)."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import re
import time
from dataclasses import asdict, dataclass, fields
from datetime import date
from pathlib import Path
from urllib.parse import urlencode

import requests
from bs4 import BeautifulSoup, Tag

from src.config import DATA_DIR

BASE_URL = "https://www.mobile.bg"
SEARCH_PATH = f"{BASE_URL}/obiavi/avtomobili-dzhipove"
SORT_NEWEST = "6"  # the search form's "Най-новите обяви" (newest listings) option
USED_ONLY = "04"  # condition code the form sends with only "Употребяван" (used) ticked
MAX_PAGES_PER_SEARCH = 150  # the site's own limit ("1 2 3 ... 150")

PRICE_BRACKETS_EUR: list[tuple[int | None, int | None]] = [
    (None, 2999), (3000, 5999), (6000, 9999), (10000, 14999),
    (15000, 21999), (22000, 34999), (35000, None),
]


def search_url(price_from: int | None = None, price_to: int | None = None) -> str:
    """Search URL for used cars, newest first, optionally within a EUR price range."""
    params: dict[str, object] = {}
    if price_from is not None:
        params["price"] = price_from
    if price_to is not None:
        params["price1"] = price_to
    params.update(sort=SORT_NEWEST, nup=USED_ONLY)
    return f"{SEARCH_PATH}?{urlencode(params)}"


@dataclass(frozen=True)
class Search:
    name: str
    url: str


def bracket_searches(brackets=PRICE_BRACKETS_EUR) -> list[Search]:
    searches = []
    for low, high in brackets:
        name = f"eur_{low or 0}-{high}" if high is not None else f"eur_{low}+"
        searches.append(Search(name, search_url(low, high)))
    return searches


DEFAULT_START_URL = search_url()
DEFAULT_OUTPUT = DATA_DIR / "raw" / "bulgaria_cars.csv"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "bg-BG,bg;q=0.9,en;q=0.8",
}
DELAY_RANGE_S = (1.5, 3.0)
TIMEOUT_S = 20
MAX_ATTEMPTS = 2
MAX_BACKOFF_S = 120
BLOCK_PATTERN = re.compile(r"captcha|cf-chl|access denied|too many requests", re.I)

log = logging.getLogger("scraper")

# The site's own Bulgarian words, matched as text: they must stay as they are.
FUEL_RULES = [  # first match wins, so the more specific patterns come first
    ("plug-in", "Plug-in Hybrid"),
    ("хибрид", "Hybrid"),
    ("газ", "LPG"),
    ("метан", "CNG"),
    ("водород", "Hydrogen"),
    ("електр", "Electric"),
    ("дизел", "Diesel"),
    ("бензин", "Gasoline"),
]
GEAR_RULES = [("полуавтомат", "Semi-automatic"), ("автомат", "Automatic"), ("ръчн", "Manual")]
CURRENCY_SYMBOLS = {"€": "EUR", "eur": "EUR", "лв": "BGN", "bgn": "BGN", "$": "USD", "usd": "USD"}
MULTI_WORD_MAKES = ["Alfa Romeo", "Aston Martin", "Land Rover", "Rolls Royce", "Great Wall", "Lynk & Co"]
# Titles are free text, so this is a heuristic; the raw title is kept for re-parsing.
MULTI_WORD_MODELS = sorted([
    "Range Rover Sport", "Range Rover Evoque", "Range Rover Velar", "Range Rover",
    "Discovery Sport", "Santa Fe", "Grand Cherokee", "Grand Vitara", "Grand Scenic",
    "Grand Espace", "Grand C-Max", "Grand Tourneo", "Grand Santa Fe", "Grand Picasso",
    "C4 Grand Picasso", "C4 Picasso", "Golf Plus", "Golf Sportsvan", "Golf Variant",
    "Passat CC", "Model S", "Model 3", "Model X", "Model Y", "Land Cruiser", "RAV 4",
    "Rav 4", "Space Star", "Grand Kangoo", "Ioniq 5", "Ioniq 6", "Clio Grandtour",
    "Megane Grandtour", "Scenic RX4", "Leon ST", "Octavia RS", "Range Rover Sport SVR",
], key=len, reverse=True)

YEAR_RE = re.compile(r"\b(19[5-9]\d|20\d\d)\s*г\.?")
KM_RE = re.compile(r"([\d\s\u00a0]+)\s*км\b", re.I)
HP_RE = re.compile(r"(\d+)\s*к\.\s*с\.", re.I)


@dataclass
class Listing:
    make: str | None
    model: str | None
    price: int | None
    currency: str | None
    year: int | None
    mileage_km: int | None
    fuel: str | None
    gear: str | None
    hp: int | None
    location: str | None
    url: str | None
    region: str | None = None
    title: str | None = None
    listing_id: str | None = None
    scraped_on: str | None = None
    search: str | None = None


COLUMNS = [f.name for f in fields(Listing)]


def _text(node: Tag | None) -> str | None:
    if node is None:
        return None
    text = re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()
    return text or None


def _digits(text: str) -> int | None:
    digits = re.sub(r"\D", "", text)
    return int(digits) if digits else None


def parse_price(text: str | None) -> tuple[int | None, str | None]:
    """'3 200 €' -> (3200, 'EUR'); 'Цена по договаряне' (negotiable) -> (None, None)."""
    if not text or not re.search(r"\d", text):
        return None, None
    first = re.search(r"[\d\s\u00a0.,]*\d\s*(€|лв\.?|\$|EUR|BGN|USD)?", text, re.I)
    amount = _digits(re.sub(r"[.,]\d{2}\b", "", first.group(0))) if first else None
    symbol = (first.group(1) or "").lower().rstrip(".") if first else ""
    return amount, CURRENCY_SYMBOLS.get(symbol)


def _match_rule(text: str, rules: list[tuple[str, str]]) -> str | None:
    lowered = text.lower()
    return next((label for key, label in rules if key in lowered), None)


def parse_params(spans: list[str]) -> dict:
    """Pick year, mileage, hp, fuel and gearbox out of the card's spec list."""
    out = {"year": None, "mileage_km": None, "hp": None, "fuel": None, "gear": None}
    for span in spans:
        if out["year"] is None and (m := YEAR_RE.search(span)):
            out["year"] = int(m.group(1))
        elif out["mileage_km"] is None and (m := KM_RE.search(span)):
            out["mileage_km"] = _digits(m.group(1))
        elif out["hp"] is None and (m := HP_RE.search(span)):
            out["hp"] = int(m.group(1))
        elif out["gear"] is None and (gear := _match_rule(span, GEAR_RULES)):
            out["gear"] = gear
        elif out["fuel"] is None and (fuel := _match_rule(span, FUEL_RULES)):
            out["fuel"] = fuel
    return out


def split_make_model(title: str | None) -> tuple[str | None, str | None]:
    """Best-effort split of a free-text card title into make and model."""
    if not title:
        return None, None
    lowered = title.lower()
    make = next((m for m in MULTI_WORD_MAKES if lowered.startswith(m.lower() + " ")), None)
    make = make or title.split()[0]
    remainder = title[len(make):].strip()
    if not remainder:
        return make, None
    known = next((m for m in MULTI_WORD_MODELS
                  if remainder.lower() == m.lower() or remainder.lower().startswith(m.lower() + " ")), None)
    if known:
        return make, known
    rest = remainder.split()
    model = rest[0]
    if len(rest) > 1 and re.fullmatch(r"[A-Za-z]{1,3}", model) and re.fullmatch(r"\d{1,3}[a-zA-Z]?", rest[1]):
        model = f"{model} {rest[1]}"
    return make, model


def parse_location(text: str | None) -> tuple[str | None, str | None]:
    """'Регион: обл. Бургас, гр. Бургас' -> location 'Бургас', region 'Бургас'."""
    if not text:
        return None, None
    region = re.search(r"обл\.\s*([^,]+)", text)
    place = re.search(r"(?:гр\.|с\.)\s*([^,]+)", text) or re.search(r"Намира се в\s+([^,]+)", text)
    location = place.group(1).strip() if place else None
    return location, region.group(1).strip() if region else None


def parse_card(card: Tag, scraped_on: str) -> Listing:
    """Turn one search-result card into a Listing; absent fields become None."""
    title_link = card.select_one("a.title")
    title = _text(title_link)
    href = title_link.get("href") if title_link else None
    url = f"https:{href}" if href and href.startswith("//") else href
    price, currency = parse_price(_text(card.select_one(".price > div")))
    params = parse_params([_text(s) or "" for s in card.select(".params span")])
    location, region = parse_location(_text(card.select_one(".seller")))
    make, model = split_make_model(title)
    listing_id = card.get("id", "").removeprefix("ida") or None
    return Listing(make=make, model=model, price=price, currency=currency, url=url,
                   location=location, region=region, title=title, listing_id=listing_id,
                   scraped_on=scraped_on, **params)


def parse_results_page(html: str, scraped_on: str | None = None) -> list[Listing]:
    soup = BeautifulSoup(html, "html.parser")
    scraped_on = scraped_on or date.today().isoformat()
    return [parse_card(card, scraped_on) for card in soup.select("div.item[id^=ida]")]


class BlockedError(RuntimeError):
    """The site returned something that looks like a bot wall: stop, don't retry."""


class FetchError(RuntimeError):
    """A page could not be fetched even after the retry; the caller skips it."""


def page_url(start_url: str, page: int) -> str:
    """Page N of a search, keeping its query string: '/x?sort=6' -> '/x/p-2?sort=6'."""
    if page == 1:
        return start_url
    path, sep, query = start_url.partition("?")
    return f"{path.rstrip('/')}/p-{page}{sep}{query}"


def _retry_after(response: requests.Response, default: int) -> int:
    try:
        return min(int(response.headers.get("Retry-After", "")), MAX_BACKOFF_S)
    except ValueError:
        return default


def fetch(session: requests.Session, url: str) -> str:
    """GET a page; timeouts, 429 and 5xx get one retry after a backoff, then FetchError."""
    problem, wait = "", 0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if attempt > 1:
            log.info("  %s; retrying in %ss", problem, wait)
            time.sleep(wait)
        try:
            response = session.get(url, timeout=TIMEOUT_S)
        except (requests.ConnectionError, requests.Timeout) as exc:
            problem, wait = exc.__class__.__name__, 10
            continue
        status = response.status_code
        if status == 403:
            raise BlockedError(f"HTTP 403 for {url}")
        if status == 429 or status >= 500:
            problem, wait = f"HTTP {status}", _retry_after(response, 30 if status == 429 else 10)
            continue
        if status != 200:
            raise FetchError(f"HTTP {status}")  # other 4xx: retrying won't help
        if not response.encoding or response.encoding.lower() == "iso-8859-1":
            response.encoding = response.apparent_encoding  # mobile.bg is windows-1251
        text = response.text
        if BLOCK_PATTERN.search(text[:5000]) and 'div class="item' not in text:
            raise BlockedError(f"block page returned for {url}")
        return text
    raise FetchError(f"{problem} after {MAX_ATTEMPTS} attempts")


class CsvCheckpoint:
    """Buffers rows and appends them to the CSV every N pages (and on close)."""

    def __init__(self, path: Path, checkpoint_every: int, resume: bool):
        self.path = Path(path)
        self.progress_path = self.path.with_suffix(".progress.json")
        self.checkpoint_every = max(1, checkpoint_every)
        self.buffer: list[Listing] = []
        self.pages_since_flush = 0
        self.last_page: dict[str, int] = {}
        self.exhausted: set[str] = set()
        self.skipped: list[str] = []
        self.seen: set[str] = set()
        self.rows_written = 0
        if resume and self.path.exists():
            with self.path.open(newline="", encoding="utf-8") as f:
                self.seen = {row["listing_id"] for row in csv.DictReader(f) if row["listing_id"]}
            if self.progress_path.exists():
                state = json.loads(self.progress_path.read_text())
                self.last_page = state.get("last_page", {})
                self.exhausted = set(state.get("exhausted", []))
                self.skipped = state.get("skipped", [])
        elif not resume:
            self.path.unlink(missing_ok=True)
            self.progress_path.unlink(missing_ok=True)

    def add_page(self, search: str, page: int, listings: list[Listing]) -> int:
        """Queue a page's listings, skipping ads already saved."""
        new = [x for x in listings if x.listing_id not in self.seen]
        self.seen.update(x.listing_id for x in new if x.listing_id)
        self.buffer.extend(new)
        self.last_page[search] = page
        self.pages_since_flush += 1
        return len(new)

    def checkpoint_if_due(self) -> None:
        if self.pages_since_flush >= self.checkpoint_every:
            self.flush()

    def flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.path.exists()
        with self.path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerows(asdict(x) for x in self.buffer)
        self.rows_written += len(self.buffer)
        state = {"last_page": self.last_page, "exhausted": sorted(self.exhausted),
                 "skipped": self.skipped}
        self.progress_path.write_text(json.dumps(state, indent=1))
        if self.buffer:
            log.info("  checkpoint: saved %d rows (%d unique so far)", len(self.buffer), len(self.seen))
        self.buffer.clear()
        self.pages_since_flush = 0


def _setup_logging(output: Path) -> None:
    log.setLevel(logging.INFO)
    log.handlers.clear()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    for handler in (logging.StreamHandler(), logging.FileHandler(Path(output).with_suffix(".log"))):
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
        log.addHandler(handler)


def scrape(searches: list[Search], pages_per_search: int, output: Path = DEFAULT_OUTPUT,
           checkpoint_every: int = 10, resume: bool = False) -> Path:
    _setup_logging(output)
    pages_per_search = min(pages_per_search, MAX_PAGES_PER_SEARCH)
    store = CsvCheckpoint(output, checkpoint_every, resume)
    session = requests.Session()
    session.headers.update(HEADERS)
    first_request = True
    log.info("Scraping %d search(es) x up to %d pages -> %s", len(searches), pages_per_search, output)
    try:
        for search in searches:
            start = store.last_page.get(search.name, 0) + 1
            if search.name in store.exhausted or start > pages_per_search:
                log.info("[%s] already done, skipping", search.name)
                continue
            failures_in_a_row = pages_without_new = 0
            for page in range(start, pages_per_search + 1):
                if not first_request:
                    time.sleep(random.uniform(*DELAY_RANGE_S))
                first_request = False
                url = page_url(search.url, page)
                try:
                    html = fetch(session, url)
                except FetchError as exc:
                    store.skipped.append(url)
                    log.warning("[%s] page %d skipped: %s (%s)", search.name, page, exc, url)
                    failures_in_a_row += 1
                    if failures_in_a_row >= 3:
                        log.error("[%s] 3 failed pages in a row; moving on", search.name)
                        break
                    continue
                failures_in_a_row = 0
                listings = parse_results_page(html)
                if not listings:
                    log.info("[%s] page %d: no listings, end of results", search.name, page)
                    store.exhausted.add(search.name)
                    break
                for listing in listings:
                    listing.search = search.name
                new = store.add_page(search.name, page, listings)
                log.info("[%s] page %d: %d cards, %d new", search.name, page, len(listings), new)
                store.checkpoint_if_due()
                # Past the last page the site may repeat it; two pages with nothing new means the end.
                pages_without_new = pages_without_new + 1 if new == 0 else 0
                if pages_without_new >= 2:
                    log.info("[%s] two pages with no new ads, end of results", search.name)
                    store.exhausted.add(search.name)
                    break
    except KeyboardInterrupt:
        log.info("Interrupted; saving what we have ... (continue with --resume)")
    except BlockedError as exc:
        log.error("Stopped: %s. Try again later rather than pushing harder.", exc)
    finally:
        store.flush()
    log.info("Done: %d new rows this run, %d unique listings in %s, %d skipped page(s)",
             store.rows_written, len(store.seen), output, len(store.skipped))
    for handler in log.handlers:
        handler.close()
    log.handlers.clear()
    return Path(output)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Scrape mobile.bg used-car search result cards.")
    parser.add_argument("--mode", choices=["brackets", "newest"], default="brackets",
                        help="brackets: one search per EUR price bracket (default); "
                             "newest: a single newest-first search")
    parser.add_argument("--pages", type=int, default=30, help="pages per search (max 150)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint-every", type=int, default=10, help="pages between CSV saves")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted run")
    args = parser.parse_args(argv)
    searches = bracket_searches() if args.mode == "brackets" else [Search("newest", DEFAULT_START_URL)]
    scrape(searches, args.pages, args.output, args.checkpoint_every, args.resume)


if __name__ == "__main__":
    main()
