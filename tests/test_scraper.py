"""Offline tests for src/scraper.py parsing (no network access)."""

import pytest

from src import scraper as s

CARD = """
<div class="item TOP" id="ida123">
  <div class="text">
    <div class="zaglavie">
      <a class="title saveSlink" href="//www.mobile.bg/obiava-123-audi-a6">Audi A6 2.0</a>
      <div class="price"><div>3 200 €</div><span>Не се начислява ДДС</span></div>
    </div>
    <div class="params">
      <span>януари 2009 г.</span><span> 296 000 км</span><span>Светло сив</span>
      <span>Бензинов</span><span>170 к.с.</span><span>Евро 5</span><span>Автоматична</span>
    </div>
    <div class="info">Продавам ... тел. 0888 000 000</div>
    <div class="seller FREE">Регион: обл. Бургас, гр. Бургас</div>
  </div>
</div>
"""
SPARSE_CARD = """
<div class="item" id="ida456">
  <div class="text">
    <div class="zaglavie"><a class="title" href="//www.mobile.bg/obiava-456">Lada Niva</a>
      <div class="price"><div>Цена по договаряне</div></div></div>
    <div class="params"><span>март 1995 г.</span><span>Ръчна</span></div>
  </div>
</div>
"""


def test_full_card_is_parsed():
    (car,) = s.parse_results_page(CARD, scraped_on="2026-12-20")
    assert (car.make, car.model, car.price, car.currency) == ("Audi", "A6", 3200, "EUR")
    assert (car.year, car.mileage_km, car.hp) == (2009, 296000, 170)
    assert (car.fuel, car.gear) == ("Gasoline", "Automatic")
    assert (car.location, car.region) == ("Бургас", "Бургас")
    assert car.url == "https://www.mobile.bg/obiava-123-audi-a6"
    assert car.listing_id == "123"


def test_missing_fields_become_none():
    (car,) = s.parse_results_page(SPARSE_CARD)
    assert car.price is None and car.currency is None
    assert car.mileage_km is None and car.hp is None and car.fuel is None
    assert car.location is None
    assert (car.year, car.gear) == (1995, "Manual")


def test_no_seller_text_or_phone_is_stored():
    (car,) = s.parse_results_page(CARD)
    assert "0888" not in " ".join(str(v) for v in vars(car).values())


@pytest.mark.parametrize(
    "text,expected",
    [("3 200 €", (3200, "EUR")), ("12 500 лв.", (12500, "BGN")), ("1 234,56 €", (1234, "EUR")),
     ("Цена по договаряне", (None, None)), (None, (None, None))],
)
def test_parse_price(text, expected):
    assert s.parse_price(text) == expected


@pytest.mark.parametrize(
    "title,expected",
    [
        ("Audi A6 2.0", ("Audi", "A6")),
        ("Land Rover Range Rover Sport HSE", ("Land Rover", "Range Rover Sport")),
        ("Hyundai Santa fe", ("Hyundai", "Santa Fe")),
        ("Mercedes-Benz C 220 d", ("Mercedes-Benz", "C 220")),
        ("DS DS 7 Crossback", ("DS", "DS 7")),
        ("Alfa Romeo Giulia", ("Alfa Romeo", "Giulia")),
        ("Tesla", ("Tesla", None)),
    ],
)
def test_split_make_model(title, expected):
    assert s.split_make_model(title) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Регион: обл. Благоевград, гр. Гоце Делчев", ("Гоце Делчев", "Благоевград")),
        ("Регион: обл. София, с. Мрамор", ("Мрамор", "София")),
        ("AutoGeorge Намира се в Китай", ("Китай", None)),
        ("Some Dealer Ltd", (None, None)),  # never store a business/person name
    ],
)
def test_parse_location(text, expected):
    assert s.parse_location(text) == expected


def test_page_url_keeps_query_after_page_segment():
    url = s.search_url(3000, 5999)
    assert s.page_url(url, 1) == url
    assert s.page_url(url, 3) == (
        "https://www.mobile.bg/obiavi/avtomobili-dzhipove/p-3?price=3000&price1=5999&sort=6&nup=04"
    )
    assert s.page_url("https://www.mobile.bg/obiavi/x/", 2) == "https://www.mobile.bg/obiavi/x/p-2"


def test_searches_are_used_only_and_newest_first():
    assert s.DEFAULT_START_URL.endswith("?sort=6&nup=04")
    searches = s.bracket_searches()
    assert all("sort=6" in x.url and "nup=04" in x.url for x in searches)
    assert len({x.name for x in searches}) == len(searches)


def test_price_brackets_do_not_overlap_and_cover_everything():
    brackets = s.PRICE_BRACKETS_EUR
    assert brackets[0][0] is None and brackets[-1][1] is None
    for (_, high), (low, _) in zip(brackets, brackets[1:]):
        assert low == high + 1


def test_checkpoint_skips_duplicates_and_resumes(tmp_path):
    (car,) = s.parse_results_page(CARD)
    store = s.CsvCheckpoint(tmp_path / "out.csv", checkpoint_every=1, resume=False)
    assert store.add_page("a", 1, [car]) == 1
    store.checkpoint_if_due()
    assert store.add_page("a", 2, [car]) == 0
    store.exhausted.add("a")
    store.checkpoint_if_due()
    resumed = s.CsvCheckpoint(tmp_path / "out.csv", checkpoint_every=1, resume=True)
    assert resumed.last_page == {"a": 2} and resumed.exhausted == {"a"}
    assert resumed.seen == {"123"}


class FakeResponse:
    def __init__(self, status=200, text="", headers=None):
        self.status_code, self.text, self.headers = status, text, headers or {}
        self.encoding = "utf-8"
        self.apparent_encoding = "utf-8"


class FakeSession:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []
        self.headers = {}

    def get(self, url, timeout):
        self.calls.append(url)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(s.time, "sleep", lambda _: None)


def test_fetch_retries_once_then_gives_up():
    session = FakeSession(FakeResponse(503), FakeResponse(503))
    with pytest.raises(s.FetchError):
        s.fetch(session, "u")
    assert len(session.calls) == 2


def test_fetch_recovers_on_retry():
    session = FakeSession(s.requests.Timeout(), FakeResponse(200, CARD))
    assert s.fetch(session, "u") == CARD


def test_fetch_stops_on_403():
    with pytest.raises(s.BlockedError):
        s.fetch(FakeSession(FakeResponse(403)), "u")


def test_scrape_skips_failed_page_and_keeps_going(tmp_path, monkeypatch):
    card_b = CARD.replace("ida123", "ida789")
    session = FakeSession(
        FakeResponse(200, CARD),
        FakeResponse(500), FakeResponse(500),
        FakeResponse(200, card_b),
    )
    monkeypatch.setattr(s.requests, "Session", lambda: session)
    out = tmp_path / "cars.csv"
    s.scrape([s.Search("t", "https://x/search?a=1")], pages_per_search=3, output=out)
    with out.open(encoding="utf-8") as f:
        rows = list(s.csv.DictReader(f))
    assert [r["listing_id"] for r in rows] == ["123", "789"]
    assert rows[0]["search"] == "t"
    progress = s.json.loads(out.with_suffix(".progress.json").read_text())
    assert progress["skipped"] == ["https://x/search/p-2?a=1"]
    assert "page 2 skipped" in out.with_suffix(".log").read_text()
