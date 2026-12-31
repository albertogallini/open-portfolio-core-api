"""The configurable REST price source.

Each test here is a property the fixed income path depends on, not a
restatement of the implementation.
"""

import datetime as dt
import json
import os
from unittest import mock

import pandas as pd
import pytest

from oport import fields, price_api


@pytest.fixture(autouse=True)
def _clean_env():
    saved = {k: os.environ.get(k) for k in
             (price_api.URL_ENV, price_api.TOKEN_ENV, price_api.FIELD_ENV,
              price_api.PERCENT_ENV)}
    for key in saved:
        os.environ.pop(key, None)
    yield
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _answer(payload):
    """Patch urlopen to return this payload."""
    class _Response:
        def read(self):
            return json.dumps(payload).encode()
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return False
    return mock.patch("urllib.request.urlopen", return_value=_Response())


def test_unconfigured_is_silent_not_an_error():
    """Most portfolios hold no bonds and must not gain a dependency on a
    service they never needed."""
    assert price_api.configured() is False
    assert price_api.fetch_prices("IT0005729733") is None


def test_an_unreachable_endpoint_returns_none_rather_than_raising():
    """A price source being down must not stop a portfolio being built from
    the sources that are up."""
    os.environ[price_api.URL_ENV] = "http://127.0.0.1:9/{isin}"
    assert price_api.fetch_prices("IT0005729733") is None


def test_isin_is_substituted_into_the_url():
    os.environ[price_api.URL_ENV] = "http://x/instrument/{isin}/daily"
    url = price_api._url_for("IT0005729733", None, None)
    assert url == "http://x/instrument/IT0005729733/daily"


def test_isin_becomes_a_query_parameter_when_the_url_has_no_placeholder():
    """Both endpoint shapes work without a code change."""
    os.environ[price_api.URL_ENV] = "http://x/prices"
    url = price_api._url_for("IT0005729733", None, None)
    assert url == "http://x/prices?isin=IT0005729733"


def test_dates_are_passed_through():
    os.environ[price_api.URL_ENV] = "http://x/{isin}"
    url = price_api._url_for("X", dt.date(2024, 1, 2), dt.date(2024, 3, 4))
    assert "start_date=2024-01-02" in url and "end_date=2024-03-04" in url


def test_curve_service_shape_is_understood():
    """The real payload from the fixed income service, unaltered."""
    os.environ[price_api.URL_ENV] = "http://x/instrument/{isin}/daily"
    payload = {"isin": "IT0005729733", "observations": [
        {"obs_date": "2026-12-28", "clean_price": 99.379,
         "accrued_interest": 0.00534, "coupon": 0.0},
        {"obs_date": "2026-12-29", "clean_price": 99.358,
         "accrued_interest": 0.00542, "coupon": 0.0},
    ]}
    with _answer(payload):
        frame = price_api.fetch_prices("IT0005729733")
    assert list(frame["Date"].dt.strftime("%Y-%m-%d")) == ["2026-12-28", "2026-12-29"]
    assert frame[fields.FIELD_CLOSE].tolist() == pytest.approx([0.99379, 0.99358])
    # Bond fields ride along exactly as they do from a custom price file.
    assert fields.FIELD_ACCRUED_INTEREST in frame.columns
    assert fields.FIELD_COUPON in frame.columns


def test_a_bare_list_payload_works_too():
    """An endpoint need not wrap its rows in an envelope."""
    os.environ[price_api.URL_ENV] = "http://x/{isin}"
    with _answer([{"date": "2026-01-02", "close": 101.5}]):
        frame = price_api.fetch_prices("X")
    assert frame[fields.FIELD_CLOSE].tolist() == pytest.approx([1.015])


def test_rows_without_a_price_are_not_observations():
    """The fixed income service returns a row per calendar day, with a null
    price on days the bond did not trade. Carrying those as observations
    would invent a flat line where there was no market."""
    os.environ[price_api.URL_ENV] = "http://x/{isin}"
    payload = {"observations": [
        {"obs_date": "2026-01-02", "clean_price": 100.0},
        {"obs_date": "2026-01-03", "clean_price": None},
        {"obs_date": "2026-01-04", "clean_price": 0},
        {"obs_date": "2026-01-05", "clean_price": 100.4},
    ]}
    with _answer(payload):
        frame = price_api.fetch_prices("X")
    assert len(frame) == 2
    assert frame[fields.FIELD_CLOSE].tolist() == pytest.approx([1.0, 1.004])


def test_an_unrecognised_shape_is_declined_rather_than_guessed():
    os.environ[price_api.URL_ENV] = "http://x/{isin}"
    with _answer({"observations": [{"when": "2026-01-02", "amount": 100.0}]}):
        assert price_api.fetch_prices("X") is None


def test_a_token_is_sent_when_one_is_configured():
    os.environ[price_api.URL_ENV] = "http://x/{isin}"
    os.environ[price_api.TOKEN_ENV] = "secret-token"
    seen = {}

    class _Response:
        def read(self):
            return b'{"observations": []}'
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return False

    def _capture(request, timeout=None):
        seen.update(request.headers)
        return _Response()

    with mock.patch("urllib.request.urlopen", side_effect=_capture):
        price_api.fetch_prices("X")
    assert seen.get("Authorization") == "Bearer secret-token"


def test_a_percent_of_par_quote_becomes_units():
    """A bond quotes at 99.90 meaning 99.90% of nominal, and this engine
    multiplies quantity by price. Left in percent, a 40,000 nominal holding
    is valued at 3,996,000 instead of 39,960 - a hundred times too large, and
    it looks like a plausible number rather than an obvious fault."""
    os.environ[price_api.URL_ENV] = "http://x/{isin}"
    with _answer({"observations": [{"obs_date": "2026-12-29", "clean_price": 99.90}]}):
        frame = price_api.fetch_prices("X")
    assert frame[fields.FIELD_CLOSE].tolist() == pytest.approx([0.999])
    assert 40000 * frame[fields.FIELD_CLOSE].iloc[0] == pytest.approx(39960.0)


def test_per_unit_fields_are_not_divided():
    """Accrued interest, coupon, factor and paydown already arrive per unit
    of notional - the fixed income service returns 0.00534 for 0.534% accrued
    - so dividing those as well would be wrong in the other direction."""
    os.environ[price_api.URL_ENV] = "http://x/{isin}"
    payload = {"observations": [{
        "obs_date": "2026-12-29", "clean_price": 99.90,
        "accrued_interest": 0.00534, "coupon": 0.015, "mtge_factor": 1.0,
    }]}
    with _answer(payload):
        frame = price_api.fetch_prices("X")
    assert frame[fields.FIELD_ACCRUED_INTEREST].iloc[0] == pytest.approx(0.00534)
    assert frame[fields.FIELD_COUPON].iloc[0] == pytest.approx(0.015)
    assert frame[fields.FIELD_MTGE_FACTOR].iloc[0] == pytest.approx(1.0)


def test_an_endpoint_quoting_units_is_left_alone():
    os.environ[price_api.URL_ENV] = "http://x/{isin}"
    os.environ[price_api.PERCENT_ENV] = "false"
    with _answer({"observations": [{"obs_date": "2026-12-29", "clean_price": 0.999}]}):
        frame = price_api.fetch_prices("X")
    assert frame[fields.FIELD_CLOSE].tolist() == pytest.approx([0.999])


def test_a_row_saying_it_is_not_in_percent_overrides_the_default():
    """The source knows its own convention; the configured default is a
    guess, so an explicit flag wins."""
    os.environ[price_api.URL_ENV] = "http://x/{isin}"
    payload = {"observations": [
        {"obs_date": "2026-12-29", "clean_price": 0.999, "quoted_in_percent": False}
    ]}
    with _answer(payload):
        frame = price_api.fetch_prices("X")
    assert frame[fields.FIELD_CLOSE].tolist() == pytest.approx([0.999])


def test_dates_outside_the_window_are_filtered():
    os.environ[price_api.URL_ENV] = "http://x/{isin}"
    payload = {"observations": [
        {"obs_date": "2025-01-02", "clean_price": 99.0},
        {"obs_date": "2026-06-02", "clean_price": 100.0},
    ]}
    with _answer(payload):
        frame = price_api.fetch_prices("X", start_date=dt.date(2026, 1, 1))
    assert frame[fields.FIELD_CLOSE].tolist() == pytest.approx([1.0])


def test_a_weekend_keeps_its_accrual_instead_of_being_dropped():
    """A bond accrues on a Saturday though no venue quotes it.

    Dropping the day for want of a price made the accrued look like it had
    gone to nought and come back on the Monday, which reads as a coupon.
    """
    rows = [
        {"obs_date": "2026-11-27", "clean_price": 100.0, "accrued_interest": 0.060000},
        {"obs_date": "2026-11-28", "clean_price": None, "accrued_interest": 0.060205},
        {"obs_date": "2026-11-29", "clean_price": None, "accrued_interest": 0.060411},
        {"obs_date": "2026-11-30", "clean_price": 99.98, "accrued_interest": 0.060616},
    ]
    frame = price_api._as_frame(rows)
    assert len(frame) == 4
    accrued = frame[fields.FIELD_ACCRUED_INTEREST].tolist()
    assert accrued == [0.060000, 0.060205, 0.060411, 0.060616]
    assert frame[fields.FIELD_ACCRUED_INTEREST].gt(0).all()


def test_an_unstated_accrual_is_carried_not_zeroed():
    """Absent is not nought: nought is a coupon date."""
    rows = [
        {"obs_date": "2026-11-27", "clean_price": 100.0, "accrued_interest": 0.06},
        {"obs_date": "2026-11-28", "clean_price": None, "accrued_interest": None},
        {"obs_date": "2026-11-30", "clean_price": 99.98, "accrued_interest": 0.0606},
    ]
    frame = price_api._as_frame(rows)
    assert frame[fields.FIELD_ACCRUED_INTEREST].tolist() == [0.06, 0.06, 0.0606]


def test_a_coupon_is_paid_once_and_not_carried():
    """Carrying a coupon forward would pay it again every day."""
    rows = [
        {"obs_date": "2026-11-27", "clean_price": 100.0, "coupon": 0.0125},
        {"obs_date": "2026-11-28", "clean_price": None, "coupon": None},
        {"obs_date": "2026-11-30", "clean_price": 99.98, "coupon": None},
    ]
    frame = price_api._as_frame(rows)
    assert frame[fields.FIELD_COUPON].tolist() == [0.0125, 0.0, 0.0]


def test_a_day_with_neither_price_nor_accrual_is_still_dropped():
    rows = [
        {"obs_date": "2026-11-27", "clean_price": 100.0, "accrued_interest": 0.06},
        {"obs_date": "2026-11-28", "clean_price": None, "accrued_interest": None},
    ]
    # The second day carries the accrual forward, so it is kept. A series
    # that never states an accrual is priced or it is nothing.
    bare = [{"obs_date": "2026-11-27", "clean_price": None}]
    assert price_api._as_frame(bare).empty
    assert len(price_api._as_frame(rows)) == 2
    assert price_api._as_frame(rows)[fields.FIELD_ACCRUED_INTEREST].tolist() == [0.06, 0.06]
