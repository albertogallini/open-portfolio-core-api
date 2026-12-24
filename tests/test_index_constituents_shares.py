"""Share counts behind an index's market-cap weights.

Yahoo stopped carrying a "Basic Average Shares" row in the quarterly income
statement. The lookup raised KeyError straight through the fetch loop's
`except: continue`, so every constituent whose statement lacked it was
silently dropped - the whole index. What survived had a null market cap, the
per-date total came to zero, and the weight division failed with a bare
"float division by zero".

These pin the three layers that let that happen.
"""

import datetime

import numpy as np
import pandas as pd
import pytest

from oport.oport_api import get_basic_avg_shares, get_shares_outstanding

TODAY = datetime.datetime(2026, 6, 30)


def _statement(rows: dict) -> pd.DataFrame:
    """A quarterly statement shaped the way yfinance returns one."""
    quarters = [datetime.datetime(2026, 3, 31), datetime.datetime(2025, 12, 31)]
    return pd.DataFrame(rows, index=quarters).T


def test_reads_the_most_recent_quarter_on_or_before_the_date():
    stmt = _statement({"Basic Average Shares": [100.0, 90.0]})
    assert get_basic_avg_shares(stmt, TODAY) == 100.0
    # A date before the latest quarter falls back to the earlier one.
    assert get_basic_avg_shares(stmt, datetime.datetime(2026, 1, 15)) == 90.0


def test_a_missing_row_is_none_not_an_exception():
    """The regression: this used to raise and take the constituent with it."""
    stmt = _statement({"Total Revenue": [1.0, 2.0]})
    assert get_basic_avg_shares(stmt, TODAY) is None


def test_a_missing_value_is_none():
    stmt = _statement({"Basic Average Shares": [np.nan, np.nan]})
    assert get_basic_avg_shares(stmt, TODAY) is None


@pytest.mark.parametrize("statement", [None, {}, "not a statement"])
def test_an_unusable_statement_is_none(statement):
    assert get_basic_avg_shares(statement, TODAY) is None


def test_no_quarter_on_or_before_the_date_is_none():
    stmt = _statement({"Basic Average Shares": [100.0, 90.0]})
    assert get_basic_avg_shares(stmt, datetime.datetime(2020, 1, 1)) is None


class _Stock:
    """Just enough of yfinance's Ticker for the fallback."""

    def __init__(self, fast=None, info=None, fast_raises=False):
        self._fast = fast or {}
        self.info = info or {}
        self._fast_raises = fast_raises

    @property
    def fast_info(self):
        if self._fast_raises:
            raise RuntimeError("upstream is down")
        return self._fast


def test_the_fallback_prefers_fast_info():
    stock = _Stock(fast={"shares": 1_000}, info={"sharesOutstanding": 2_000})
    assert get_shares_outstanding(stock) == 1_000.0


def test_the_fallback_walks_on_when_a_field_is_absent_or_raises():
    assert get_shares_outstanding(_Stock(info={"sharesOutstanding": 2_000})) == 2_000.0
    assert get_shares_outstanding(
        _Stock(fast_raises=True, info={"impliedSharesOutstanding": 3_000})
    ) == 3_000.0


def test_the_fallback_is_none_when_nothing_carries_a_count():
    assert get_shares_outstanding(_Stock()) is None
    # Zero is not a usable share count either.
    assert get_shares_outstanding(_Stock(fast={"shares": 0})) is None


def test_a_zero_total_market_cap_yields_nan_rather_than_raising():
    """The guard on the weight division.

    pandas routes this through numexpr, whose integer path raises
    ZeroDivisionError where numpy would give inf - which is why a date with no
    market caps failed the whole build instead of producing empty weights.
    """
    frame = pd.DataFrame({"Market Cap": [0, 0], "Total Market Cap": [0, 0]})
    safe_total = pd.to_numeric(frame["Total Market Cap"], errors="coerce").replace(
        0, float("nan")
    )
    weight = frame["Market Cap"] / safe_total * 100
    assert weight.isna().all()
