"""A configurable REST price source, keyed by ISIN.

Yahoo covers equities and nothing else here. A BTP resolves through OpenFIGI
to "BTPS 3 10/30/28 2Y" - a Bloomberg description, not a Yahoo symbol - so
`yf.Ticker` returns an empty frame for it, and every bond in a portfolio
would price at nothing. The gap is not Yahoo's fault: there is no free
symbol-keyed source for individual bonds, which is why fixed income data
arrives from somewhere else entirely.

So this reads from an endpoint named in configuration rather than from a
particular vendor. Anything that can answer "prices for this ISIN between
these dates" will do; the fixed income service in this stack is one such
endpoint and gets no special treatment here.

**Optional and non-blocking by design.** With no endpoint configured the
source is skipped silently, because most portfolios have no bonds and must
not acquire a hard dependency on a service they never needed. A configured
endpoint that fails is a warning, not an error: a bond that cannot be priced
is dropped from the portfolio rather than taking the run down with it.

Configuration, by environment:

    OPORT_PRICE_API_URL    e.g. http://127.0.0.1:8020/instrument/{isin}/daily
    OPORT_PRICE_API_TOKEN  optional bearer token
    OPORT_PRICE_API_FIELD  optional JSON key holding the rows (default: auto)

`{isin}` in the URL is substituted; without it the ISIN is sent as a query
parameter instead, so both endpoint shapes work without a code change.
"""

import datetime as dt
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import List, Optional

import pandas as pd

from . import fields

URL_ENV = "OPORT_PRICE_API_URL"
TOKEN_ENV = "OPORT_PRICE_API_TOKEN"
FIELD_ENV = "OPORT_PRICE_API_FIELD"

#: Set to "false" for an endpoint that already quotes in units.
PERCENT_ENV = "OPORT_PRICE_API_PERCENT_OF_PAR"

TIMEOUT_SECONDS = 30

#: Response keys that have held the rows in practice. Tried in order when
#: OPORT_PRICE_API_FIELD does not name one.
ROW_KEYS = ("observations", "rows", "data", "prices", "daily", "series")

#: How an endpoint might spell a date and a clean price. Mapped onto the
#: engine's own column names, so the caller never sees the difference.
DATE_KEYS = ("obs_date", "date", "Date", "day")
PRICE_KEYS = ("clean_price", "close", "Close", "price", "last", "mid")

#: Everything else is taken when present and ignored when absent, exactly as
#: a custom price CSV is - which of these exist is a property of the
#: instrument, not something a caller should have to request.
#: Bonds quote as a percent of par by market convention - 99.90 means 99.90%
#: of nominal - while this engine multiplies quantity by price directly. A
#: 40,000 nominal holding at 99.90 is worth 39,960, and leaving the quote in
#: percent values it at 3,996,000: every fixed income position a hundred
#: times too large, and the error looks like a plausible number rather than
#: an obvious fault.
#:
#: Only the price is converted. Accrued interest, coupon, factor and paydown
#: already arrive per unit of notional - the fixed income service returns
#: 0.00534 for 0.534% accrued - so dividing those too would be wrong in the
#: other direction.
PERCENT_OF_PAR_DIVISOR = 100.0

#: An endpoint may say which convention it used, per row. Honoured over the
#: configured default when present, because the source knows and we are
#: guessing.
PERCENT_FLAG_KEY = "quoted_in_percent"

OPTIONAL_KEYS = {
    "accrued_interest": fields.FIELD_ACCRUED_INTEREST,
    "coupon": fields.FIELD_COUPON,
    "mtge_factor": fields.FIELD_MTGE_FACTOR,
    "mtge_paydown": fields.FIELD_MTGE_PAYDOWN,
}

#: How a gap in each of those is closed, which turns on what the number is.
#:
#: Accrued interest and the factor are states: they describe the bond as it
#: stands, so an absent one is carried from the last day that stated it. An
#: unstated accrual must never be read as nought - that is a coupon date, and
#: on any other day it would book away a period's interest and earn it back.
#:
#: A coupon and a paydown are events: they are cash paid on their own date,
#: so an absent one is nothing. Carrying a coupon forward would pay it again
#: every day until the next one.
CARRIED_FORWARD = (fields.FIELD_ACCRUED_INTEREST, fields.FIELD_MTGE_FACTOR)
PAID_ONCE = (fields.FIELD_COUPON, fields.FIELD_MTGE_PAYDOWN)


def quotes_percent_of_par() -> bool:
    """Whether the endpoint quotes bonds as a percent of par.

    Defaults to true because that is the market convention and the usual
    mistake is to forget the conversion, not to apply it twice.
    """
    setting = os.environ.get(PERCENT_ENV, "").strip().lower()
    if setting in ("0", "false", "no", "off"):
        return False
    return True


def configured() -> bool:
    """Whether an endpoint has been named. Absence is not an error."""
    return bool(os.environ.get(URL_ENV, "").strip())


def endpoint() -> str:
    return os.environ.get(URL_ENV, "").strip()


def fetch_prices(
    isin: str, start_date: dt.date = None, end_date: dt.date = None
) -> Optional[pd.DataFrame]:
    """Daily prices for one ISIN, or None when there is nothing to return.

    None covers every "no data" case - unconfigured, unreachable, unknown
    ISIN - because the caller's next step is the same for all of them: try
    the next source.
    """
    if not configured() or not isin or pd.isna(isin):
        return None

    url = _url_for(str(isin).strip(), start_date, end_date)
    headers = {"Accept": "application/json"}
    token = os.environ.get(TOKEN_ENV, "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            payload = json.load(response)
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        # Deliberately quiet: a price source being down must not stop a
        # portfolio from being built out of the sources that are up.
        return None

    rows = _rows_in(payload)
    if not rows:
        return None

    frame = _as_frame(rows)
    if frame is None or frame.empty:
        return None
    if start_date is not None:
        frame = frame[frame["Date"] >= pd.Timestamp(start_date)]
    if end_date is not None:
        frame = frame[frame["Date"] <= pd.Timestamp(end_date)]
    return frame.reset_index(drop=True) if not frame.empty else None


def _url_for(isin: str, start_date, end_date) -> str:
    """Substitute the ISIN into the URL, or append it as a parameter."""
    template = endpoint()
    params = {}
    if start_date is not None:
        params["start_date"] = pd.Timestamp(start_date).strftime("%Y-%m-%d")
    if end_date is not None:
        params["end_date"] = pd.Timestamp(end_date).strftime("%Y-%m-%d")

    if "{isin}" in template:
        url = template.replace("{isin}", urllib.parse.quote(isin))
    else:
        params["isin"] = isin
        url = template

    if not params:
        return url
    joiner = "&" if "?" in url else "?"
    return url + joiner + urllib.parse.urlencode(params)


def _rows_in(payload) -> List[dict]:
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if not isinstance(payload, dict):
        return []

    named = os.environ.get(FIELD_ENV, "").strip()
    for key in ([named] if named else []) + list(ROW_KEYS):
        value = payload.get(key)
        if isinstance(value, list):
            return [r for r in value if isinstance(r, dict)]
    return []


def _as_frame(rows: List[dict]) -> Optional[pd.DataFrame]:
    """Map whatever the endpoint called things onto the engine's names."""
    sample = rows[0]
    date_key = next((k for k in DATE_KEYS if k in sample), None)
    price_key = next((k for k in PRICE_KEYS if k in sample), None)
    if date_key is None or price_key is None:
        return None

    prices = pd.to_numeric([r.get(price_key) for r in rows], errors="coerce")

    # Per-row flag first, then the configured default.
    flags = [r.get(PERCENT_FLAG_KEY) for r in rows]
    stated = [f for f in flags if isinstance(f, bool)]
    in_percent = all(stated) if stated else quotes_percent_of_par()
    if in_percent:
        prices = prices / PERCENT_OF_PAR_DIVISOR

    built = {
        "Date": pd.to_datetime(
            [r.get(date_key) for r in rows], errors="coerce", utc=False
        ),
        fields.FIELD_CLOSE: prices,
    }
    for source_key, column in OPTIONAL_KEYS.items():
        if source_key in sample:
            built[column] = pd.to_numeric(
                [r.get(source_key) for r in rows], errors="coerce"
            )

    frame = pd.DataFrame(built).dropna(subset=["Date"])
    # A zero price is an absent quote rather than a bond worth nothing.
    frame = frame[frame[fields.FIELD_CLOSE].isna() | (frame[fields.FIELD_CLOSE] > 0)]

    # A bond does not trade at the weekend but it still accrues, so a day can
    # carry interest and no quote. Dropping those days for want of a price
    # told the engine the accrued had gone to nought and come back three days
    # later, which it reads as a coupon: a ZAR bond paid a phantom 6% of
    # notional every Saturday and booked a whole quarter's interest as one
    # Monday's income. The price is forward filled downstream; the accrual is
    # what the day is for. Days with neither a price nor any accrual carry
    # nothing and are still dropped.
    # Once a series states any of them it is a bond, and every dated day in
    # it is a day the bond was held: the ones without a quote are kept so the
    # accrual can be carried across them. A series that states none is priced
    # or it is nothing, so a day without a quote is dropped as before.
    attrs = [c for c in OPTIONAL_KEYS.values() if c in frame.columns]
    if not attrs:
        frame = frame.dropna(subset=[fields.FIELD_CLOSE])

    frame = frame.sort_values("Date")
    for column in CARRIED_FORWARD:
        if column in frame.columns:
            frame[column] = frame[column].ffill()
    for column in PAID_ONCE:
        if column in frame.columns:
            frame[column] = frame[column].fillna(0.0)
    return frame
