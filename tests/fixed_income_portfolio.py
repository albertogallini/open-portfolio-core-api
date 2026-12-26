"""A synthetic fixed income portfolio, for testing the bond terms end to end.

There is no market data source for any of this. Yahoo covers equities, and it
has no coupon schedules, no mortgage factors and no accrued interest, so a
bond portfolio has to be built rather than fetched. Every series here is
deterministic - seeded, no randomness that moves between runs - so a test can
assert on exact numbers and a reviewer can work them out by hand.

Nineteen instruments over one month, chosen to cover every path through
`functions_fixed_income`:

====================  ===  ==========================================
kind                    n  what it exercises
====================  ===  ==========================================
treasury                5  daily accrual, two coupon payments
zero coupon (BOT)       5  accretion with no coupon at all
callable                3  full call, partial call via factor, neither
mortgage                5  monthly factor step against a paydown
maturing                1  redemption mid-month, pulling to par
====================  ===  ==========================================

Prices are clean and quoted per unit of notional, so a bond the market shows
at 98.5% is 0.985 here and `quantity` carries the notional. Accrued, coupon
and paydown are likewise per unit of notional: cash is always the field times
the quantity. The engine applies no bond-specific price handling - it does not
look at the security type - so converting points to units is the price file's
job, and a bond left at 98.5 would be valued a hundred times over.
"""

import datetime as dt
from typing import Dict, List

import pandas as pd

from oport import fields

#: One month of business days. Fixed dates, so the fixture never drifts.
START = dt.date(2026, 11, 24)
END = dt.date(2026, 12, 23)

PORTFOLIO_NAME = "FixedIncomeDemo"
BASE_CCY = "USD"

#: EUR -> USD on each day of the window, so the FX path is exercised rather
#: than pinned at 1. A gentle drift, not noise.
EUR_USD = [1.080 + 0.0012 * i for i in range(40)]


def business_days(start: dt.date = START, end: dt.date = END) -> List[dt.date]:
    days, day = [], start
    while day <= end:
        if day.weekday() < 5:
            days.append(day)
        day += dt.timedelta(days=1)
    return days


class Bond:
    """One instrument's terms, from which a daily series is generated."""

    def __init__(
        self,
        ticker: str,
        isin: str,
        kind: str,
        notional: float,
        price: float,
        coupon_rate: float = 0.0,
        ccy: str = "USD",
        price_drift: float = 0.0002,
        coupon_dates: List[dt.date] = None,
        paydown_dates: List[dt.date] = None,
        paydown_size: float = 0.0,
        maturity: dt.date = None,
        call: dt.date = None,
        sector: str = "Government",
        industry: str = "Treasury",
    ):
        self.ticker = ticker
        self.isin = isin
        self.kind = kind
        self.notional = notional
        self.price = price
        self.coupon_rate = coupon_rate
        self.ccy = ccy
        self.price_drift = price_drift
        self.coupon_dates = coupon_dates or []
        self.paydown_dates = paydown_dates or []
        self.paydown_size = paydown_size
        self.maturity = maturity
        self.call = call
        self.sector = sector
        self.industry = industry

    def frame(self, days: List[dt.date]) -> pd.DataFrame:
        rows = []
        accrued = self.coupon_rate / 365.0 * 30  # a month into the period
        factor = 1.0
        price = self.price

        for i, day in enumerate(days):
            # A shallow deterministic wave, so prices move without drifting
            # anywhere in particular over the month.
            price = self.price + self.price_drift * ((i % 7) - 3)

            coupon = 0.0
            paydown = 0.0

            accrued += self.coupon_rate / 365.0
            if day in self.coupon_dates:
                # The coupon releases everything accrued in the period.
                coupon = accrued
                accrued = 0.0

            if day in self.paydown_dates and factor > 0:
                paydown = min(self.paydown_size, factor)
                factor = round(factor - paydown, 10)

            rows.append(
                {
                    fields.FIELD_DATE: day,
                    fields.FIELD_TICKER: self.ticker,
                    fields.FIELD_ISIN: self.isin,
                    fields.FIELD_CCY: self.ccy,
                    fields.FIELD_SECURITY_TYPE: "Bond",
                    fields.FIELD_EVAL_QUANTITY: self.notional,
                    fields.FIELD_CLOSE: round(price, 6),
                    fields.FIELD_FX_RATES: 1.0
                    if self.ccy == BASE_CCY
                    else round(EUR_USD[i], 6),
                    fields.FIELD_DIVIDENDS: 0.0,
                    fields.FIELD_STOCK_SPLIT: 1.0,
                    fields.FIELD_ACCRUED_INTEREST: round(accrued, 10),
                    fields.FIELD_COUPON: round(coupon, 10),
                    fields.FIELD_MTGE_FACTOR: factor,
                    fields.FIELD_MTGE_PAYDOWN: round(paydown, 10),
                    fields.FIELD_MATURITY_DATE: self.maturity.isoformat()
                    if self.maturity
                    else "",
                    fields.FIELD_CALL_DATE: self.call.isoformat() if self.call else "",
                    "sector": self.sector,
                    "industry": self.industry,
                    "country": "United States" if self.ccy == "USD" else "Italy",
                    "market": "govt_market",
                }
            )
        return pd.DataFrame(rows)


def _d(day: int, month: int = 12) -> dt.date:
    return dt.date(2026, month, day)


def instruments() -> List[Bond]:
    """The nineteen. Coupon and paydown dates are inside the window on
    purpose - a schedule that never fires tests nothing."""
    bonds: List[Bond] = []

    # --- 5 treasuries. Two pay a coupon inside the window. ---------------
    treasury_terms = [
        ("UST_2029", 0.0325, 0.9940, _d(4)),
        ("UST_2031", 0.0350, 0.9875, _d(15)),
        ("UST_2033", 0.0375, 0.9810, None),
        ("UST_2035", 0.0400, 0.9755, None),
        ("UST_2045", 0.0450, 0.9620, None),
    ]
    for n, (ticker, rate, px, coupon_day) in enumerate(treasury_terms):
        bonds.append(
            Bond(
                ticker=ticker,
                isin=f"US91282C{n:04d}",
                kind="treasury",
                notional=1_000_000.0 + n * 250_000,
                price=px,
                coupon_rate=rate,
                coupon_dates=[coupon_day] if coupon_day else [],
                sector="Government",
                industry="Treasury",
            )
        )

    # --- 5 zero coupon bills. No coupon ever; the discount is the return.
    #     Priced at the discount, with the accretion carried as accrued.
    for n in range(5):
        bonds.append(
            Bond(
                ticker=f"BOT_{n + 3:02d}27",
                isin=f"IT000512{n:04d}",
                kind="zero",
                notional=2_000_000.0,
                price=0.9820 + n * 0.0025,
                coupon_rate=0.0280,  # accretes as accrued, never paid
                ccy="EUR",
                price_drift=0.0001,
                sector="Government",
                industry="Bill",
            )
        )

    # --- 3 callables: one called away, one partially, one left alone. ----
    bonds.append(
        Bond(
            ticker="CALL_A",
            isin="US06051G0001",
            kind="callable",
            notional=750_000.0,
            price=0.9950,
            coupon_rate=0.0500,
            call=_d(11),
            sector="Corporate",
            industry="Callable",
        )
    )
    bonds.append(
        Bond(
            ticker="CALL_B",
            isin="US06051G0002",
            kind="callable",
            notional=900_000.0,
            price=0.9780,
            coupon_rate=0.0475,
            paydown_dates=[_d(9)],
            paydown_size=0.40,  # a partial call, expressed as factor + paydown
            sector="Corporate",
            industry="Callable",
        )
    )
    bonds.append(
        Bond(
            ticker="CALL_C",
            isin="US06051G0003",
            kind="callable",
            notional=600_000.0,
            price=1.0120,
            coupon_rate=0.0525,
            coupon_dates=[_d(18)],
            sector="Corporate",
            industry="Callable",
        )
    )

    # --- 5 mortgages amortising on the 15th, coupon on the same day. -----
    for n in range(5):
        bonds.append(
            Bond(
                ticker=f"MBS_{chr(ord('A') + n)}",
                isin=f"US3128M{n:05d}",
                kind="mortgage",
                notional=1_500_000.0,
                price=0.9890 + n * 0.0015,
                coupon_rate=0.0550,
                coupon_dates=[_d(15)],
                paydown_dates=[_d(15)],
                paydown_size=0.02 + n * 0.005,
                sector="Agency",
                industry="Mortgage",
            )
        )

    # --- 1 bond maturing mid-month, pulling to par as it goes. -----------
    bonds.append(
        Bond(
            ticker="UST_MAT_DEC26",
            isin="US91282CMAT0",
            kind="maturing",
            notional=1_200_000.0,
            price=0.9995,
            coupon_rate=0.0300,
            price_drift=0.00002,
            maturity=_d(10),
            sector="Government",
            industry="Treasury",
        )
    )

    return bonds


def build() -> Dict[str, pd.DataFrame]:
    """The whole portfolio, one daily frame per instrument."""
    days = business_days()
    return {bond.ticker: bond.frame(days) for bond in instruments()}


# ---------------------------------------------------------------------------
# A fixed income index, to benchmark the portfolio against.
# ---------------------------------------------------------------------------
#
# An index lives in one object rather than one per holding - that is how the
# service tells the two apart - so this builds a single frame with every
# constituent's daily rows stacked, and carries the Market Cap / Weight
# columns a real index build produces.
#
# Deliberately free of redemptions. A benchmark that amortises underneath you
# makes every attribution harder to read, and the portfolio fixture already
# covers maturity, calls and paydowns. What the index does carry is coupons,
# staggered across the month so income is never zero.

INDEX_NAME = "FixedIncomeIndexDemo"

#: Corporate issuers get a spread over the treasury curve: lower prices for
#: the same coupon, and more of it.
CORPORATE_INDUSTRIES = [
    "Financials",
    "Industrials",
    "Utilities",
    "Energy",
    "Communications",
]


def index_instruments() -> List[Bond]:
    """Fifty governments and fifty corporates over the same month."""
    bonds: List[Bond] = []
    days = business_days()
    # Coupons land on the 2nd, 7th, 10th, 15th, 18th and 22nd, spread across
    # the constituents so the index earns income on most days.
    coupon_calendar = [_d(2), _d(7), _d(10), _d(15), _d(18), _d(22)]

    for n in range(50):
        # Treasuries: a curve from short and near par to long and discounted.
        tenor = n % 10
        bonds.append(
            Bond(
                ticker=f"GOVT_{n + 1:03d}",
                isin=f"US912810{n:04d}",
                kind="index_treasury",
                notional=5_000_000.0 + (n % 5) * 1_000_000,
                price=0.9980 - tenor * 0.0045,
                coupon_rate=0.0250 + tenor * 0.0020,
                price_drift=0.00015 + tenor * 0.00002,
                coupon_dates=[coupon_calendar[n % len(coupon_calendar)]]
                if n % 3 == 0
                else [],
                sector="Government",
                industry="Treasury",
            )
        )

    for n in range(50):
        tenor = n % 10
        bonds.append(
            Bond(
                ticker=f"CORP_{n + 1:03d}",
                isin=f"US38141G{n:04d}",
                kind="index_corporate",
                notional=2_000_000.0 + (n % 7) * 500_000,
                # A credit spread: cheaper than the government curve, paying
                # more, and moving a little harder day to day.
                price=0.9720 - tenor * 0.0060,
                coupon_rate=0.0420 + tenor * 0.0035,
                price_drift=0.00035 + tenor * 0.00004,
                coupon_dates=[coupon_calendar[(n + 2) % len(coupon_calendar)]]
                if n % 2 == 0
                else [],
                ccy="USD" if n % 4 else "EUR",
                sector="Corporate",
                industry=CORPORATE_INDUSTRIES[n % len(CORPORATE_INDUSTRIES)],
            )
        )

    assert len(bonds) == 100, len(bonds)
    assert len(days) > 0
    return bonds


def build_index() -> pd.DataFrame:
    """Every constituent stacked into the single frame an index is stored as."""
    days = business_days()
    frames = [bond.frame(days) for bond in index_instruments()]
    index = pd.concat(frames, ignore_index=True)

    # Market value of each constituent, and its share of the index on the day.
    # Dirty, because that is what the engine values a bond at.
    value = index[fields.FIELD_EVAL_QUANTITY] * (
        index[fields.FIELD_MTGE_FACTOR] * index[fields.FIELD_CLOSE]
        + index[fields.FIELD_ACCRUED_INTEREST]
    )
    index["Market Cap"] = value.round(2)
    totals = index.groupby(fields.FIELD_DATE)["Market Cap"].transform("sum")
    index["Total Market Cap"] = totals.round(2)
    index["Weight"] = (index["Market Cap"] / totals * 100).round(10)

    return index.sort_values(
        [fields.FIELD_DATE, fields.FIELD_TICKER]
    ).reset_index(drop=True)
