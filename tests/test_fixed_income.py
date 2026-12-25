"""Fixed income terms in the daily performance engine.

The headline assertion is the decomposition identity:

    income + paydown + price == return_hlds - 1

for every instrument on every day. It is worth stating as a test rather than
arranging by construction, because the three components are computed from
their own PnL independently. If one of them is wrong the identity breaks,
which is the whole reason not to derive the third as a residual.
"""

import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import fixed_income_portfolio as fip  # noqa: E402
from oport import error_collector, fields  # noqa: E402
from oport.functions import functions_fixed_income  # noqa: E402
from oport.functions.functions_performance_daily import (  # noqa: E402
    performance_daily_single_position,
)

TOLERANCE = 1e-9


@pytest.fixture(scope="module")
def evaluated():
    """Every instrument run through the daily engine."""
    out = {}
    for ticker, frame in fip.build().items():
        error_collector.clear_collector()
        out[ticker] = performance_daily_single_position(frame.copy())
    return out


def _components(row):
    return (
        row[fields.FIELD_EVAL_INCOME_RETURN],
        row[fields.FIELD_EVAL_PAYDOWN_RETURN],
        row[fields.FIELD_EVAL_PRICE_RETURN],
    )


def test_the_portfolio_covers_every_shape_of_bond():
    kinds = [bond.kind for bond in fip.instruments()]
    assert kinds.count("treasury") == 5
    assert kinds.count("zero") == 5
    assert kinds.count("callable") == 3
    assert kinds.count("mortgage") == 5
    assert kinds.count("maturing") == 1


def test_the_three_components_sum_to_the_holdings_return(evaluated):
    """The identity, for all nineteen instruments on all twenty-two days."""
    worst = 0.0
    for ticker, frame in evaluated.items():
        total = (
            frame[fields.FIELD_EVAL_INCOME_RETURN]
            + frame[fields.FIELD_EVAL_PAYDOWN_RETURN]
            + frame[fields.FIELD_EVAL_PRICE_RETURN]
        )
        gap = (total - (frame[fields.FIELD_EVAL_RETURN_HLDS] - 1.0)).abs().max()
        worst = max(worst, gap)
        assert gap < TOLERANCE, f"{ticker} breaks the decomposition by {gap}"
    assert worst < TOLERANCE


def test_the_component_pnls_sum_to_the_holdings_pnl(evaluated):
    """Same identity one level down, in currency rather than return."""
    for ticker, frame in evaluated.items():
        for field_set in (
            (
                fields.FIELD_EVAL_INCOME_PNL,
                fields.FIELD_EVAL_PAYDOWN_PNL,
                fields.FIELD_EVAL_PRICE_PNL,
                fields.FIELD_EVAL_PNL,
            ),
            (
                fields.FIELD_EVAL_INCOME_PNL_LCL_CCY,
                fields.FIELD_EVAL_PAYDOWN_PNL_LCL_CCY,
                fields.FIELD_EVAL_PRICE_PNL_LCL_CCY,
                fields.FIELD_EVAL_PNL_LCL_CCY,
            ),
        ):
            income, paydown, price, total = field_set
            gap = (
                frame[income] + frame[paydown] + frame[price] - frame[total]
            ).abs().max()
            assert gap < 1e-6, f"{ticker}: {income} split misses by {gap}"


def test_an_equity_is_untouched_by_any_of_this():
    """The regression that matters: no bond columns, no behaviour change."""
    days = fip.business_days()[:5]
    equity = pd.DataFrame(
        {
            fields.FIELD_DATE: days,
            fields.FIELD_TICKER: ["AAPL"] * len(days),
            fields.FIELD_ISIN: ["US0378331005"] * len(days),
            fields.FIELD_CCY: ["USD"] * len(days),
            fields.FIELD_SECURITY_TYPE: ["Common Stock"] * len(days),
            fields.FIELD_EVAL_QUANTITY: [100.0] * len(days),
            fields.FIELD_CLOSE: [200.0, 202.0, 201.0, 205.0, 204.0],
            fields.FIELD_FX_RATES: [1.0] * len(days),
            fields.FIELD_DIVIDENDS: [0.0, 0.0, 1.5, 0.0, 0.0],
        }
    )
    error_collector.clear_collector()
    out = performance_daily_single_position(equity.copy())

    # Price carries the whole move, income only the dividend, paydown nothing.
    assert out[fields.FIELD_EVAL_PAYDOWN_RETURN].abs().max() == 0.0
    assert out.loc[2, fields.FIELD_EVAL_INCOME_PNL] == pytest.approx(150.0)
    assert out.loc[1, fields.FIELD_EVAL_PRICE_PNL] == pytest.approx(200.0)
    # And the factor stayed out of the way.
    assert (out[fields.FIELD_MTGE_FACTOR] == 1.0).all()


def test_a_paydown_at_par_is_neither_a_gain_nor_a_loss():
    frame = _two_day(price=1.0, factor_to=0.9, paydown=0.10)
    out = performance_daily_single_position(frame)
    assert out.loc[1, fields.FIELD_EVAL_PAYDOWN_PNL] == pytest.approx(0.0, abs=1e-6)


def test_a_paydown_below_par_books_the_pull_to_par():
    frame = _two_day(price=0.98, factor_to=0.9, paydown=0.10)
    out = performance_daily_single_position(frame)
    # 10% of 1m redeemed at par from 0.98 -> 2,000.
    assert out.loc[1, fields.FIELD_EVAL_PAYDOWN_PNL] == pytest.approx(2_000.0)


def test_a_paydown_above_par_books_a_loss():
    frame = _two_day(price=1.02, factor_to=0.9, paydown=0.10)
    out = performance_daily_single_position(frame)
    assert out.loc[1, fields.FIELD_EVAL_PAYDOWN_PNL] == pytest.approx(-2_000.0)


def test_a_coupon_day_earns_one_day_of_accrual_not_the_whole_coupon(evaluated):
    """The reason income is accrual-based rather than cash-based.

    On a cash basis the coupon would land as one lump and the accrued reset
    would show as an equal price loss. Neither number would mean anything.
    """
    frame = evaluated["UST_2031"]
    coupon_day = frame[frame[fields.FIELD_EVAL_COUPON_CASH] > 0]
    assert not coupon_day.empty, "the fixture should pay a coupon in the window"
    row = coupon_day.iloc[0]

    coupon_cash = row[fields.FIELD_EVAL_COUPON_CASH]
    income = row[fields.FIELD_EVAL_INCOME_PNL]
    # One day of carry, not six months of it.
    assert 0 < income < coupon_cash / 10
    # And the reset did not leak into price.
    assert abs(row[fields.FIELD_EVAL_PRICE_PNL]) < coupon_cash


def test_a_zero_coupon_bill_earns_its_discount_as_income(evaluated):
    """A BOT never pays a coupon, so all of its return is accretion."""
    frame = evaluated["BOT_0327"]
    income = frame[fields.FIELD_EVAL_INCOME_PNL].sum()
    paydown = frame[fields.FIELD_EVAL_PAYDOWN_PNL].sum()
    assert income > 0, "the accretion should be income"
    assert paydown == pytest.approx(0.0, abs=1e-6), "nothing was redeemed"


def test_a_maturing_bond_closes_out_with_a_full_paydown(evaluated):
    frame = evaluated["UST_MAT_DEC26"]
    maturity = dt.date(2026, 12, 10)

    after = frame[frame[fields.FIELD_DATE] >= maturity]
    assert (after[fields.FIELD_MTGE_FACTOR] == 0.0).all(), "factor must go to zero"
    assert after.iloc[0][fields.FIELD_EVAL_PAYDOWN_CASH] > 0, "principal returns"
    # Nothing is left to be worth anything once it has redeemed.
    assert after.iloc[1:][fields.FIELD_EVAL_MKTVALUE].abs().max() == pytest.approx(0.0)


def test_a_called_bond_closes_on_the_call_date(evaluated):
    frame = evaluated["CALL_A"]
    called = frame[frame[fields.FIELD_DATE] >= dt.date(2026, 12, 11)]
    assert (called[fields.FIELD_MTGE_FACTOR] == 0.0).all()
    assert called.iloc[0][fields.FIELD_EVAL_PAYDOWN_CASH] > 0


def test_a_partial_call_leaves_the_rest_outstanding(evaluated):
    frame = evaluated["CALL_B"]
    after = frame[frame[fields.FIELD_DATE] > dt.date(2026, 12, 9)]
    assert after[fields.FIELD_MTGE_FACTOR].iloc[0] == pytest.approx(0.60)
    assert after[fields.FIELD_EVAL_MKTVALUE].iloc[0] > 0, "60% still held"


def test_the_clean_portfolio_raises_no_warnings():
    """Well-formed data must be silent, or the warnings mean nothing."""
    for ticker, frame in fip.build().items():
        error_collector.clear_collector()
        performance_daily_single_position(frame.copy())
        collected = error_collector.get_collector().get_errors()
        assert collected is None, f"{ticker} warned on clean data: {collected}"


def test_accrued_vanishing_without_a_coupon_is_reported():
    frame = _two_day(price=0.99, factor_to=1.0, paydown=0.0)
    frame.loc[0, fields.FIELD_ACCRUED_INTEREST] = 0.02
    frame.loc[1, fields.FIELD_ACCRUED_INTEREST] = 0.0

    error_collector.clear_collector()
    out = performance_daily_single_position(frame)
    collected = error_collector.get_collector().get_errors()

    assert collected is not None
    assert "accrued interest drops to zero" in collected["errors"][0]["message"]
    # Warned, and repaired: the income is still recognised rather than lost.
    assert out.loc[1, fields.FIELD_EVAL_INCOME_PNL] == pytest.approx(0.0, abs=1e-6)
    assert out.loc[1, fields.FIELD_EVAL_PRICE_PNL] == pytest.approx(0.0, abs=1e-6)


def test_a_factor_move_without_a_paydown_is_reported():
    frame = _two_day(price=0.99, factor_to=0.8, paydown=0.0)

    error_collector.clear_collector()
    performance_daily_single_position(frame)
    collected = error_collector.get_collector().get_errors()

    assert collected is not None
    assert "mortgage factor moves" in collected["errors"][0]["message"]


def test_the_fields_are_all_optional():
    """Price and quantity only - the engine must not require anything else."""
    days = fip.business_days()[:3]
    bare = pd.DataFrame(
        {
            fields.FIELD_DATE: days,
            fields.FIELD_TICKER: ["BARE"] * 3,
            fields.FIELD_ISIN: ["XS0000000000"] * 3,
            fields.FIELD_CCY: ["USD"] * 3,
            fields.FIELD_SECURITY_TYPE: ["Bond"] * 3,
            fields.FIELD_EVAL_QUANTITY: [1_000_000.0] * 3,
            fields.FIELD_CLOSE: [0.98, 0.99, 0.985],
            fields.FIELD_FX_RATES: [1.0] * 3,
        }
    )
    error_collector.clear_collector()
    out = performance_daily_single_position(bare.copy())

    assert error_collector.get_collector().get_errors() is None
    assert (out[fields.FIELD_MTGE_FACTOR] == 1.0).all()
    assert out[fields.FIELD_EVAL_INCOME_RETURN].abs().max() == 0.0
    assert out.loc[1, fields.FIELD_EVAL_PRICE_PNL] == pytest.approx(10_000.0)


def test_has_fixed_income_data_detects_a_bond():
    assert functions_fixed_income.has_fixed_income_data(
        fip.build()["MBS_A"]
    )
    assert not functions_fixed_income.has_fixed_income_data(
        pd.DataFrame({fields.FIELD_CLOSE: [1.0]})
    )


def _two_day(price: float, factor_to: float, paydown: float) -> pd.DataFrame:
    """A minimal two-day bond, for the arithmetic checks."""
    days = [dt.date(2026, 12, 1), dt.date(2026, 12, 2)]
    return pd.DataFrame(
        {
            fields.FIELD_DATE: days,
            fields.FIELD_TICKER: ["TEST"] * 2,
            fields.FIELD_ISIN: ["XS0000000001"] * 2,
            fields.FIELD_CCY: ["USD"] * 2,
            fields.FIELD_SECURITY_TYPE: ["Bond"] * 2,
            fields.FIELD_EVAL_QUANTITY: [1_000_000.0] * 2,
            fields.FIELD_CLOSE: [price, price],
            fields.FIELD_FX_RATES: [1.0] * 2,
            fields.FIELD_ACCRUED_INTEREST: [0.0, 0.0],
            fields.FIELD_COUPON: [0.0, 0.0],
            fields.FIELD_MTGE_FACTOR: [1.0, factor_to],
            fields.FIELD_MTGE_PAYDOWN: [0.0, paydown],
        }
    )


# ---------------------------------------------------------------------------
# The index
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def index_frame():
    return fip.build_index()


def test_the_index_is_fifty_governments_and_fifty_corporates(index_frame):
    by_sector = index_frame.groupby("sector")[fields.FIELD_TICKER].nunique()
    assert by_sector["Government"] == 50
    assert by_sector["Corporate"] == 50
    assert index_frame[fields.FIELD_TICKER].nunique() == 100


def test_the_index_covers_the_same_window_as_the_portfolio(index_frame):
    days = set(index_frame[fields.FIELD_DATE])
    assert days == set(fip.business_days())


def test_the_index_weights_close_to_a_hundred_every_day(index_frame):
    """A weight column that does not sum to 100 makes every attribution wrong."""
    daily = index_frame.groupby(fields.FIELD_DATE)["Weight"].sum()
    assert daily.min() == pytest.approx(100.0, abs=1e-6)
    assert daily.max() == pytest.approx(100.0, abs=1e-6)


def test_corporates_carry_a_spread_over_the_government_curve(index_frame):
    """Not arithmetic - a sanity check that the fixture looks like a market."""
    govt = index_frame[index_frame["sector"] == "Government"]
    corp = index_frame[index_frame["sector"] == "Corporate"]
    assert corp[fields.FIELD_CLOSE].mean() < govt[fields.FIELD_CLOSE].mean()
    assert corp[fields.FIELD_COUPON].sum() > 0
    assert govt[fields.FIELD_COUPON].sum() > 0


def test_the_index_never_redeems(index_frame):
    """It is a benchmark. One that amortises underneath you is unreadable,
    and the portfolio fixture already covers the redemption paths."""
    assert (index_frame[fields.FIELD_MTGE_FACTOR] == 1.0).all()
    assert (index_frame[fields.FIELD_MTGE_PAYDOWN] == 0.0).all()


def test_every_index_constituent_decomposes(index_frame):
    """The identity again, across a hundred instruments this time."""
    worst = 0.0
    for ticker, frame in index_frame.groupby(fields.FIELD_TICKER):
        error_collector.clear_collector()
        out = performance_daily_single_position(
            frame.sort_values(fields.FIELD_DATE).reset_index(drop=True)
        )
        total = (
            out[fields.FIELD_EVAL_INCOME_RETURN]
            + out[fields.FIELD_EVAL_PAYDOWN_RETURN]
            + out[fields.FIELD_EVAL_PRICE_RETURN]
        )
        gap = (total - (out[fields.FIELD_EVAL_RETURN_HLDS] - 1.0)).abs().max()
        worst = max(worst, gap)
        assert gap < TOLERANCE, f"{ticker} breaks the decomposition by {gap}"
    assert worst < TOLERANCE


def test_the_index_is_clean_data(index_frame):
    for ticker, frame in index_frame.groupby(fields.FIELD_TICKER):
        error_collector.clear_collector()
        performance_daily_single_position(
            frame.sort_values(fields.FIELD_DATE).reset_index(drop=True)
        )
        collected = error_collector.get_collector().get_errors()
        assert collected is None, f"{ticker} warned: {collected}"
