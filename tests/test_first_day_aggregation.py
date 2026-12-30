"""The portfolio's first day, when nothing was held at the open.

Every position opens on that day, so every position basis is nought and
there is nothing to weight the holdings return by. The total return has
always met this by counting such a basis as flat; the holdings return and
the income/paydown/price split used to return nothing instead, which left
the whole portfolio's first day unanswerable.
"""

import numpy as np
import pandas as pd

from oport import fields
from oport.functions import functions_aggregation as agg


def _first_day_snapshot():
    """Two positions bought today: basis nought, trades worth 1,000."""
    frame = pd.DataFrame(
        {
            fields.FIELD_DATE: ["2024-01-02", "2024-01-02"],
            fields.FIELD_EVAL_POSITION_BASIS: [0.0, 0.0],
            fields.FIELD_EVAL_TOTAL_RETURN_BASIS: [600.0, 400.0],
            fields.FIELD_EVAL_POSITION_BASIS_WEIGHTS: [0.0, 0.0],
            fields.FIELD_EVAL_TOTAL_RETURN_BASIS_WEIGHTS: [0.6, 0.4],
            fields.FIELD_EVAL_INCOME_RETURN: [0.0, 0.0],
            fields.FIELD_EVAL_PAYDOWN_RETURN: [0.0, 0.0],
            fields.FIELD_EVAL_PRICE_RETURN: [0.0, 0.0],
            fields.FIELD_EVAL_RETURN_HLDS: [1.0, 1.0],
            fields.FIELD_EVAL_TRANSACTION_RETURN: [1.05, 0.98],
        }
    )
    denominator = pd.DataFrame(
        {
            fields.FIELD_DATE: ["2024-01-02"],
            agg.DENOM_TOTAL_RETURN_BASIS: [1000.0],
            agg.DENOM_MARKET_VALUE_WEIGHTS_HLDS: [1000.0],
        }
    )
    return frame, denominator


def test_the_components_are_flat_not_absent_on_the_first_day():
    snapshot, denominator = _first_day_snapshot()
    for field in (
        fields.FIELD_EVAL_INCOME_RETURN,
        fields.FIELD_EVAL_PAYDOWN_RETURN,
        fields.FIELD_EVAL_PRICE_RETURN,
    ):
        value = agg.aggregate_metrics_on_single_period_snapshot(
            snapshot.copy(), field, denominator, bucket=True
        )
        assert value == 0.0, f"{field} came back {value}"
        assert not np.isnan(value)


def test_the_holdings_return_is_flat_not_absent_on_the_first_day():
    snapshot, denominator = _first_day_snapshot()
    value = agg.aggregate_metrics_on_single_period_snapshot(
        snapshot.copy(), fields.FIELD_EVAL_RETURN_HLDS, denominator, bucket=True
    )
    assert value == 1.0
    assert not np.isnan(value)


def test_the_identity_survives_the_first_day():
    """income + paydown + price == return_hlds - 1, flat being 0 against 1."""
    snapshot, denominator = _first_day_snapshot()
    parts = sum(
        agg.aggregate_metrics_on_single_period_snapshot(
            snapshot.copy(), field, denominator, bucket=True
        )
        for field in (
            fields.FIELD_EVAL_INCOME_RETURN,
            fields.FIELD_EVAL_PAYDOWN_RETURN,
            fields.FIELD_EVAL_PRICE_RETURN,
        )
    )
    holdings = agg.aggregate_metrics_on_single_period_snapshot(
        snapshot.copy(), fields.FIELD_EVAL_RETURN_HLDS, denominator, bucket=True
    )
    assert abs(parts - (holdings - 1)) < 1e-12


def test_a_day_with_a_real_basis_still_weights_by_it():
    """The flat reading applies only when there is no basis to weight by."""
    snapshot, denominator = _first_day_snapshot()
    snapshot[fields.FIELD_EVAL_POSITION_BASIS] = [600.0, 400.0]
    snapshot[fields.FIELD_EVAL_POSITION_BASIS_WEIGHTS] = [0.6, 0.4]
    snapshot[fields.FIELD_EVAL_PRICE_RETURN] = [2.0, -1.0]
    value = agg.aggregate_metrics_on_single_period_snapshot(
        snapshot.copy(), fields.FIELD_EVAL_PRICE_RETURN, denominator, bucket=True
    )
    assert abs(value - (2.0 * 0.6 + -1.0 * 0.4)) < 1e-12


def test_no_total_basis_at_all_is_still_unanswerable():
    """A day with no trades and no holdings has no return to report."""
    snapshot, denominator = _first_day_snapshot()
    denominator[agg.DENOM_TOTAL_RETURN_BASIS] = [0.0]
    value = agg.aggregate_metrics_on_single_period_snapshot(
        snapshot.copy(), fields.FIELD_EVAL_PRICE_RETURN, denominator, bucket=True
    )
    assert np.isnan(value)


def test_the_denominator_falls_back_to_the_days_trades():
    """The real first-day cause: a basis of nothing at the portfolio level.

    DENOM_TRB is the sum of the mark at the open, which is nothing on the
    first day. Every branch of the aggregation returns nan on a zero
    denominator, so the whole portfolio's first day was unanswerable even
    though each position had a basis of its own.
    """
    daily = pd.DataFrame(
        {
            "datedate": ["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"],
            fields.FIELD_EVAL_M2M_BOD: [0.0, 0.0, 600.0, 400.0],
            fields.FIELD_EVAL_TOTAL_RETURN_BASIS: [600.0, 400.0, 600.0, 400.0],
        }
    )
    groups = daily.groupby(["datedate"])
    opening = groups[fields.FIELD_EVAL_M2M_BOD].sum()
    traded = groups[fields.FIELD_EVAL_TOTAL_RETURN_BASIS].sum()
    denom = opening.where(opening != 0, traded).tolist()

    # The first day takes the trades; the second keeps its own opening mark.
    assert denom == [1000.0, 1000.0]
    assert denom[0] != 0.0, "a zero here sends every return to nan"
