"""The denominator lookup must answer exactly what the scan it replaced did.

The scan read one scalar by masking every row of the frame, once per
denominator per metric per bucket per date. Replacing it is a pure lookup
substitution: every value here is checked against the original expression
rather than against a number written down by hand, so the test fails if the
two ever disagree, whatever the dates are spelled like.
"""

import numpy as np
import pandas as pd

from oport import fields
from oport.functions import functions_aggregation as agg


def _scan(frame, date, column):
    """The original expression, kept here as the thing to agree with."""
    return frame.loc[frame[fields.FIELD_DATE] == date, column].values[0]


def _frame(dates):
    return pd.DataFrame(
        {
            fields.FIELD_DATE: dates,
            agg.DENOM_TOTAL_RETURN_BASIS: [100.0, 200.0, 300.0],
            agg.DENOM_MARKET_VALUE_WEIGHTS_HLDS: [10.0, 20.0, 30.0],
        }
    )


def test_it_agrees_with_the_scan_on_string_dates():
    frame = _frame(["2024-01-02", "2024-01-03", "2024-01-04"])
    for date in frame[fields.FIELD_DATE]:
        got = agg._denominators_for(frame, date)
        assert got == (
            _scan(frame, date, agg.DENOM_TOTAL_RETURN_BASIS),
            _scan(frame, date, agg.DENOM_MARKET_VALUE_WEIGHTS_HLDS),
        )


def test_it_agrees_with_the_scan_on_timestamps():
    frame = _frame(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]))
    for date in frame[fields.FIELD_DATE]:
        got = agg._denominators_for(frame, date)
        assert got == (
            _scan(frame, date, agg.DENOM_TOTAL_RETURN_BASIS),
            _scan(frame, date, agg.DENOM_MARKET_VALUE_WEIGHTS_HLDS),
        )


def test_it_agrees_when_probed_with_a_numpy_datetime():
    """How the callers actually probe: snapshot[DATE].values[0].

    A dict keyed on timestamps would miss a numpy datetime for the same day.
    """
    frame = _frame(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]))
    probes = frame[fields.FIELD_DATE].values  # numpy datetime64, as callers pass
    for date in probes:
        got = agg._denominators_for(frame, date)
        assert got == (
            _scan(frame, date, agg.DENOM_TOTAL_RETURN_BASIS),
            _scan(frame, date, agg.DENOM_MARKET_VALUE_WEIGHTS_HLDS),
        ), f"disagreed on {date!r}"


def test_a_duplicated_date_keeps_the_first_match():
    """The scan took .values[0]; so must this."""
    frame = _frame(["2024-01-02", "2024-01-02", "2024-01-04"])
    got = agg._denominators_for(frame, "2024-01-02")
    assert got == (100.0, 10.0)
    assert got == (
        _scan(frame, "2024-01-02", agg.DENOM_TOTAL_RETURN_BASIS),
        _scan(frame, "2024-01-02", agg.DENOM_MARKET_VALUE_WEIGHTS_HLDS),
    )


def test_a_date_that_is_not_there_fails_as_it_did_before():
    frame = _frame(["2024-01-02", "2024-01-03", "2024-01-04"])
    try:
        agg._denominators_for(frame, "2025-06-01")
    except IndexError:
        pass  # what .values[0] on an empty selection raises
    else:
        raise AssertionError("a missing date should still fail")


def test_the_cache_does_not_outlive_its_frame():
    """Two frames must not share one lookup."""
    first = _frame(["2024-01-02", "2024-01-03", "2024-01-04"])
    second = _frame(["2024-01-02", "2024-01-03", "2024-01-04"])
    second[agg.DENOM_TOTAL_RETURN_BASIS] = [999.0, 888.0, 777.0]
    assert agg._denominators_for(first, "2024-01-02")[0] == 100.0
    assert agg._denominators_for(second, "2024-01-02")[0] == 999.0


def test_the_cache_returns_the_same_answer_every_time():
    frame = _frame(["2024-01-02", "2024-01-03", "2024-01-04"])
    first = agg._denominators_for(frame, "2024-01-03")
    for _ in range(5):
        assert agg._denominators_for(frame, "2024-01-03") == first
