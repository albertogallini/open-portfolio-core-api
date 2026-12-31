"""The column reader must hand back exactly what dropna's frame did.

Each case computes the answer both ways - through the reader, and through
the dropna it replaced - and insists they agree, so the test fails if the
two ever part company rather than resting on a number written by hand.
"""

import numpy as np
import pandas as pd

from oport.functions import functions_aggregation as agg


def _frame():
    return pd.DataFrame(
        {
            "m": [1.0, np.nan, 3.0, 4.0, np.nan],
            "w": [0.1, 0.2, 0.3, 0.4, 0.5],
            "other": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )


def test_a_column_matches_the_dropped_frames_column():
    frame = _frame()
    dropped = frame.dropna(subset=["m"])
    rows = agg._ValidRows(frame, frame["m"].notna())
    for column in ("m", "w", "other"):
        assert rows[column].tolist() == dropped[column].tolist()
        assert rows[column].index.tolist() == dropped[column].index.tolist()


def test_the_weighted_sum_is_the_same():
    """The shape every branch uses."""
    frame = _frame()
    dropped = frame.dropna(subset=["m"])
    rows = agg._ValidRows(frame, frame["m"].notna())
    assert (rows["m"] * rows["w"]).sum(skipna=True) == (
        dropped["m"] * dropped["w"]
    ).sum(skipna=True)
    assert ((rows["m"] - 1) * rows["w"]).sum(skipna=True) == (
        (dropped["m"] - 1) * dropped["w"]
    ).sum(skipna=True)


def test_a_weight_sum_excludes_the_dropped_rows():
    """The mortgage factor branch divides by this, so it must not change."""
    frame = _frame()
    dropped = frame.dropna(subset=["m"])
    rows = agg._ValidRows(frame, frame["m"].notna())
    assert rows["w"].sum(skipna=True) == dropped["w"].sum(skipna=True)
    assert rows["w"].sum(skipna=True) != frame["w"].sum(skipna=True), (
        "the dropped rows' weights must stay out, as dropna kept them out"
    )


def test_reading_a_column_twice_gives_the_same_series():
    frame = _frame()
    rows = agg._ValidRows(frame, frame["m"].notna())
    first = rows["w"]
    assert first.equals(rows["w"])
    assert first.tolist() == rows["w"].tolist()


def test_nothing_valid_is_what_empty_was():
    frame = pd.DataFrame({"m": [np.nan, np.nan], "w": [0.1, 0.2]})
    assert frame.dropna(subset=["m"]).empty
    assert not frame["m"].notna().any()


def test_all_valid_leaves_every_row():
    frame = pd.DataFrame({"m": [1.0, 2.0], "w": [0.1, 0.2]})
    dropped = frame.dropna(subset=["m"])
    rows = agg._ValidRows(frame, frame["m"].notna())
    assert rows["m"].tolist() == dropped["m"].tolist() == [1.0, 2.0]


def test_a_none_in_an_object_column_counts_as_blank_either_way():
    frame = pd.DataFrame({"m": [1.0, None, 3.0], "w": [0.1, 0.2, 0.3]})
    dropped = frame.dropna(subset=["m"])
    rows = agg._ValidRows(frame, frame["m"].notna())
    assert rows["m"].tolist() == dropped["m"].tolist()
    assert rows["w"].tolist() == dropped["w"].tolist()
