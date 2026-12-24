"""Correlation of constituent returns, as a map and as a history.

Two views of the same thing:

  * the map - one correlation matrix over a window, which is the point-in-time
    picture of how the constituents moved together;
  * the history - the average pairwise correlation through a rolling window,
    which is how that picture changed.

Both read the returns the performance engine already produces, per constituent
or per bucket, so nothing here recomputes a return.
"""

import datetime
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from oport import fields

#: What a correlation is computed on by default. `return_hlds` is the return of
#: the positions held, which is the constituent's own behaviour - `return`
#: folds in the effect of trading during the period, which is a property of the
#: portfolio's activity rather than of the instrument.
DEFAULT_RETURN_FIELD = "return_hlds"

#: Fewer overlapping observations than this and a pair's correlation is noise.
DEFAULT_MIN_OBSERVATIONS = 5


def _bucket_label(key) -> str:
    """`('Technology',)` -> `Technology`, `('US', 'Tech')` -> `US | Tech`."""
    if isinstance(key, tuple):
        return " | ".join(str(part) for part in key if part is not None)
    return str(key)


def returns_matrix(
    holdings: pd.DataFrame,
    buckets: Optional[dict] = None,
    return_field: str = DEFAULT_RETURN_FIELD,
) -> pd.DataFrame:
    """A date x name matrix of returns, per bucket when bucketed.

    `buckets` is the third value `functions_aggregation.aggregate` returns: a
    mapping of classification key to that bucket's aggregated series. When it
    is given the correlation is between buckets; otherwise between the
    individual constituents in `holdings`.
    """
    if buckets:
        series = {}
        for key, bucket in buckets.items():
            if return_field not in bucket or fields.FIELD_DATE not in bucket:
                continue
            frame = pd.Series(
                list(bucket[return_field]),
                index=pd.to_datetime(list(bucket[fields.FIELD_DATE])),
            )
            series[_bucket_label(key)] = frame[~frame.index.duplicated(keep="last")]
        if not series:
            return pd.DataFrame()
        return pd.DataFrame(series).sort_index()

    if holdings is None or holdings.empty:
        return pd.DataFrame()
    for column in (fields.FIELD_DATE, "ticker", return_field):
        if column not in holdings.columns:
            raise ValueError(
                f"Expected '{column}' in the holdings data to correlate returns."
            )

    frame = holdings[[fields.FIELD_DATE, "ticker", return_field]].copy()
    frame[fields.FIELD_DATE] = pd.to_datetime(frame[fields.FIELD_DATE])
    # A position can appear more than once a day (several lots of one ticker);
    # the return is the same on each, so take one rather than summing them.
    matrix = frame.pivot_table(
        index=fields.FIELD_DATE, columns="ticker", values=return_field, aggfunc="mean"
    )
    return matrix.sort_index()


def _cluster_order(correlation: pd.DataFrame) -> List[str]:
    """Order names so that things that move together sit together.

    A correlation map is unreadable in alphabetical order - the blocks that
    carry the meaning are scattered. Hierarchical clustering on 1 - rho puts
    them adjacent, which is what makes the familiar block structure appear.
    Falls back to the given order if scipy cannot link the matrix, which
    happens when it is tiny or contains non-finite values.
    """
    names = list(correlation.columns)
    if len(names) < 3:
        return names
    try:
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import squareform

        distance = 1.0 - correlation.to_numpy(dtype=float)
        np.fill_diagonal(distance, 0.0)
        if not np.isfinite(distance).all():
            return names
        # squareform wants an exactly symmetric matrix; floating point drift in
        # the pairwise computation is enough to trip its check.
        distance = (distance + distance.T) / 2.0
        np.fill_diagonal(distance, 0.0)
        distance = np.clip(distance, 0.0, 2.0)
        order = leaves_list(linkage(squareform(distance, checks=False), method="average"))
        return [names[i] for i in order]
    except Exception:
        return names


def correlation_matrix(
    returns: pd.DataFrame,
    method: str = "pearson",
    min_observations: int = DEFAULT_MIN_OBSERVATIONS,
    cluster: bool = True,
) -> pd.DataFrame:
    """The correlation map over the whole of `returns`.

    Columns with too little history to correlate are dropped rather than
    returned as a row of NaNs, which would read as "uncorrelated".
    """
    if returns is None or returns.empty:
        return pd.DataFrame()

    usable = returns.loc[:, returns.notna().sum() >= min_observations]
    if usable.shape[1] < 2:
        raise ValueError(
            "Fewer than two constituents have at least "
            f"{min_observations} returns in this window, so there is nothing "
            "to correlate."
        )

    correlation = usable.corr(method=method, min_periods=min_observations)
    if cluster:
        order = _cluster_order(correlation.fillna(0.0))
        correlation = correlation.loc[order, order]
    correlation.index.name = "name"
    return correlation


def correlation_history(
    returns: pd.DataFrame,
    window: int,
    method: str = "pearson",
    min_observations: int = DEFAULT_MIN_OBSERVATIONS,
) -> pd.DataFrame:
    """Average pairwise correlation through a rolling window.

    One number per date: the mean of the off-diagonal correlations computed on
    the trailing `window` observations. Reported with the range around it,
    because an average near zero means something different when the pairs are
    tightly clustered than when they span -1 to 1.
    """
    if returns is None or returns.empty:
        return pd.DataFrame()
    if window < 2:
        raise ValueError("The rolling window must cover at least two observations.")

    usable = returns.loc[:, returns.notna().sum() >= min_observations]
    if usable.shape[1] < 2:
        raise ValueError(
            "Fewer than two constituents have enough returns to correlate."
        )

    rows = []
    dates = usable.index
    for position in range(window - 1, len(dates)):
        slice_ = usable.iloc[position - window + 1 : position + 1]
        correlation = slice_.corr(method=method, min_periods=min_observations)
        values = correlation.to_numpy(dtype=float)
        off_diagonal = values[~np.eye(values.shape[0], dtype=bool)]
        off_diagonal = off_diagonal[np.isfinite(off_diagonal)]
        if off_diagonal.size == 0:
            continue
        rows.append(
            {
                fields.FIELD_DATE: dates[position],
                "avg_correlation": float(np.mean(off_diagonal)),
                "min_correlation": float(np.min(off_diagonal)),
                "max_correlation": float(np.max(off_diagonal)),
                "names": int(values.shape[0]),
                # Pairs, not entries: the matrix counts each twice.
                "pairs": int(off_diagonal.size // 2),
            }
        )

    history = pd.DataFrame(rows)
    if not history.empty:
        history[fields.FIELD_DATE] = pd.to_datetime(history[fields.FIELD_DATE]).dt.date
    return history
