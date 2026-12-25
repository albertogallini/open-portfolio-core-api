"""Fixed income terms for the daily performance engine.

Four optional per-day columns - accrued interest, coupon, mortgage factor and
paydown - plus two scalar dates, maturity and call. Nothing here is required:
an instrument that carries only a price gets factor 1 and zeroes, and the
engine's arithmetic collapses back to exactly what it did before. That is why
equities are untouched by any of this.

Conventions, which the rest of the engine relies on:

* **Prices are clean.** The accrued is a separate column and the engine adds
  it back when it values the position, so the stored market value is dirty.
* **Everything is per unit of the original notional.** Cash is always
  `field x quantity`. The amortisation is already inside the coupon, accrued
  and paydown numbers, so the factor must never be applied to them twice; the
  factor multiplies the price alone.
* **Prices are in units, not points.** The market quotes a bond at 101%; the
  price file stores 1.01, and `quantity` carries the notional. Nothing here
  looks at the security type to decide how to read a price, so a bond left in
  points would be valued a hundred times over. The conversion belongs to
  whoever writes the price file.
* **Accrued is never lost, only paid or redeemed.** Whenever accrued drops to
  zero the cash has to appear somewhere, or a bond's whole carry would be
  silently reclassified as a price gain on the day it resets.
"""

import numpy as np
import pandas as pd

from oport import error_collector, fields

#: Reported against this name so the warnings are attributable in the UI.
OPERATION = "FIXED INCOME"

#: A factor move smaller than this is noise, not an amortisation.
FACTOR_EPSILON = 1e-9

#: Below this, accrued counts as having reset to zero.
ACCRUED_ZERO_EPSILON = 1e-12


def has_fixed_income_data(p: pd.DataFrame) -> bool:
    """Whether this instrument carries any fixed income column at all."""
    return any(
        column in p.columns
        for column in fields.FIXED_INCOME_INPUT_FIELDS + fields.FIXED_INCOME_TERM_FIELDS
    )


def _scalar_date(p: pd.DataFrame, column: str):
    """Read a per-instrument date carried as a repeated column.

    The daily frame has no place for scalars, so maturity and call travel the
    way isin and ccy already do: the same value on every row. Only the first
    non-null is read, and anything unparseable is ignored rather than raised -
    a malformed date must not take a portfolio down.
    """
    if column not in p.columns:
        return None
    values = p[column].dropna()
    # A column of repeated scalars carries "" for "no date", not a null, so
    # blanks have to be dropped explicitly or they parse to NaT and poison
    # the comparison that picks the earlier of maturity and call.
    values = values[values.astype(str).str.strip() != ""]
    if values.empty:
        return None
    try:
        parsed = pd.to_datetime(values.iloc[0])
    except (ValueError, TypeError):
        return None
    if pd.isna(parsed):
        return None
    return parsed.date()


def prepare(p: pd.DataFrame, ticker: str = "") -> None:
    """Fill in the optional columns and apply the terminal events, in place.

    Runs once per instrument before the daily loop, so the loop can read the
    four columns unconditionally and stay readable.
    """
    for column, default in fields.FIXED_INCOME_DEFAULTS.items():
        if column in p.columns:
            p[column] = pd.to_numeric(p[column], errors="coerce")
        else:
            p[column] = default

    # The factor is a running state, so it holds until it is next published;
    # the other three are per-day events and absence means nothing happened.
    p[fields.FIELD_MTGE_FACTOR] = p[fields.FIELD_MTGE_FACTOR].ffill().fillna(
        fields.FIXED_INCOME_DEFAULTS[fields.FIELD_MTGE_FACTOR]
    )
    p[fields.FIELD_ACCRUED_INTEREST] = p[fields.FIELD_ACCRUED_INTEREST].fillna(0.0)
    p[fields.FIELD_COUPON] = p[fields.FIELD_COUPON].fillna(0.0)
    p[fields.FIELD_MTGE_PAYDOWN] = p[fields.FIELD_MTGE_PAYDOWN].fillna(0.0)

    # Order matters. The terminal event is part of the instrument's terms, so
    # it is applied before anything is judged - a bill redeeming at maturity
    # is not a data error. Validation then runs on what is left, and only
    # afterwards does the inference repair it: reversing the last two would
    # mean the repair silently swallowed the thing we wanted reported.
    _apply_terminal_event(p)
    validate(p, ticker)
    _infer_coupon_on_reset(p)


def _apply_terminal_event(p: pd.DataFrame) -> None:
    """Close the position on maturity or call, if the data has not already.

    A redemption is a factor going to zero against a full paydown. When the
    date is given but the rows are not, the engine writes them rather than
    making every caller spell out something the date already implies. When
    the rows are there it leaves them alone, so an explicit schedule is never
    double counted.
    """
    maturity = _scalar_date(p, fields.FIELD_MATURITY_DATE)
    call = _scalar_date(p, fields.FIELD_CALL_DATE)

    terminal = [d for d in (maturity, call) if d is not None]
    if not terminal:
        return

    # A bond called before it matures ends on the earlier of the two.
    terminal_date = min(terminal)

    dates = pd.to_datetime(p[fields.FIELD_DATE]).dt.date
    on_or_after = dates >= terminal_date
    if not on_or_after.any():
        return  # the window ends before the bond does

    first = p.index[on_or_after][0]
    position = p.index.get_loc(first)
    outstanding = (
        p.at[p.index[position - 1], fields.FIELD_MTGE_FACTOR] if position > 0 else 1.0
    )

    already_redeemed = (
        abs(p.at[first, fields.FIELD_MTGE_FACTOR]) <= FACTOR_EPSILON
        and p.at[first, fields.FIELD_MTGE_PAYDOWN] > 0
    )
    if not already_redeemed:
        # Redeem the principal at its final clean price, not flatly at par.
        #
        # The two are the same thing for a coupon bond, which pulls to par by
        # maturity, and the difference is the whole point for a zero coupon
        # bill: its clean price stays at the discount and the accretion lives
        # in the accrued. Redeeming a BOT at par *and* paying its accrued
        # hands over 1.02 for something worth 1.00. Taking the clean price
        # pays 0.98 of principal and 0.02 of income, which is exactly par and
        # puts the discount where it belongs.
        redemption_price = p.at[first, fields.FIELD_CLOSE]
        if pd.isna(redemption_price) or redemption_price <= 0:
            redemption_price = 1.0  # unquoted at the end; assume par
        p.at[first, fields.FIELD_MTGE_PAYDOWN] = (
            p.at[first, fields.FIELD_MTGE_PAYDOWN] or 0.0
        ) + float(outstanding) * float(redemption_price)
        p.loc[p.index[on_or_after], fields.FIELD_MTGE_FACTOR] = 0.0

    # The accrued standing on the last day is paid, not cancelled. Zeroing it
    # without paying it would throw away the final day's accretion, and on a
    # zero coupon bond - where the accrued is the whole return - it would hand
    # the entire discount to the price component on the day it redeems.
    # An explicit final coupon wins: at maturity the two are the same money,
    # so paying both would count it twice.
    terminal_accrued = p.at[first, fields.FIELD_ACCRUED_INTEREST]
    if (
        abs(p.at[first, fields.FIELD_COUPON]) <= ACCRUED_ZERO_EPSILON
        and terminal_accrued > ACCRUED_ZERO_EPSILON
    ):
        p.at[first, fields.FIELD_COUPON] = float(terminal_accrued)

    # Nothing accrues on a bond that no longer exists.
    p.loc[p.index[on_or_after], fields.FIELD_ACCRUED_INTEREST] = 0.0


def _infer_coupon_on_reset(p: pd.DataFrame) -> None:
    """Recognise accrued that resets with no coupon against it.

    This is the zero-coupon case: a BOT accretes for a year and then, on the
    day it matures, its accrued goes to zero. Left alone the whole accretion
    would land in the price component on that one day, which is precisely
    backwards - the discount *is* the income. Treating the released accrued as
    the coupon keeps it where it belongs. An explicit coupon always wins.
    """
    accrued = p[fields.FIELD_ACCRUED_INTEREST].to_numpy(dtype=float)
    coupon = p[fields.FIELD_COUPON].to_numpy(dtype=float)
    if len(accrued) < 2:
        return

    reset = (
        (np.abs(accrued[1:]) <= ACCRUED_ZERO_EPSILON)
        & (accrued[:-1] > ACCRUED_ZERO_EPSILON)
        & (np.abs(coupon[1:]) <= ACCRUED_ZERO_EPSILON)
    )
    if not reset.any():
        return

    coupon[1:][reset] = accrued[:-1][reset]
    p[fields.FIELD_COUPON] = coupon


def validate(p: pd.DataFrame, ticker: str = "") -> None:
    """Report data that cannot be reconciled, without failing the run.

    Both checks are about cash that should exist and does not. They are
    recorded on the error collector, which the service renders as a non-fatal
    warning beside the results: the numbers are still produced, but the gap is
    visible rather than buried.
    """
    collector = error_collector.get_collector()
    name = ticker or _first(p, fields.FIELD_TICKER) or "instrument"
    dates = list(p[fields.FIELD_DATE])

    accrued = p[fields.FIELD_ACCRUED_INTEREST].to_numpy(dtype=float)
    coupon = p[fields.FIELD_COUPON].to_numpy(dtype=float)
    factor = p[fields.FIELD_MTGE_FACTOR].to_numpy(dtype=float)
    paydown = p[fields.FIELD_MTGE_PAYDOWN].to_numpy(dtype=float)

    # Accrued vanishing with nothing paid against it: income destroyed.
    unexplained = [
        dates[i + 1]
        for i in range(len(accrued) - 1)
        if abs(accrued[i + 1]) <= ACCRUED_ZERO_EPSILON
        and accrued[i] > ACCRUED_ZERO_EPSILON
        and abs(coupon[i + 1]) <= ACCRUED_ZERO_EPSILON
    ]
    if unexplained:
        collector.record_error(
            operation_name=OPERATION,
            error_details=(
                f"{name}: accrued interest drops to zero on "
                f"{_dates(unexplained)} with no coupon recorded. The accrued "
                "has been treated as paid so the income is not lost, but the "
                "input is missing a coupon on that date."
            ),
        )

    # A factor move is principal being repaid; the cash has to show up.
    silent = [
        dates[i + 1]
        for i in range(len(factor) - 1)
        if abs(factor[i] - factor[i + 1]) > FACTOR_EPSILON
        and abs(paydown[i + 1]) <= FACTOR_EPSILON
    ]
    if silent:
        collector.record_error(
            operation_name=OPERATION,
            error_details=(
                f"{name}: the mortgage factor moves on {_dates(silent)} with "
                "no paydown recorded. The principal repaid will be read as a "
                "price loss until the paydown is supplied."
            ),
        )


def _first(p: pd.DataFrame, column: str):
    if column not in p.columns or p[column].dropna().empty:
        return None
    return p[column].dropna().iloc[0]


def _dates(values, limit: int = 3) -> str:
    shown = ", ".join(str(v)[:10] for v in values[:limit])
    return shown if len(values) <= limit else f"{shown} (+{len(values) - limit} more)"
