from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo


NEW_YORK = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class MarketCalendarState:
    phase: str
    trading_date: str
    observed_at: datetime
    valid_until: datetime
    source: str = "XNYS"
    session_open: datetime | None = None
    session_close: datetime | None = None
    day_close: datetime | None = None


def xnys_market_state(now: datetime | None = None, *, session: str = "24H") -> MarketCalendarState:
    """Return the XNYS session phase including extended-hours boundaries.

    exchange_calendars owns holidays, DST and early closes.  The runtime image
    pins it explicitly so a missing calendar is an infrastructure condition,
    never a guessed weekday session.
    """
    import pandas as pd

    instant = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    local = instant.astimezone(NEW_YORK)
    # The evening session belongs to the following New York trading day.
    # Friday/holiday eves therefore do not open an overnight session.
    candidate = local.date() + timedelta(days=int(local.time() >= time(20)))
    calendar = _xnys_calendar(local.year)
    label = calendar.date_to_session(pd.Timestamp(candidate), direction="next")
    day = label.date()
    evening = datetime.combine(day - timedelta(days=1), time(20), NEW_YORK).astimezone(timezone.utc)
    pre_open = datetime.combine(day, time(4), NEW_YORK).astimezone(timezone.utc)
    market_open = calendar.session_open(label).to_pydatetime().astimezone(timezone.utc)
    market_close = calendar.session_close(label).to_pydatetime().astimezone(timezone.utc)
    post_close = datetime.combine(day, time(20), NEW_YORK).astimezone(timezone.utc)
    if instant < evening:
        phase, session_open, valid_until = "MARKET_CLOSED", evening, evening
    elif instant < pre_open:
        phase, session_open, valid_until = "OVERNIGHT", evening, pre_open
    elif instant < market_open:
        phase, session_open, valid_until = "PRE_MARKET", pre_open, market_open
    elif instant < market_close:
        phase, session_open, valid_until = "MARKET_OPEN", market_open, market_close
    else:
        phase, session_open, valid_until = "POST_MARKET", market_close, post_close
    if session == "RTH":
        if instant >= market_close:
            label = calendar.next_session(label)
            day = label.date()
            market_open = calendar.session_open(label).to_pydatetime().astimezone(timezone.utc)
            market_close = calendar.session_close(label).to_pydatetime().astimezone(timezone.utc)
        return MarketCalendarState(
            phase=phase, trading_date=day.isoformat(), observed_at=instant, valid_until=valid_until,
            session_open=market_open, session_close=market_close, day_close=market_close,
        )
    if session != "24H":
        raise ValueError("Unknown stock DAY session")
    return MarketCalendarState(
        phase=phase,
        trading_date=day.isoformat(),
        observed_at=instant,
        valid_until=valid_until,
        session_open=session_open,
        session_close=pre_open if phase == "MARKET_CLOSED" else valid_until,
        day_close=post_close,
    )


@lru_cache(maxsize=4)
def _xnys_calendar(year: int):
    from exchange_calendars.exchange_calendar_xnys import XNYSExchangeCalendar

    return XNYSExchangeCalendar(start=f"{year - 1}-01-01", end=f"{year + 1}-12-31")


def phases_conflict(binance_phase: str, xnys_phase: str) -> bool:
    closed = {"MARKET_CLOSED", "OVERNIGHT"}
    left, right = str(binance_phase).upper(), str(xnys_phase).upper()
    return left != right and not ({left, right} <= closed)


def persisted_market_state_is_current(
    *, trading_date: str | None, valid_until: datetime | None, local: MarketCalendarState
) -> bool:
    """Only reuse a persisted exchange phase inside the same New York date.

    Binance's calendar stream is transition-only.  Its last event can remain
    inside the nominal validity interval after a process restart, but it must
    never carry an earlier trading date into a new session.
    """
    return bool(
        str(trading_date or "") == local.trading_date
        and valid_until is not None
        and valid_until > local.observed_at
    )
