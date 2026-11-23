from datetime import datetime, timezone
from unittest import TestCase

from stocks_runtime.market_calendar import (
    persisted_market_state_is_current,
    phases_conflict,
    xnys_market_state,
)


class XnysMarketCalendarTests(TestCase):
    def test_dst_regular_session(self):
        state = xnys_market_state(datetime(2026, 3, 9, 14, 0, tzinfo=timezone.utc))
        self.assertEqual("MARKET_OPEN", state.phase)

    def test_weekend_and_holiday_are_closed(self):
        self.assertEqual(
            "MARKET_CLOSED",
            xnys_market_state(datetime(2026, 8, 23, 15, 0, tzinfo=timezone.utc)).phase,
        )
        self.assertEqual(
            "MARKET_CLOSED",
            xnys_market_state(datetime(2026, 7, 3, 15, 0, tzinfo=timezone.utc)).phase,
        )

    def test_early_close_enters_post_market(self):
        state = xnys_market_state(datetime(2026, 11, 27, 18, 30, tzinfo=timezone.utc))
        self.assertEqual("POST_MARKET", state.phase)

    def test_regular_day_expires_at_early_close_and_new_orders_queue_for_next_open(self):
        before = xnys_market_state(datetime(2026, 11, 27, 17, 59, tzinfo=timezone.utc), session="RTH")
        after = xnys_market_state(datetime(2026, 11, 27, 18, 0, tzinfo=timezone.utc), session="RTH")
        self.assertEqual(datetime(2026, 11, 27, 18, tzinfo=timezone.utc), before.day_close)
        self.assertEqual("POST_MARKET", after.phase)
        self.assertEqual("2026-11-30", after.trading_date)
        self.assertEqual(datetime(2026, 11, 30, 14, 30, tzinfo=timezone.utc), after.session_open)

    def test_weekend_targets_next_session_and_overnight_keeps_same_trading_date_across_midnight(self):
        weekend = xnys_market_state(datetime(2026, 11, 21, 15, tzinfo=timezone.utc))
        evening = xnys_market_state(datetime(2026, 11, 23, 1, tzinfo=timezone.utc))
        morning = xnys_market_state(datetime(2026, 11, 23, 7, tzinfo=timezone.utc))
        self.assertEqual(("MARKET_CLOSED", "OVERNIGHT", "OVERNIGHT"), (weekend.phase, evening.phase, morning.phase))
        for state in (weekend, evening, morning):
            self.assertEqual("2026-11-23", state.trading_date)
            self.assertEqual(datetime(2026, 11, 23, 1, tzinfo=timezone.utc), state.session_open)
            self.assertEqual(datetime(2026, 11, 24, 1, tzinfo=timezone.utc), state.day_close)

    def test_holiday_eve_has_no_overnight_and_dst_uses_new_york_hours(self):
        thanksgiving = xnys_market_state(datetime(2026, 11, 26, 2, tzinfo=timezone.utc))
        self.assertEqual(("MARKET_CLOSED", "2026-11-27"), (thanksgiving.phase, thanksgiving.trading_date))
        after_dst = xnys_market_state(datetime(2026, 3, 9, 0, 1, tzinfo=timezone.utc))
        self.assertEqual(("OVERNIGHT", "2026-03-09"), (after_dst.phase, after_dst.trading_date))
        self.assertEqual(datetime(2026, 3, 9, 0, tzinfo=timezone.utc), after_dst.session_open)

    def test_overnight_and_closed_are_semantically_compatible(self):
        self.assertFalse(phases_conflict("OVERNIGHT", "MARKET_CLOSED"))
        self.assertTrue(phases_conflict("MARKET_OPEN", "PRE_MARKET"))

    def test_persisted_state_must_match_current_new_york_date(self):
        local = xnys_market_state(datetime(2026, 8, 25, 15, 0, tzinfo=timezone.utc))
        self.assertTrue(persisted_market_state_is_current(
            trading_date="2026-08-25", valid_until=local.valid_until, local=local,
        ))
        self.assertFalse(persisted_market_state_is_current(
            trading_date="2026-08-24", valid_until=local.valid_until, local=local,
        ))
