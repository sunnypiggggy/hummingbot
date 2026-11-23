from stocks_runtime.live_buy_catalog import eligible_live_buy_additions


def test_live_additions_include_only_named_equities_with_a_buy_direction():
    names = ("NVDA", "MU", "AMD", "MSFT", "GOOGL", "AVGO", "META", "SNDK", "ANT")
    rows = [
        {"symbol": symbol, "tradability": "BUY_SELL", "overnightSupported": symbol != "SNDK"}
        for symbol in (*names, "SKHY", "AAPL")
    ]
    assert eligible_live_buy_additions(rows, now_ms=1000) == set(names)


def test_live_additions_require_unambiguous_current_evidence():
    rows = [
        {"symbol": "NVDA", "tradability": "BUY_SELL", "tradingStatus": "HALTED"},
        {"symbol": "MU", "tradability": "SELL"},
        {"symbol": "AMD", "tradability": "BUY", "listingTime": 1001},
        {"symbol": "MSFT", "tradability": "BUY", "delistingTime": 1000},
        {"symbol": "GOOGL", "tradability": "BUY", "tokenized": True},
        {"symbol": "AVGO", "tradability": "BUY"},
        {"symbol": "AVGO", "tradability": "SELL"},
        {"symbol": "META"},
        {"symbol": "ANT", "tradability": "BUY", "listingTime": 1000},
    ]
    assert eligible_live_buy_additions(rows, now_ms=1000) == {"ANT"}
    assert eligible_live_buy_additions([], now_ms=1000) == set()
