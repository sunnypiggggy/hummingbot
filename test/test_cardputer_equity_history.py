"""Canonical Telegram equity in bounded Cardputer messages, without trading IO."""
import copy
import json
import sqlite3

import pytest

from cardputer_monitor.collector import ROBOTS, SnapshotCollector
from cardputer_monitor.history import (
    EQUITY_WINDOW_SECONDS, EquityHistoryCollector, HistoryCollector,
    bounded_equity_points, empty_equity_history,
)
from cardputer_monitor.mqtt_reporter import _encode_equity_history, encode_snapshot

NOW = 1794800000.25


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "telegram_outbox.sqlite"
    writer = sqlite3.connect(path)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("CREATE TABLE profit_snapshot (strategy TEXT,pair TEXT,observed_at REAL,"
                   "mtm_quote REAL,equity REAL,drawdown_pct REAL,payload_json TEXT,"
                   "PRIMARY KEY(strategy,pair,observed_at))")
    for bot, (strategy, pair, *_rest) in enumerate(ROBOTS):
        rows = []
        for index in range(10081):
            equity = 151 + bot * 37 + (index % 43) * .013 - index * .0005
            if index == 123:
                equity = 999.5 + bot
            if index == 432:
                equity = -77.25 - bot
            rows.append((strategy, pair, NOW - EQUITY_WINDOW_SECONDS - 10 + index * 60,
                         -9999 + index * .25, equity, .5, "{}"))
        writer.executemany("INSERT INTO profit_snapshot VALUES (?,?,?,?,?,?,?)", rows)
    writer.commit()
    yield path, writer
    writer.close()


def collect(database, **kwargs):
    return EquityHistoryCollector(database[0]).collect(now=NOW, **kwargs)


def raw_rows(database, strategy="grid", pair="BTC-FDUSD"):
    return database[1].execute("SELECT observed_at,equity FROM profit_snapshot "
                              "WHERE strategy=? AND pair=? AND observed_at>=? ORDER BY observed_at",
                              (strategy, pair, NOW - EQUITY_WINDOW_SECONDS)).fetchall()


def test_all_finite_points_are_exact_telegram_equity_rows_and_extrema_survive(database):
    result = collect(database)
    again = collect(database)
    assert result == again
    for strategy, pair, *_rest in ROBOTS:
        value = result[f"{strategy}:{pair}"]
        assert value["metric"] == "strategy_owned_equity_mtm"
        assert value["source_field"] == "profit_snapshot.equity"
        assert value["end_at"] - value["start_at"] == EQUITY_WINDOW_SECONDS
        assert value["quote_asset"] == pair.split("-")[-1]
        assert value["window_complete"] is True and value["equity_data_state"] == "FRESH"
        original = raw_rows(database, strategy, pair)
        points = [(row["ts"], row["value"]) for row in value["equity_points"]]
        assert len(points) <= 73 and len(points) > 60
        assert all(point in original for point in points)
        assert points[0] == original[0] and points[-1] == original[-1]
        assert min(v for _, v in points) == min(v for _, v in original)
        assert max(v for _, v in points) == max(v for _, v in original)
        assert value["equity_observed_at"] == original[-1][0]
    json.dumps(result, allow_nan=False)


def test_mtm_and_price_cannot_change_equity(database):
    first = collect(database)
    database[1].execute("UPDATE profit_snapshot SET mtm_quote=mtm_quote*1000000")
    database[1].commit()
    assert collect(database) == first


def test_missing_window_and_explicit_nulls_are_never_backfilled(database):
    writer = database[1]
    writer.execute("DELETE FROM profit_snapshot WHERE observed_at<?", (NOW - 86400,))
    writer.execute("UPDATE profit_snapshot SET equity=NULL WHERE observed_at=?", (NOW - 10 - 60,))
    writer.commit()
    for value in collect(database).values():
        assert value["window_complete"] is False
        assert value["equity_points"][0]["ts"] > NOW - 86400 - 1
        assert any(point["value"] is None for point in value["equity_points"])
        assert value["equity_points"][-1]["ts"] == NOW - 10


def test_outage_marker_is_expiry_only_and_never_connects_missing_interval(database):
    previous = NOW - 10 - 200 * 60
    resume = NOW - 10 - 100 * 60
    database[1].execute("DELETE FROM profit_snapshot WHERE observed_at>? AND observed_at<?", (previous, resume))
    database[1].commit()
    for value in collect(database).values():
        points = value["equity_points"]
        marker = next(i for i, row in enumerate(points) if row["value"] is None and row["ts"] == previous + 300)
        assert points[marker - 1]["ts"] == previous
        assert points[marker + 1]["ts"] == resume
        assert value["window_complete"] is False


@pytest.mark.parametrize("bad", [None, "NaN", "Infinity"])
def test_invalid_latest_valuation_does_not_refresh_old_equity(database, bad):
    database[1].execute("UPDATE profit_snapshot SET equity=? WHERE observed_at=?", (bad, NOW - 10))
    database[1].commit()
    for value in collect(database).values():
        assert value["equity_data_state"] == "UNAVAILABLE"
        assert value["equity_observed_at"] == NOW - 70
        assert value["equity_points"][-1] == {"ts": NOW - 10, "value": None}
        assert value["window_complete"] is False
    json.dumps(collect(database), allow_nan=False)


def test_stale_and_future_source_times_never_become_collection_timestamps(database):
    database[1].execute("DELETE FROM profit_snapshot WHERE observed_at>?", (NOW - 301,))
    database[1].commit()
    for value in collect(database).values():
        assert value["equity_data_state"] == "STALE"
        assert value["equity_observed_at"] == NOW - 310
        assert value["equity_points"][-1] == {"ts": NOW - 10, "value": None}
    database[1].execute("UPDATE profit_snapshot SET observed_at=? WHERE observed_at=?", (NOW + 1, NOW - 310))
    database[1].commit()
    assert all(value["equity_data_state"] == "UNAVAILABLE" for value in collect(database).values())


def test_current_reader_anchor_excludes_concurrent_newer_rows_and_detects_correction(database):
    old = raw_rows(database)[-1]
    database[1].execute("INSERT INTO profit_snapshot VALUES (?,?,?,?,?,?,?)", ("grid", "BTC-FDUSD", NOW - 1, 99999, 88888, 0, "{}"))
    database[1].commit()
    anchor = {"grid:BTC-FDUSD": {"observed_at": old[0], "equity": old[1]}}
    value = collect(database, anchors=anchor)["grid:BTC-FDUSD"]
    assert value["equity_points"][-1] == {"ts": old[0], "value": old[1]}
    assert value["equity_observed_at"] == old[0]
    anchor["grid:BTC-FDUSD"]["equity"] += .01
    values = collect(database, anchors=anchor)
    assert values["grid:BTC-FDUSD"]["equity_data_state"] == "UNAVAILABLE"
    assert values["grid:ETH-FDUSD"]["equity_data_state"] == "FRESH"


def test_all_bots_share_one_readonly_wal_snapshot(database, monkeypatch):
    connect = sqlite3.connect
    trace = []
    changed = False
    def ro(database_uri, **kwargs):
        assert database_uri.endswith("?mode=ro") and kwargs["uri"] is True
        connection = connect(database_uri, **kwargs)
        def query(sql):
            nonlocal changed
            trace.append(sql)
            if sql.startswith("SELECT") and len([q for q in trace if q.startswith("SELECT")]) == 2 and not changed:
                database[1].execute("UPDATE profit_snapshot SET equity=equity+5000")
                database[1].commit()
                changed = True
        connection.set_trace_callback(query)
        return connection
    baseline = collect(database)
    monkeypatch.setattr("cardputer_monitor.history.sqlite3.connect", ro)
    assert collect(database) == baseline
    assert changed and trace[0] == "BEGIN" and all(sql.startswith(("BEGIN", "SELECT")) for sql in trace)
    assert collect(database) != baseline


def test_too_many_gaps_returns_only_trustworthy_suffix_without_false_bridges():
    points = []
    for i in range(100):
        points.extend([{"ts": i * 600, "value": i}, {"ts": i * 600 + 300, "value": None}])
    points.append({"ts": 60000, "value": 0})
    result, partial = bounded_equity_points(points)
    assert partial and len(result) == 73 and result == points[-73:]
    assert result[-1] == {"ts": 60000, "value": 0}
    assert all(a["value"] is None or b["value"] is None for a, b in zip(result, result[1:]))


def test_missing_database_is_never_created(tmp_path):
    path = tmp_path / "missing.sqlite"
    result = EquityHistoryCollector(path).collect(now=NOW)
    assert not path.exists()
    assert all(value["equity_points"] == [] and value["equity_data_state"] == "UNAVAILABLE" for value in result.values())


def test_additive_snapshot_uses_current_reader_and_keeps_old_history(database):
    path, _ = database
    collector = SnapshotCollector(path.parent, history=HistoryCollector(path), equity_history=EquityHistoryCollector(path))
    snapshot = collector.collect(now=NOW)
    for robot in snapshot["robots"]:
        original = raw_rows(database, *robot["id"].split(":"))
        assert robot["equity"] == original[-1][1]
        assert robot["profit_observed_at"] == original[-1][0]
        assert robot["equity_history"]["equity_points"][-1] == {"ts": original[-1][0], "value": original[-1][1]}
        assert robot["history"]["end_at"] - robot["history"]["start_at"] == 43200
        assert len(robot["history"]["profit_points"]) == 73
    payload = encode_snapshot(snapshot)
    assert len(payload) <= 65536
    assert json.loads(payload)["robots"][0]["equity_history"]["metric"] == "strategy_owned_equity_mtm"


def test_optional_encoder_whitelists_nested_fields_and_degrades_only_invalid_series(database):
    snapshot = SnapshotCollector(database[0].parent, equity_history=EquityHistoryCollector(database[0])).collect(now=NOW)
    first = snapshot["robots"][0]
    first["equity_history"]["private"] = "must-not-publish"
    first["equity_history"]["equity_points"][0]["private"] = "must-not-publish"
    payload = encode_snapshot(snapshot)
    assert b"must-not-publish" not in payload
    for change in [{"quote_asset": "USDT"}, {"metric": "price"}, {"window_seconds": 43200},
                   {"window_complete": "yes"}, {"equity_data_state": []},
                   {"equity_points": [{"ts": NOW, "value": True}]}]:
        changed = copy.deepcopy(first["equity_history"])
        changed.update(change)
        with pytest.raises((ValueError, TypeError)):
            _encode_equity_history(changed, "grid", "BTC-FDUSD", NOW)
        first["equity_history"] = changed
        decoded = json.loads(encode_snapshot(snapshot))["robots"][0]
        assert decoded["equity"] == first["equity"]
        assert decoded["profit"] == first["profit"]
        assert decoded["equity_history"]["equity_data_state"] == "UNAVAILABLE"
    empty = empty_equity_history("grid", "BTC-FDUSD", NOW)
    assert _encode_equity_history(empty, "grid", "BTC-FDUSD", NOW) == empty


@pytest.mark.parametrize("spare", [4000, 100])
def test_new_series_cannot_make_an_in_limit_legacy_snapshot_unpublishable(database, spare):
    source = SnapshotCollector(database[0].parent, history=HistoryCollector(database[0]),
                               equity_history=EquityHistoryCollector(database[0])).collect(now=NOW)
    baseline = copy.deepcopy(source)
    for row in baseline["robots"]:
        row.pop("equity_history")
    # Exercise the encoder's real 64KiB boundary independently of how much
    # legitimate operational detail happens to occupy the legacy contract.
    padding = 65536 - spare - len(encode_snapshot(baseline))
    baseline["robots"][0]["blockers"].append("x" * (padding - 3))
    source["robots"][0]["blockers"] = baseline["robots"][0]["blockers"]
    assert 65536 - spare - 5 <= len(encode_snapshot(baseline)) < 65536
    encoded = encode_snapshot(source)
    assert len(encoded) <= 65536
    decoded = json.loads(encoded)
    for original, row in zip(baseline["robots"], decoded["robots"]):
        assert row["profit"] == original["profit"] and row["equity"] == original["equity"]
        assert row["history"] == json.loads(encode_snapshot(baseline))["robots"][baseline["robots"].index(original)]["history"]
        assert "equity_history" not in row or row["equity_history"]["equity_data_state"] == "UNAVAILABLE"
