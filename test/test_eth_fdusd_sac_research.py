"""Financial and causal checks for the new 200 FDUSD research, without training."""
import numpy as np
import pandas as pd
import pytest

from sac_runtime.data import validate_frame, archive_jobs, START, END
from sac_runtime.research import FdusdSACEnv, FilteredLedger, SYMBOL
from sac_runtime.training import SPLITS, _crop
from scripts.single_pair_rl_env import SinglePairEnv


def dataset(end="2024-04-05T00:00:00Z"):
    index = pd.date_range(START, end, freq="h", inclusive="left")
    t = np.arange(len(index), dtype=float)
    close = 1800 + .01 * t + 20 * np.sin(t / 40)
    return {"assets": {SYMBOL: {"symbol": "ETH", "quote": "FDUSD"}}, **{
        "hourly_" + field: pd.DataFrame({SYMBOL: values}, index=index)
        for field, values in (("open", close), ("high", close+1), ("low", close-1),
                              ("close", close), ("volume", 100 + (t % 24)))}}


def test_fdusd_is_new_market_not_relabeled_usdt():
    data = dataset()
    env = FdusdSACEnv(data, "2024-02-21T00:00:00Z", "2024-03-01T00:00:00Z")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (13,) and env.action_space.shape == (1,)
    assert env.ledger.cash == 200 and env.SYMBOLS == (SYMBOL,)
    assert env.assets[SYMBOL]["symbol"] == "ETH"
    assert env.action_to_weights([1]).tolist() == [.95, .050000000000000044]
    with pytest.raises(ValueError, match="BTCUSDT or ETHUSDT"):
        SinglePairEnv(data, SYMBOL, env.start, env.end)


def test_future_truncation_and_feature_warmup():
    data = dataset()
    end = "2024-03-01T00:00:00Z"
    a = FdusdSACEnv(data, "2024-02-21T00:00:00Z", end)
    b = FdusdSACEnv(_crop(data, end), "2024-02-21T00:00:00Z", end)
    for day in pd.date_range(a.start, a.end, inclusive="left"):
        np.testing.assert_array_equal(a._features[day], b._features[day])
    assert a._feature_valid[pd.Timestamp("2024-02-20T00:00:00Z")] is np.False_ or not a._feature_valid[pd.Timestamp("2024-02-20T00:00:00Z")]
    assert a._feature_valid[a.start]
    with pytest.raises(ValueError, match="Incomplete|No eligible|no eligible|incomplete|features"):
        FdusdSACEnv(data, "2024-02-01T00:00:00Z", "2024-02-10T00:00:00Z")


def test_runtime_and_training_features_are_identical():
    from sac_runtime.model import daily_features
    data = dataset()
    env = FdusdSACEnv(data, "2024-02-21T00:00:00Z", "2024-03-01T00:00:00Z")
    obs, _ = env.reset(seed=0)
    hourly = pd.concat([data["hourly_"+field][SYMBOL].rename(field)
                       for field in ("open", "high", "low", "close", "volume")], axis=1)
    runtime = daily_features(hourly, env.current_date, cash=200, eth=0, high_water=200)
    np.testing.assert_array_equal(runtime, obs)


def test_lot_size_fee_and_ownership_hand_calculation():
    ledger = FilteredLedger(200, fee=.001, slippage=.0002)
    fill = ledger.buy(SYMBOL, .050019, 2000, "2026-01-01T01:00:00Z")
    assert fill["qty"] == .05
    assert ledger.cash == pytest.approx(200 - .05 * 2000 * 1.0002 * 1.001)
    before = ledger.cash
    assert ledger.buy(SYMBOL, .0001, 2000, "2026-01-01T01:00:00Z") is None
    assert ledger.cash == before
    with pytest.raises(ValueError, match="strategy-owned"):
        ledger.sell(SYMBOL, .06, 2000, "2026-01-02T00:00:00Z")
    with pytest.raises(ValueError, match="Insufficient cash"):
        ledger.buy(SYMBOL, .1, 2000, "2026-01-02T01:00:00Z")
    with pytest.raises(ValueError, match="another market"):
        ledger.sell("ETHUSDT", .05, 2000, "2026-01-02T00:00:00Z")
    ledger.sell(SYMBOL, .05, 2100, "2026-01-02T00:00:00Z")
    assert ledger.cash == pytest.approx(before + .05 * 2100 * .9998 * .999)
    assert not ledger.positions


def test_protection_never_executes_in_trigger_hour_or_before_it():
    data = dataset()
    start = pd.Timestamp("2024-02-21T00:00:00Z")
    for field in ("open", "high", "low", "close"):
        data["hourly_" + field].loc[start:, SYMBOL] = 1500
    env = FdusdSACEnv(data, start, "2024-02-24T00:00:00Z", protective_stop=True)
    env.reset(seed=0)
    env.ledger.buy(SYMBOL, .09, 2000, start - pd.Timedelta(hours=1))
    env._day_deepest_drawdown = 0.
    env._mark(start)
    assert env.risk_locked
    assert len(env.ledger.fills) == 1
    env._mark(start + pd.Timedelta(hours=1))
    assert len(env.ledger.fills) == 2
    assert env.ledger.fills[-1]["timestamp"] == start + pd.Timedelta(hours=1)
    assert env.ledger.fills[-1]["reason"].startswith("protective")


def test_data_gaps_duplicates_and_split_boundaries():
    frame = pd.DataFrame({k: [1., 1.] for k in ("open", "high", "low", "close", "volume")},
                         index=pd.date_range(START, periods=2, freq="h"))
    validate_frame(frame, START, START + pd.Timedelta(hours=2))
    with pytest.raises(ValueError, match="Incomplete"):
        validate_frame(frame.iloc[:1], START, START + pd.Timedelta(hours=2))
    with pytest.raises(ValueError, match="Duplicate"):
        validate_frame(pd.concat([frame, frame.iloc[:1]]), START, START + pd.Timedelta(hours=2))
    for split in SPLITS.values():
        assert split["train"][1] == split["validation"][0]
        assert split["validation"][1] == split["evaluation"][0]
    assert (pd.Timestamp(SPLITS["historical"]["evaluation"][1]) - pd.Timestamp(SPLITS["historical"]["evaluation"][0])).days == 365
    jobs = archive_jobs("unused")
    assert all("ETHFDUSD" in url and "ETHUSDT" not in url for url, _ in jobs)


def test_protocol_resume_preserves_source_hash_and_normalizes_json_tuples(tmp_path, monkeypatch):
    import sac_runtime.training as training
    import sac_runtime.training_resume as adapter
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text('{}', encoding='utf-8')
    (tmp_path / "frozen.py").write_text('# immutable source\n', encoding='utf-8')
    monkeypatch.setattr(training, "ROOT", tmp_path)
    monkeypatch.setattr(training, "SOURCE_FILES", ("frozen.py",))
    manifest = {"dataset_sha256": "0"*64}
    monkeypatch.setattr(training, "load", lambda _: ({}, manifest))
    monkeypatch.setattr(adapter, "load", lambda _: ({}, manifest))
    output = tmp_path / "results"
    training.frozen_protocol(output, data)
    assert adapter.checked_protocol(output, data)["splits"]["historical"]["train"] == list(training.SPLITS["historical"]["train"])
    (tmp_path / "frozen.py").write_text('# changed source\n', encoding='utf-8')
    with pytest.raises(ValueError, match="identity changed"):
        adapter.checked_protocol(output, data)
