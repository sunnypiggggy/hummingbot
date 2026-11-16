"""Expanded frozen-model evaluation must preserve funds, causality and identity."""
from pathlib import Path
import gzip
import json
import pickle

import numpy as np
import pandas as pd
import pytest

from sac_runtime import expanded_evaluation as runner
from sac_runtime.research import FdusdSACEnv
from scripts.crypto_rl_reporting import result_fingerprints


START = pd.Timestamp("2025-01-01T00:00:00Z")
END = START+pd.Timedelta(days=3)


def data(symbol="ETHUSDT"):
    index = pd.date_range(START-pd.Timedelta(days=210),END,freq="h",inclusive="left")
    price = 100+np.arange(len(index))*.001+np.sin(np.arange(len(index))*.05)
    values = {"open":price,"high":price+1,"low":price-1,"close":price+.05,"volume":np.ones(len(index))*20}
    return {"assets":{symbol:{"binance_symbol":symbol}},
        **{"hourly_"+k:pd.DataFrame({symbol:v},index=index) for k,v in values.items()}}


def case(symbol="ETHUSDT", capital=200.):
    return {"id":"test_case","symbol":symbol,"quote":runner.quote_of(symbol),"capital":capital,
        "start":START.isoformat(),"end_exclusive":END.isoformat(),"days":3,"scenario":"zero_fee_base",
        "period_role":"validation_reuse"}


def test_real_symbol_inventory_filters_and_minimum_notional():
    ledger = runner.OwnSymbolFilteredLedger(200.,symbol="BTCUSDT",fee=.001,slippage=.0002)
    with pytest.raises(ValueError,match="foreign"):
        ledger.buy("ETHUSDT",.1,100.,START)
    assert ledger.buy("BTCUSDT",.000001,100000.,START) is None
    ledger.buy("BTCUSDT",.001239,100000.,START)
    assert ledger.positions["BTCUSDT"] == .00123
    with pytest.raises(ValueError,match="more than"):
        ledger.sell("BTCUSDT",.1,100000.,START)
    assert ledger.cash >= 0 and ledger.skipped


def test_capital_sensitivity_has_own_quote_and_never_changes_old_fdusd_limit():
    selected = case("ETHFDUSD",10000.)
    env = runner.make_env(data("ETHFDUSD"),selected)
    obs,_ = env.reset(seed=3)
    assert list(obs[-3:]) == [0.,1.,0.]
    env.step(np.array([.95]))
    assert 0 < env.ledger.positions["ETHFDUSD"]
    meta = env.get_result()["metadata"]
    assert meta["initial_capital"] == 10000 and meta["cash_symbol"] == "FDUSD"
    assert set(env.ledger.positions) == {"ETHFDUSD"}
    assert isinstance(runner.make_env(data("ETHFDUSD"),case("ETHFDUSD")),FdusdSACEnv)
    with pytest.raises(ValueError,match="exactly 200"):
        FdusdSACEnv(data("ETHFDUSD"),START,END,capital=10000.)


def test_missing_hour_and_incomplete_feature_history_cannot_be_silently_removed():
    broken = data()
    for name in [n for n in broken if n.startswith("hourly_")]:
        broken[name] = broken[name].drop(START+pd.Timedelta(hours=5))
    with pytest.raises(ValueError,match="omitted"):
        runner.make_env(broken,case())
    broken = data()
    broken["hourly_volume"].loc[START+pd.Timedelta(hours=7),"ETHUSDT"] = np.nan
    with pytest.raises(ValueError,match="complete"):
        runner.make_env(broken,case())


def test_complete_window_and_fixed_actions_reproduce_and_truncate_future():
    original = data()
    perturbed = {k:v.copy(deep=True) if isinstance(v,pd.DataFrame) else v.copy() for k,v in original.items()}
    for key in [k for k in perturbed if k.startswith("hourly_")]:
        perturbed[key].loc[START+pd.Timedelta(days=1):] *= 3
    a,b = runner.make_env(original,case()),runner.make_env(perturbed,case())
    assert np.array_equal(a.reset(seed=3)[0],b.reset(seed=3)[0])
    assert np.array_equal(a._features[START],b._features[START])
    def execute():
        env=runner.make_env(original,case())
        env.reset(seed=3)
        for action in (.8,0.,.3):
            env.step(np.array([action]))
        return env.get_result()
    assert result_fingerprints(execute()) == result_fingerprints(execute())


def test_buy_hold95_buys_only_at_first01utc_and_cash_makes_no_orders(tmp_path):
    cash = runner.execute_baseline(data(),case(),tmp_path,"cash")
    hold = runner.execute_baseline(data(),case(),tmp_path,"buy_hold95")
    assert cash["net_return"] == cash["max_drawdown"] == cash["fills"] == 0
    assert hold["buy_fills"] == 1 and hold["sell_fills"] == 0
    fills = pd.read_csv(tmp_path/"baselines/test_case/buy_hold95/fills.csv")
    assert pd.Timestamp(fills.timestamp.iloc[0]) == START+pd.Timedelta(hours=1)


def test_manifest_cannot_rename_market_and_real_evaluation_ohlc_must_be_consistent(tmp_path):
    values = data()
    path=tmp_path/"dataset.pkl.gz"
    with gzip.open(path,"wb") as stream:
        pickle.dump(values,stream)
    manifest=tmp_path/"manifest.json"
    manifest.write_text(json.dumps({"symbols":["ETHUSDT"]}))
    task=case()
    task["dataset"]={"file":str(path),"sha256":runner.sha(path),"manifest_file":str(manifest),
        "manifest_sha256":runner.sha(manifest),"format":"pickle_gzip"}
    loaded = runner.load_case_data(task)
    assert set(loaded["assets"]) == {"ETHUSDT"}
    task["symbol"]="BTCUSDT"
    with pytest.raises(ValueError,match="actual market"):
        runner.load_case_data(task)
    task["symbol"]="ETHUSDT"
    values["hourly_high"].loc[START,"ETHUSDT"]=.01
    with gzip.open(path,"wb") as stream:
        pickle.dump(values,stream)
    task["dataset"]["sha256"]=runner.sha(path)
    with pytest.raises(ValueError,match="internally consistent"):
        runner.load_case_data(task)


def test_training_period_unknown_costs_and_unsafe_case_id_rejected(tmp_path):
    task=case()
    task["dataset"]={"file":str(tmp_path/"data"),"sha256":"a"*64,"format":"pickle_gzip",
        "manifest_file":str(tmp_path/"manifest"),"manifest_sha256":"b"*64}
    task["start"]="2024-12-31T00:00:00Z"
    with pytest.raises(ValueError,match="cutoff"):
        runner.normalize_case(task)
    task["start"]=START.isoformat()
    task["id"]="../old_results"
    with pytest.raises(ValueError,match="safe"):
        runner.normalize_case(task)
    task["id"]="safe_case"
    task["scenario"]="maker_guaranteed"
    with pytest.raises(ValueError,match="costs"):
        runner.normalize_case(task)
