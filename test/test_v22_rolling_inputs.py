import copy
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "scripts"))
import v22_rolling_inputs as rolling
from v22_rolling_identity import parameter_snapshot, snapshot_sha256


def fake_catalog():
    effective = {"trading_pair": "BTC-USDT", "time_limit": 18000}
    grid = {"application_state": "APPLIED", "runtime": {"active_parameter_sha256": "1"*64},
            "configured": {k:1 for k in ("capital_limit_quote", "strategy_budget_quote", "pair_budget_quote",
                                         "side_budget_quote", "reserve_quote", "fee_rate")},
            "pairs": {p: {"effective": {"minimum_order_quote": "10"}, "runtime_available": True}
                      for p in rolling.v22.PAIRS}}
    dca = {}
    for pair in ("BTC-USDT", "ETH-USDT"):
        row = {**effective, "trading_pair": pair}
        dca[pair] = {"effective": row, "parameter_sha256": snapshot_sha256(row), "application_state": "APPLIED"}
    return {"grid":grid, "dca":dca,"risks":{s:{"enabled":{"v22":True},"parameters":{"v22":{"count":3}}}
                                              for s in ("grid","dca")}}


def test_parameter_identity_stable_and_applied():
    catalog = fake_catalog()
    original = snapshot_sha256(parameter_snapshot(catalog))
    catalog["generated_at"] = "new timestamp"
    catalog["risks"]["current"] = {"permissions": "changed"}
    assert snapshot_sha256(parameter_snapshot(catalog)) == original
    catalog["grid"]["pairs"]["BTC-FDUSD"]["effective"]["minimum_order_quote"] = "12"
    assert snapshot_sha256(parameter_snapshot(catalog)) != original
    catalog["dca"]["ETH-USDT"]["effective"]["time_limit"] += 1
    with pytest.raises(ValueError, match="校验失败"):
        parameter_snapshot(catalog)


def test_window_closed_bar_alignment():
    end = 1800000000
    request = {"window_start":end-360*rolling.DAY,"window_end":end,
               **{k:"a"*64 for k in ("release_sha256","model_sha256","parameter_sha256")}}
    assert rolling._window(request,end+299) == (request["window_start"],end)
    with pytest.raises(ValueError,match="已收盘"):
        rolling._window(request,end-1)
    with pytest.raises(ValueError,match="已收盘"):
        rolling._window({**request, "window_end":end+1},end+301)
    with pytest.raises(ValueError,match="release_sha256"):
        rolling._window({**request,"release_sha256":"../release"},end)


def bars(start,end):
    return pd.DataFrame([[ts,12.,14.,11.,13.,0.] for ts in range(start,end,rolling.BAR)],columns=rolling.COLUMNS)


def test_fetch_only_missing_closed_ranges(tmp_path,monkeypatch):
    gaps = []
    def public(_,path,query):
        assert path=="klines"
        first,last = query["startTime"]//1000,(query["endTime"]+1)//1000
        gaps.append((first,last))
        return [[ts*1000,12,14,11,13,0,(ts+300)*1000-1] for ts in range(first,last,300)]
    monkeypatch.setattr(rolling,"_public",public)
    with sqlite3.connect(tmp_path / "cache.sqlite") as db:
        rolling._schema(db)
        rolling._store(db,"BTC-FDUSD",bars(0,900).iloc[[0,2]])
        result=rolling._market(db,None,"BTC-FDUSD",0,1200)
        assert gaps==[(300,600),(900,1200)]
        pd.testing.assert_frame_equal(result,bars(0,1200))
        rolling._market(db,None,"BTC-FDUSD",0,1200)
        assert len(gaps)==2
        monkeypatch.setattr(rolling,"_public",lambda *args: [])
        with pytest.raises(ValueError,match="已收盘"):
            rolling._market(db,None,"BTC-FDUSD",0,1500)


def test_seed_mismatch_and_overlap(tmp_path):
    path=tmp_path/"bars.csv"
    frame=bars(0,900)
    frame.to_csv(path,index=False)
    item={"pair":"BTC-FDUSD","path":path.name,"sha256":"0"*64,"start":0,"end_exclusive":900}
    manifest=tmp_path/"market_data_manifest.json"
    manifest.write_text(json.dumps({"evidence":[item]}),encoding="utf8")
    with sqlite3.connect(":memory:") as db:
        rolling._schema(db)
        with pytest.raises(ValueError,match="校验失败"):
            rolling._seed(db,tmp_path)
        item["sha256"]=rolling.sha256_file(path)
        manifest.write_text(json.dumps({"evidence":[item]}),encoding="utf8")
        rolling._store(db,"BTC-FDUSD",frame.iloc[:1].assign(close=12.5))
        with pytest.raises(ValueError,match="冲突"):
            rolling._seed(db,tmp_path)
        assert not db.execute("SELECT 1 FROM imports").fetchone()


def test_weekly_cache_binds_prior_input_and_signed_week(monkeypatch):
    calls=[]
    class Model:
        def predict_proba(self, values):
            calls.append(len(values))
            return np.tile([.95,.05],(len(values),1))
    first,mid,end = 14400,21600,28800
    panel=pd.concat([pd.DataFrame({"pair":pair,"signal_ts":np.arange(first,end,3600),
                                  "last_complete_4h_ts":14400,**{k:1. for k in rolling.STRUCTURE}})
                     for pair in rolling.v22.PAIRS],ignore_index=True)
    monkeypatch.setattr(rolling.v22,"build_inference_panel",lambda _:panel)
    weeks=[{"fold":1,"test_start":first,"test_end":mid,"model":Model(),"model_sha256":"a"*64,"entry_threshold":.1},
           {"fold":2,"test_start":mid,"test_end":end,"model":Model(),"model_sha256":"b"*64,"entry_threshold":.1}]
    bundle={"pairs":{pair:{"weeks":copy.deepcopy(weeks),"features":[rolling.STRUCTURE[0]]} for pair in rolling.v22.PAIRS}}
    frames={pair:bars(0,end) for pair in rolling.v22.PAIRS}
    with sqlite3.connect(":memory:") as db:
        rolling._schema(db)
        original=rolling._signals(db,frames,bundle,first,end)
        assert len(calls)==4
        pd.testing.assert_frame_equal(original,rolling._signals(db,frames,bundle,first,end))
        assert len(calls)==4
        bundle["pairs"]["ETH-FDUSD"]["weeks"][0]["entry_threshold"]=.12
        rolling._signals(db,frames,bundle,first,end)
        assert len(calls)==6
        frames["BTC-FDUSD"].loc[1,"close"]=12.5
        rolling._signals(db,frames,bundle,first,end)
        assert len(calls)==10
