"""Research I/O must retain exact chronology, identity and empty-trade meaning."""
from pathlib import Path
import gzip
import hashlib
import json

import pandas as pd
import pytest

from sac_runtime import maker_evaluation as runner


def write_pair(tmp_path, *, bad_side=False, crossed=False):
    start=runner.micros("2025-11-01T00:00:00Z")
    quote=pd.DataFrame({"exchange":["binance"]*2,"symbol":["ETHFDUSD"]*2,"timestamp":[start+1,start+3],
        "local_timestamp":[start+2,start+4],"ask_amount":[1.,1.],"ask_price":[101.,101.],"bid_price":[99.,102. if crossed else 99.],"bid_amount":[1.,1.]})
    trade=pd.DataFrame({"exchange":["binance"]*2,"symbol":["ETHFDUSD"]*2,"timestamp":[start+1,start+3],
        "local_timestamp":[start+2,start+4],"id":[1,2],"side":["unknown" if bad_side else "sell","buy"],"price":[100.,100.],"amount":[.1,.2]})
    item={"date":"2025-11-01"}
    for kind,frame in (("quotes",quote),("trades",trade)):
        path=tmp_path/(kind+".csv.gz")
        frame.to_csv(path,index=False,compression="gzip")
        item[kind]={"path":str(path),"sha256":runner.sha(path),"md5":hashlib.md5(path.read_bytes()).hexdigest(),"rows":2}
    return {"source_day":item,"start":"2025-11-01T00:00:00Z","end_exclusive":"2025-11-02T00:00:00Z"}


def test_real_book_merge_uses_receipt_clock_and_trade_before_quote_ties(tmp_path):
    case=write_pair(tmp_path)
    events=list(runner.real_book_events(case))
    assert [row["kind"] for row in events]==["trade","book","trade","book"]
    assert events[0]["m"] is True and events[2]["m"] is False
    assert events[1]["source_id"]=="2025-11-01:0" and events[3]["source_id"]=="2025-11-01:1"
    assert events[0]["exchange_timestamp_us"]<events[0]["timestamp_us"]


@pytest.mark.parametrize("bad_side,crossed",[(True,False),(False,True)])
def test_invalid_real_evidence_is_rejected_instead_of_silently_dropped(tmp_path,bad_side,crossed):
    with pytest.raises(ValueError,match="Invalid|Unknown"):
        list(runner.real_book_events(write_pair(tmp_path,bad_side=bad_side,crossed=crossed)))


def test_checksum_or_day_boundary_cannot_be_changed_after_pair_admission(tmp_path):
    case=write_pair(tmp_path)
    Path(case["source_day"]["quotes"]["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError,match="checksum"):
        list(runner.real_book_events(case))


def test_canonical_fingerprints_cover_all_financial_and_observation_outputs():
    names=("actions","intents","orders","fills","hourly","minute_marks","summary","config")
    result={name:[] for name in names}
    before=runner.fingerprints(result)
    for name in names:
        modified={**result,name:[{"changed":True}]}
        assert runner.fingerprints(modified)["result"]!=before["result"]
        assert runner.fingerprints(modified)[name]!=before[name]


def test_empty_orders_and_fills_have_readable_headers_and_no_fake_trade(tmp_path):
    names=("actions","intents","orders","fills","hourly","minute_marks")
    result={name:[] for name in names}|{"summary":{"fills":0},"config":{}}
    folder=tmp_path/"empty"
    runner._save_case(folder,result,{"fills":0})
    assert pd.read_csv(folder/"fills.csv.gz").empty
    assert "order_id" in pd.read_csv(folder/"orders.csv.gz").columns
    with gzip.open(folder/"result.json.gz","rt",encoding="utf-8") as stream:
        assert json.load(stream)==result
    with pytest.raises(FileExistsError,match="existing case"):
        runner._save_case(folder,result,{"fills":0})


def test_data_path_escape_is_rejected(tmp_path):
    with pytest.raises(ValueError,match="within"):
        runner._safe_child(tmp_path,"../foreign/data.npz")
