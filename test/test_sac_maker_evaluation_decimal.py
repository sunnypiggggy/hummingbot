"""The exact-unit result must remain inspectable without any simulated fill."""
import gzip
import json

import pandas as pd
import pytest

from sac_runtime import maker_evaluation_decimal as runner


def test_numeric_contract_and_integer_fields_are_fingerprint_bound_and_empty_csv_still_readable(tmp_path):
    result={name:[] for name in ("actions","intents","orders","fills","hourly","minute_marks")}
    result.update(summary={"fills":0},config={},numeric_contract={"cash_scale":1_000_000,"own_lot_scale":10_000})
    before=runner.fingerprints(result)
    runner._save_case(tmp_path/"case",result,{"fills":0})
    assert pd.read_csv(tmp_path/"case/fills.csv.gz").empty
    assert {"qty_lots","price_ticks","cash_micro_after","base_lots_after"}<=set(pd.read_csv(tmp_path/"case/fills.csv.gz").columns)
    assert {"planned_lots","filled_lots","unfilled_lots"}<=set(pd.read_csv(tmp_path/"case/intents.csv.gz").columns)
    with gzip.open(tmp_path/"case/result.json.gz","rt",encoding="utf-8") as stream:
        assert json.load(stream)==result
    changed=result|{"numeric_contract":{"cash_scale":10}}
    assert runner.fingerprints(changed)["numeric_contract"]!=before["numeric_contract"]
    assert runner.fingerprints(changed)["result"]!=before["result"]


def test_original_v2_source_is_a_pinned_dependency_not_rewritten():
    assert "sac_runtime/maker_research.py" in runner.SOURCES
    assert "sac_runtime/maker_research_decimal.py" in runner.SOURCES
    assert "sac_runtime/maker_evaluation_decimal.py" in runner.SOURCES
    assert "scripts/run_eth_sac_maker_decimal.py" in runner.SOURCES
    assert "scripts/run_eth_sac_maker.py" not in runner.SOURCES


def test_prespecified_model_and_no_live_boundary_remain_fixed():
    source=runner.ROOT/"results/backtests/eth_sac_seed3_maker_20261101/prespecification.json"
    spec=runner.read(source)
    runner._check_prespec(spec)
    for key,value in (("capital_fdusd",10000),("protective_stop",True),("seed",0),("real_orders",1)):
        with pytest.raises(ValueError,match="simulation-only boundary"):
            runner._check_prespec(spec|{key:value})
