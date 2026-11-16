"""Guard against silently changing the year, checkpoint, filters or stop policy."""
from pathlib import Path

import pandas as pd
import pytest

from sac_runtime import rerun_no_protection as runner


ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'results/backtests/eth_fdusd_sac_200_20261031'
DATA=ROOT/'data/eth_fdusd_sac_20261031'


def result():
    return {'metadata':{'pair':'ETHFDUSD','cash_symbol':'FDUSD','fee_asset':'FDUSD','initial_capital':200.,
        'protective_stop':False,'filters_enabled':True,'risk_locked':False,'risk_events':[],
        'cash_floor_target':.05,'max_asset_weight_target':.95,'rebalance_band':.025,
        'drawdown_penalty':.25,'observation_dim':13,'action_dim':1},
        'equity':pd.DataFrame(index=pd.date_range(runner.START,runner.END,freq='h',inclusive='left')),
        'fills':pd.DataFrame(columns=['reason','asset_key'])}


def test_full_unprotected_contract_accepts_only_exact_year():
    actual=result()
    runner.require_unprotected(actual)
    actual['equity']=actual['equity'].iloc[:-1]
    with pytest.raises(AssertionError,match='8760'):
        runner.require_unprotected(actual)


@pytest.mark.parametrize('key,value',[('protective_stop',True),('risk_locked',True),
    ('risk_events',[{'trigger':'2025-10-30'}]),('filters_enabled',False),('initial_capital',10000),
    ('rebalance_band',.05),('drawdown_penalty',0),('max_asset_weight_target',1.)])
def test_rejects_protection_or_other_financial_changes(key,value):
    actual=result();actual['metadata'][key]=value
    with pytest.raises(AssertionError,match='incorrect account'):
        runner.require_unprotected(actual)


def test_protective_trade_cannot_hide_behind_false_metadata():
    actual=result()
    actual['fills']=pd.DataFrame([{'reason':'protective_drawdown_10pct_next_hour','asset_key':'ETHFDUSD'}])
    with pytest.raises(AssertionError,match='protective'):
        runner.require_unprotected(actual)


def test_frozen_historical_inputs_are_exactly_pinned():
    identity=runner.source_identity(SOURCE,DATA)
    assert set(identity['models'])=={'0','1','2','3','4'}
    assert all(model['cohort']=='historical' and pd.Timestamp(model['training_end'])<=runner.START
               for model in identity['models'].values())
    assert identity['dataset_sha256']=='5feafc90ad3bbc0f007018a7854b32b31383104f7a65a5399b8a643a3cb5619f'


def test_recent_future_trained_checkpoint_is_rejected(monkeypatch):
    original=runner.read
    def injected(path):
        value=original(path)
        if Path(path)==SOURCE/'models/historical/seed0/manifest.json':
            value={**value,'training_end':'2026-05-01T00:00:00Z','cohort':'recent'}
        return value
    monkeypatch.setattr(runner,'read',injected)
    with pytest.raises(ValueError,match='recent/future-trained'):
        runner.source_identity(SOURCE,DATA)


def test_changed_original_financial_source_is_rejected(monkeypatch):
    original=runner.sha
    def changed(path):
        if Path(path)==ROOT/'sac_runtime/research.py':
            return 'f'*64
        return original(path)
    monkeypatch.setattr(runner,'sha',changed)
    with pytest.raises(ValueError,match='financial source changed'):
        runner.source_identity(SOURCE,DATA)


def test_seeds_costs_and_run_identifiers_are_fixed():
    assert len({runner.run_id(seed,cost) for seed in range(5) for cost in runner.COSTS})==10
    with pytest.raises(ValueError):runner.run_id(5,'base')
    with pytest.raises(ValueError):runner.run_id(0,'maker_free')
