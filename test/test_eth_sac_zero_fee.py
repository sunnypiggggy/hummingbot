"""Guard the distinction between zero commission and proven maker execution."""
from pathlib import Path
import pytest

from sac_runtime import zero_fee_evaluation as runner

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'results/backtests/eth_rl_seed_stability_20261031'
DATA=ROOT/'data/eth_fdusd_sac_20261031'
PRIOR=ROOT/'results/backtests/eth_usdt_sac_on_fdusd_365d_20261101_attempt2'


def test_only_fee_changes_within_each_pair_and_slippage_stays_positive():
    for grain in ('base','stress'):
        old,new=(runner.COSTS[p+grain] for p in ('original_','zero_fee_'))
        assert old['fee']>0 and new['fee']==0
        assert old['slippage']==new['slippage']>0


def test_twenty_unique_frozen_cases_without_best_seed_or_zero_slip():
    assert len({runner.run_id(s,c) for s in range(5) for c in runner.COSTS})==20
    for seed,scenario in [(29,'zero_fee_base'),(0,'maker'),(0,'zero_slippage')]:
        with pytest.raises(ValueError):runner.run_id(seed,scenario)


def test_same_source_models_real_fdusd_data_and_baseline_are_pinned():
    identity=runner.inputs(OLD,DATA,PRIOR)
    assert len(identity['prior']['cases'])==10
    assert identity['source_usdt']['models']['0']['model_sha256']=='99f9aa5ff11d1417a5dfde76fcd84fcb7d2d5ba47e93cbd7c509b5a634b90e66'
    assert identity['dataset_sha256']=='5feafc90ad3bbc0f007018a7854b32b31383104f7a65a5399b8a643a3cb5619f'


def test_existing_original_results_cannot_be_overwritten():
    with pytest.raises(ValueError,match='overwrite'):
        runner.prepare(OLD,DATA,PRIOR,PRIOR/'invalid')


def test_frozen_protocol_truthfully_labels_missing_maker_evidence(tmp_path):
    spec=runner.prepare(OLD,DATA,PRIOR,tmp_path/'new')
    assert spec['closed_loop_inference'] is True
    assert spec['static_fee_addback'] is False
    assert spec['maker_annual_validated'] is False and spec['maker_annual_return'] is None
    assert spec['actual_account_commission_verified'] is False
    assert spec['protective_stop'] is False and spec['training_performed'] is False
    assert spec['only_fee_changed'] is True
    assert all(m['trained_symbol']=='ETHUSDT' for m in spec['inputs']['source_usdt']['models'].values())


def test_prior_future_or_protected_study_rejected(monkeypatch):
    original=runner.read
    def injected(path):
        value=original(path)
        if Path(path)==PRIOR/'protocol.json':value={**value,'protective_stop':True}
        return value
    monkeypatch.setattr(runner,'read',injected)
    with pytest.raises(ValueError,match='Prior completed'):
        runner.inputs(OLD,DATA,PRIOR)
