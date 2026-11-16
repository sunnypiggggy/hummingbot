from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from sac_runtime import modsac_usdt_audit as audit


def market(days=2):
    index = pd.date_range('2025-10-23', periods=days * 24, freq='h', tz='UTC')
    return pd.DataFrame({'open': 100., 'high': 100., 'low': 100., 'close': 100., 'volume': 1.}, index=index)


def fill(timestamp, quantity, cash, owned, side='BUY', fee=.001, slip=.0002):
    price = 100 * (1 + slip if side == 'BUY' else 1 - slip)
    return {'timestamp': timestamp, 'asset_key': 'ETHUSDT', 'side': side, 'qty': quantity,
            'reference_price': 100., 'price': price, 'notional': quantity * price,
            'fee': quantity * price * fee, 'cash_after': cash, 'quantity_after': owned,
            'reason': 'target_increase' if side == 'BUY' else 'target_reduction'}


def test_fractional_does_not_invent_exchange_filters():
    source = market(1)
    quantity = .00001234567
    costs = {'fee': .001, 'slippage': .0002}
    cash = 10000 - quantity * 100 * 1.0002 * 1.001
    rows = pd.DataFrame([fill(source.index[1], quantity, cash, quantity)])
    equity = pd.DataFrame({'timestamp': source.index, 'equity': np.r_[10000, np.repeat(cash + quantity * 100, 23)],
                           'cash': np.r_[10000, np.repeat(cash, 23)], 'base_value': np.r_[0., np.repeat(quantity * 100, 23)]})
    result, _, _ = audit.financial_replay(source, equity, rows, source.index[0], source.index[-1] + pd.Timedelta(hours=1), costs, 'ETHUSDT', 10000)
    assert result['fills'] == 1
    with pytest.raises(AssertionError):
        audit.financial_replay(source, equity, rows, source.index[0], source.index[-1] + pd.Timedelta(hours=1), costs, 'ETHUSDT', 10000, filters=True)


def test_no_coin_selling_and_fee_cash_boundaries():
    source = market(1)
    equity = pd.DataFrame({'timestamp': source.index, 'equity': 10000., 'cash': 10000., 'base_value': 0.})
    bad = pd.DataFrame([fill(source.index[0], 1., 10100., 0., side='SELL', fee=0, slip=0)])
    with pytest.raises(AssertionError):
        audit.financial_replay(source, equity, bad, source.index[0], source.index[-1] + pd.Timedelta(hours=1), {'fee': 0, 'slippage': 0}, 'ETHUSDT', 10000)
    bad = pd.DataFrame([fill(source.index[1], 100., -10., 100., fee=.001, slip=0)])
    with pytest.raises(AssertionError):
        audit.financial_replay(source, equity, bad, source.index[0], source.index[-1] + pd.Timedelta(hours=1), {'fee': .001, 'slippage': 0}, 'ETHUSDT', 10000)


def test_closed_form_targets_and_full_cash_exit():
    source = market(2)
    actions = [{'date': source.index[0], 'action': [.5]}, {'date': source.index[24], 'action': [-1.]}]
    fills = pd.DataFrame([fill(source.index[1], 47.5, 5250., 47.5, fee=0, slip=0),
                          fill(source.index[24], 47.5, 10000., 0., side='SELL', fee=0, slip=0)])
    owned = np.zeros((48, 4)); owned[:, 0] = 10000.; owned[:, 1] = 10000.
    owned[1:24, 1] = 5250.; owned[1:24, 2] = 47.5; owned[1:24, 3] = 4750.
    result = audit.check_primary_quantities(source, actions, fills, owned, {'fee': 0, 'slippage': 0})
    assert result['passed'] and result['closed_form_fractional_order_max_qty_error'] == 0
    changed = fills.copy(); changed.loc[0, 'qty'] += .1
    with pytest.raises(AssertionError):
        audit.check_primary_quantities(source, actions, changed, owned, {'fee': 0, 'slippage': 0})


def test_missing_training_hours_are_not_filled_or_counted_complete():
    source = market(240)
    ten = audit.core.features(source)
    first = ten.dropna().index[0]
    last = first + pd.Timedelta(days=35)
    original, starts = audit.quality_and_starts(source, ten, first, last, episode_days=4)
    altered = source.copy(); altered.loc[first + pd.Timedelta(days=10, hours=4), :] = np.nan
    quality, changed = audit.quality_and_starts(altered, audit.core.features(altered), first, last, episode_days=4)
    assert original['eligible_windows'] > quality['eligible_windows']
    assert quality['complete_market_days'] == 34
    assert all(not (day <= first + pd.Timedelta(days=10) < day + pd.Timedelta(days=4)) for day in changed)
    assert len(starts) == 32


def test_expected_account_matrix_and_market_identity():
    matrix = audit.expected_matrix()
    assert len(matrix) == 360
    assert sum(row['market'] == 'ethusdt10000' for row in matrix.values()) == 240
    assert sum(row['market'] == 'ethfdusd200_transfer' for row in matrix.values()) == 120
    assert all(row['capital'] == 200 and row['filters'] for row in matrix.values() if row['symbol'] == 'ETHFDUSD')
    with pytest.raises(AssertionError):
        audit.expected_matrix((0, 1, 2))


def test_episode_validation_rejects_future_and_noneligible_starts():
    first = pd.Timestamp('2020-01-01', tz='UTC'); end = first + pd.Timedelta(days=32)
    episode = {'start': str(first), 'end_exclusive': str(end), 'completed_steps': 32,
               'completed_until': str(end), 'terminated': False, 'truncated': True}
    assert len(audit.check_episodes([episode], [first], expected_steps=32)) == 1
    with pytest.raises(AssertionError):
        audit.check_episodes([episode], [first + pd.Timedelta(days=1)], expected_steps=32)
    bad = deepcopy(episode); bad['terminated'] = True
    with pytest.raises(AssertionError):
        audit.check_episodes([bad], [first], expected_steps=32)


def test_training_wallet_reward_is_rebuilt_and_corruption_rejected():
    source = market(32)
    episode = {'start': str(source.index[0]), 'end_exclusive': str(source.index[-1] + pd.Timedelta(hours=1))}
    obs = np.zeros((32, 13), dtype=np.float32); obs[:, 11] = 1
    actions = np.zeros((32, 1), dtype=np.float32)
    rewards = np.zeros((32, 1), dtype=np.float32)
    result = audit.training_wallet_reward_audit(source, [episode], obs, obs.copy(), actions, rewards)
    assert result['maximum_reward_absolute_error'] == result['maximum_wallet_absolute_error'] == 0
    changed = rewards.copy(); changed[10] = 1
    with pytest.raises(AssertionError, match='reward'):
        audit.training_wallet_reward_audit(source, [episode], obs, obs.copy(), actions, changed)
    changed = obs.copy(); changed[3, 10] = .1
    with pytest.raises(AssertionError, match='wallet'):
        audit.training_wallet_reward_audit(source, [episode], changed, obs.copy(), actions, rewards)


def test_diagnostic_metadata_ast_scope_rejects_other_code_changes():
    original = "def evaluate_one(task):\n result['metadata'].update(transfer=not primary)\n return action\n"
    revised = ("def evaluate_one(task):\n result['metadata'].update(transfer=not primary, "
               "native_usdt_checkpoint_reused=not primary, checkpoint_reused_from_original=algorithm == 'sac')\n return action\n")
    assert audit.metadata_ast_check(original, revised)
    with pytest.raises(AssertionError):
        audit.metadata_ast_check(original, revised.replace('return action', 'return action * 2'))
    with pytest.raises(AssertionError):
        audit.metadata_ast_check(original, revised.replace('native_usdt_checkpoint_reused=not primary', 'native_usdt_checkpoint_reused=True'))
