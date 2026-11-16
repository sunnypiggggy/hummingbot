"""Independent ETHUSDT ModSAC audit, composing immutable reviewed primitives.

No learner, environment, runner, or performance summarize function is imported.
New ModSAC training has full replay evidence; archived SAC has identity and
original training evidence only. Those are deliberately different audit scopes.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sac_runtime import modsac_audit as core
from sac_runtime import modsac_revision_audit as precision

read, sha, near, write_new = core.read, core.sha, core.near, core.write_new
ROOT = Path(__file__).resolve().parents[1]
HELPERS = {
    'sac_runtime/modsac_audit.py': '72b66910db23456951ac01acdf4d88d66fb06d1ad3cce3a0ebf3194f347de9c5',
    'sac_runtime/modsac_revision_audit.py': '0c843da20931e0eefe201447022df2a1e7731ffeae145e7ea4f4bbe9f45c4d98',
}
SPLITS = {'train': ['2020-01-01T00:00:00Z', '2025-01-01T00:00:00Z'],
          'validation': ['2025-01-01T00:00:00Z', '2025-10-23T00:00:00Z'],
          'evaluation': ['2025-10-23T00:00:00Z', '2026-10-23T00:00:00Z']}
COSTS = {'base': {'fee': .001, 'slippage': .0002}, 'stress': {'fee': .002, 'slippage': .0005}}
MARKETS = {'ethusdt10000': {'symbol': 'ETHUSDT', 'quote': 'USDT', 'capital': 10000., 'filters': False},
           'ethfdusd200_transfer': {'symbol': 'ETHFDUSD', 'quote': 'FDUSD', 'capital': 200., 'filters': True}}


def check_helpers():
    for name, digest in HELPERS.items():
        assert sha(ROOT / name) == digest, 'A reused immutable audit primitive changed'


@lru_cache(maxsize=3)
def market_and_features(path):
    """Preserve original missing cells on the complete hourly timestamp grid."""
    frame = pd.read_csv(path, index_col=0, float_precision='round_trip')
    frame.index = pd.to_datetime(frame.index, utc=True)
    assert list(frame.columns) == ['open', 'high', 'low', 'close', 'volume']
    assert frame.index.is_monotonic_increasing and not frame.index.has_duplicates
    assert frame.index.equals(pd.date_range(frame.index[0], frame.index[-1], freq='h'))
    values = frame.to_numpy()
    assert (np.isfinite(values) | np.isnan(values)).all()
    assert all(frame[field].dropna().gt(0).all() for field in ('open', 'high', 'low', 'close'))
    assert frame.volume.dropna().ge(0).all()
    complete = frame.dropna()
    assert complete.high.ge(complete[['open', 'close', 'low']].max(axis=1)).all()
    assert complete.low.le(complete[['open', 'close', 'high']].min(axis=1)).all()
    return frame, core.features(frame)


def quality_and_starts(market, features, start=SPLITS['train'][0], end=SPLITS['train'][1], episode_days=32):
    days = pd.date_range(start, end, freq='D', inclusive='left')
    feature_ok = np.isfinite(features.reindex(days).to_numpy()).all(axis=1)
    finite = np.isfinite(market.to_numpy()).all(axis=1)
    valid_hours = pd.Series(finite, index=market.index).resample('D').sum().reindex(days).eq(24).to_numpy()
    bad = ~(feature_ok & valid_hours)
    # An independent convolution replaces the production candidate-window loop.
    counts = np.convolve(bad.astype(int), np.ones(episode_days, dtype=int), mode='valid')
    indexes = np.flatnonzero(counts == 0)
    covered = np.zeros(len(days), dtype=bool)
    for index in indexes:
        covered[index:index + episode_days] = True
    starts = days[indexes]
    quality = {'requested_train_days': len(days), 'episode_days': episode_days,
               'candidate_windows': len(counts), 'eligible_windows': len(starts),
               'excluded_windows': int(np.count_nonzero(counts)), 'covered_training_days': int(covered.sum()),
               'complete_feature_days': int(feature_ok.sum()), 'complete_market_days': int(valid_hours.sum()),
               'earliest_eligible_window': str(starts[0]) if len(starts) else None,
               'latest_eligible_window': str(starts[-1]) if len(starts) else None,
               'eligible_dates_sha256': core.canonical([str(day) for day in starts])}
    return quality, starts


def audit_data(usdt_hourly, fdusd_hourly):
    check_helpers()
    market, features = market_and_features(str(Path(usdt_hourly).resolve()))
    quality, starts = quality_and_starts(market, features)
    expected = {'requested_train_days': 1827, 'episode_days': 32, 'candidate_windows': 1796,
                'eligible_windows': 1217, 'excluded_windows': 579, 'covered_training_days': 1403,
                'complete_feature_days': 1480, 'complete_market_days': 1812}
    assert all(quality[key] == value for key, value in expected.items())
    checks = []
    for phase in ('validation', 'evaluation'):
        start, end = SPLITS[phase]
        hours = pd.date_range(start, end, freq='h', inclusive='left')
        assert market.loc[hours].notna().all().all()
        days = pd.date_range(start, end, freq='D', inclusive='left')
        assert np.isfinite(features.loc[days].to_numpy()).all()
        cropped = core.features(market.loc[market.index < pd.Timestamp(end)])
        np.testing.assert_array_equal(features.loc[days], cropped.loc[days])
        checks.append({'phase': phase, 'days': len(days), 'hours': len(hours), 'future_truncation_equal': True})
    changed = market.copy()
    heldout = changed.index >= pd.Timestamp(SPLITS['validation'][0])
    changed.loc[heldout, ['open', 'high', 'low', 'close']] *= 7
    changed.loc[heldout, 'volume'] *= 11
    # Include the train episode's terminal next observation at the cutoff.
    original_train = features.index <= pd.Timestamp(SPLITS['validation'][0])
    np.testing.assert_array_equal(features.loc[original_train], core.features(changed).loc[original_train])
    cropped_train = core.features(market.loc[market.index < pd.Timestamp(SPLITS['train'][1])])
    np.testing.assert_array_equal(features.loc[original_train], cropped_train.reindex(features.index[original_train]))
    other, other_features = market_and_features(str(Path(fdusd_hourly).resolve()))
    start, end = SPLITS['evaluation']
    assert other.loc[pd.date_range(start, end, freq='h', inclusive='left')].notna().all().all()
    assert np.isfinite(other_features.loc[pd.date_range(start, end, freq='D', inclusive='left')]).all().all()
    return {'passed': True, 'training_quality': quality, 'evaluation_windows': checks,
            'only_actual_ohlcv_without_interpolation': True, 'heldout_perturbation_preserves_training_features': True,
            'usdt_csv_sha256': sha(usdt_hourly), 'fdusd_csv_sha256': sha(fdusd_hourly)}


def metadata_ast_check(original, revised):
    """Only two diagnostic metadata keywords may differ; all code AST stays equal."""
    old, new = ast.parse(original), ast.parse(revised)
    permitted = {'native_usdt_checkpoint_reused': 'not primary',
                 'checkpoint_reused_from_original': "algorithm == 'sac'"}
    found = []
    for function in new.body:
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)) or function.name != 'evaluate_one':
            continue
        for call in ast.walk(function):
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute) or call.func.attr != 'update':
                continue
            value = call.func.value
            if not (isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name) and value.value.id == 'result'
                    and isinstance(value.slice, ast.Constant) and value.slice.value == 'metadata'):
                continue
            keep = []
            for keyword in call.keywords:
                if keyword.arg in permitted:
                    expected = ast.parse(permitted[keyword.arg], mode='eval').body
                    assert ast.dump(keyword.value) == ast.dump(expected)
                    found.append(keyword.arg)
                else:
                    keep.append(keyword)
            call.keywords = keep
    assert sorted(found) == sorted(permitted), 'Exactly the declared two metadata fields may be added'
    assert ast.dump(old) == ast.dump(new), 'A nonmetadata function/statement changed in the diagnostic revision'
    return True


def diagnostic_metadata_revision(output, protocol):
    output = Path(output); path = output / 'diagnostic_metadata_revision.json'
    if not path.exists():
        return None
    assert protocol['plan']['role'] == 'diagnostic_smoke'
    revision = read(path); original = Path(revision['original_smoke_directory'])
    assert not revision['new_training_performed'] and original != output
    assert revision['original_protocol_sha256'] == sha(original / 'protocol.json') == sha(output / 'protocol.json')
    name = 'sac_runtime/modsac_usdt_experiment.py'
    old_path, new_path = original / 'frozen_source' / name, ROOT / name
    assert sha(old_path) == protocol['source_sha256'][name] == revision['original_runner_sha256']
    assert sha(new_path) == revision['revised_runner_sha256']
    metadata_ast_check(old_path.read_text(encoding='utf-8-sig'), new_path.read_text(encoding='utf-8-sig'))
    for algorithm in ('sac', 'modsac'):
        source = original / 'models' / algorithm / 'seed3'
        target = output / 'models' / algorithm / 'seed3'
        for source_file in source.iterdir():
            assert source_file.is_file() and sha(source_file) == sha(target / source_file.name)
    return {'passed': True, 'revision_sha256': sha(path), 'ast_only_two_metadata_keywords_changed': True,
            'all_model_and_training_files_unchanged': True, 'new_training_performed': False}


def financial_replay(market, equity, fills, start, end, costs, symbol, capital, filters=False):
    """Rebuild cash, own ETH, costs and every hourly NAV without the ledger."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    hours = pd.date_range(start, end, freq='h', inclusive='left')
    assert pd.DatetimeIndex(pd.to_datetime(equity.timestamp, utc=True)).equals(hours)
    assert np.isfinite(market.loc[hours].to_numpy()).all()
    fills = fills.copy()
    if len(fills):
        fills.timestamp = pd.to_datetime(fills.timestamp, utc=True)
        assert fills.timestamp.is_monotonic_increasing
        assert ((fills.timestamp >= start) & (fills.timestamp < end)).all()
    cash, eth, fees, slippage, notional = float(capital), 0., 0., 0., 0.
    rows, trades, index = [], list(fills.to_dict('records')), 0
    for stamp in hours:
        while index < len(trades) and trades[index]['timestamp'] == stamp:
            fill = trades[index]
            side, quantity = fill['side'], float(fill['qty'])
            assert fill['asset_key'] == symbol and side in ('BUY', 'SELL') and quantity > 0 and np.isfinite(quantity)
            assert fill['reason'] in ('target_increase', 'target_reduction')
            assert stamp.hour == (1 if side == 'BUY' else 0)
            reference = float(market.at[stamp, 'open'])
            price = reference * (1 + costs['slippage'] if side == 'BUY' else 1 - costs['slippage'])
            value, fee = quantity * price, quantity * price * costs['fee']
            if filters:
                near(quantity / .0001, round(quantity / .0001), atol=1e-7)
                assert quantity >= .0001 - 1e-12 and value >= 5 - 1e-8
            for key, number in [('reference_price', reference), ('price', price), ('notional', value), ('fee', fee)]:
                near(fill[key], number)
            if side == 'BUY':
                cash -= value + fee
                eth += quantity
            else:
                assert quantity <= eth + 1e-12 and eth > 0
                cash += value - fee
                eth -= min(quantity, eth)
                if eth <= 1e-14:
                    eth = 0.
            assert cash >= -1e-8 and eth >= 0
            cash = max(cash, 0.)
            near(fill['cash_after'], cash)
            near(fill['quantity_after'], eth, atol=1e-10)
            fees += fee
            slippage += quantity * abs(price - reference)
            notional += value
            index += 1
        base = eth * float(market.at[stamp, 'close'])
        rows.append((cash + base, cash, eth, base))
    assert index == len(trades)
    own = np.asarray(rows)
    nav = own[:, 0]
    error = float(np.max(np.abs(nav - equity.equity.to_numpy())))
    assert error < 1e-7
    np.testing.assert_allclose(own[:, 1], equity.cash, atol=1e-7, rtol=1e-10)
    np.testing.assert_allclose(own[:, 3], equity.base_value, atol=1e-7, rtol=1e-10)
    peaks = np.maximum.accumulate(np.r_[capital, nav])[1:]
    dd = nav / peaks - 1
    if 'drawdown' in equity:
        np.testing.assert_allclose(equity.drawdown, dd, atol=1e-10, rtol=1e-10)
    daily = pd.Series(nav, index=hours).resample('D').last()
    returns = daily.pct_change(); returns.iloc[0] = daily.iloc[0] / capital - 1
    sd = float(returns.std(ddof=1))
    liquidation = own[-1, 1] + own[-1, 3] * (1 - costs['slippage']) * (1 - costs['fee'])
    result = {'net_return': float(nav[-1] / capital - 1), 'max_drawdown': float(dd.min()),
              'final_equity': float(nav[-1]), 'final_cash': float(own[-1, 1]), 'final_base_value': float(own[-1, 3]),
              'fees': fees, 'slippage_cost': slippage, 'total_notional': notional, 'turnover': notional / capital,
              'net_liquidation_equity': float(liquidation), 'net_liquidation_return': float(liquidation / capital - 1),
              'sharpe_daily': float(returns.mean() / sd * np.sqrt(365)) if sd > 1e-15 else None,
              'fills': len(trades), 'observed_hours': len(hours), 'maximum_equity_absolute_error': error}
    return result, own, peaks


def check_primary_quantities(market, actions, fills, own, costs, capital=10000.):
    """Closed-form one-coin targets, including the band and post-cost reserve."""
    filled = fills.copy()
    if len(filled):
        filled.timestamp = pd.to_datetime(filled.timestamp, utc=True)
    cash, qty, worst = float(capital), 0., 0.
    for number, row in enumerate(actions):
        day = pd.Timestamp(row.get('date', row.get('timestamp')))
        target = .95 * max(float(np.clip(row['action'][0], -1, 1)), 0.)
        actual = 0. if number == 0 else own[number * 24 - 1, 3] / own[number * 24 - 1, 0]
        execute = (target <= 1e-12 and actual > 0) or abs(target - actual) >= .025
        expected = []
        if execute:
            p0 = float(market.at[day, 'open']); nav = cash + qty * p0; held = qty * p0
            sc = 1 - (1 - costs['slippage']) * (1 - costs['fee'])
            after_sell = (nav - sc * held) / (1 - sc * target) if held > target * nav else nav
            qsell = min(max(held - target * after_sell, 0.) / p0, qty)
            if qsell * p0 > 1e-9:
                expected.append(('SELL', day, qsell)); qty -= qsell
                cash += qsell * p0 * (1 - costs['slippage']) * (1 - costs['fee'])
            p1 = float(market.at[day + pd.Timedelta(hours=1), 'open']); nav = cash + qty * p1; held = qty * p1
            bc = (1 + costs['slippage']) * (1 + costs['fee']) - 1
            after_buy = (nav + bc * held) / (1 + bc * target) if target * nav > held else nav
            desired = max(target * after_buy - held, 0.)
            reserve = max(.05, 1 - target)
            affordable = max(0., (cash - reserve * nav) / (1 + bc - reserve * bc))
            buy_value = min(desired, affordable)
            if buy_value > 1e-9:
                qbuy = buy_value / p1
                expected.append(('BUY', day + pd.Timedelta(hours=1), qbuy)); qty += qbuy
                cash -= buy_value * (1 + bc)
        observed = filled[(filled.timestamp >= day) & (filled.timestamp < day + pd.Timedelta(days=1))] if len(filled) else filled
        assert len(observed) == len(expected), 'Fractional order count differs from declared target/band'
        for fill, (side, stamp, quantity) in zip(observed.to_dict('records'), expected):
            assert fill['side'] == side and fill['timestamp'] == stamp
            error = abs(fill['qty'] - quantity); worst = max(worst, error)
            near(fill['qty'], quantity, atol=1e-9)
        near(cash, own[24 * number + 23, 1], atol=1e-7)
        near(qty, own[24 * number + 23, 2], atol=1e-9)
    return {'passed': True, 'closed_form_fractional_order_max_qty_error': worst}


def expected_matrix(seeds=tuple(range(30))):
    assert list(seeds) == list(range(30)), 'Every predeclared seed is required'
    return {f'{market}__{algorithm}__seed{seed}__{window}__{scenario}':
            {'market': market, 'algorithm': algorithm, 'seed': seed, 'window_id': window,
             'scenario': scenario, 'start': SPLITS[window][0], 'end_exclusive': SPLITS[window][1], **definition}
            for market, definition in MARKETS.items() for algorithm in ('sac', 'modsac') for seed in seeds
            for window in (('validation', 'evaluation') if market == 'ethusdt10000' else ('evaluation',))
            for scenario in COSTS}


def check_episodes(episodes, eligible, expected_steps=32768):
    completed = [episode for episode in episodes if episode['completed_steps'] == 32]
    assert len(completed) == expected_steps // 32 and expected_steps % 32 == 0
    assert sum(episode['completed_steps'] for episode in episodes) == expected_steps
    allowed = set(eligible)
    for episode in episodes:
        start, end = pd.Timestamp(episode['start']), pd.Timestamp(episode['end_exclusive'])
        assert start in allowed and end - start == pd.Timedelta(days=32)
        assert not episode['terminated']
        if episode['completed_steps'] == 32:
            assert episode['truncated'] and pd.Timestamp(episode['completed_until']) == end
        else:
            assert episode['completed_steps'] == 0 and not episode['truncated']
    return completed


def check_mod_replay(checkpoint, record, market, features, completed, expected_steps=32768):
    """Validate actual persisted transitions and actual Adam states, not counters alone."""
    expected_updates = expected_steps - 512
    counters = checkpoint['counters']
    assert counters == record['counters']
    assert counters['environment_steps'] == expected_steps and counters['critic_updates'] == expected_updates
    assert counters['entropy_updates'] == expected_updates and counters['truncations'] == expected_steps // 32
    assert counters['terminals'] == 0
    identity = checkpoint['identity']
    assert identity['symbol'] == 'ETHUSDT' and identity['capital_quote'] == 10000
    assert identity['observation_shape'] == [13] and identity['action_shape'] == [1] and not identity['protective_stop']
    assert pd.Timestamp(identity['training_start']) == pd.Timestamp(SPLITS['train'][0])
    assert pd.Timestamp(identity['training_end']) == pd.Timestamp(SPLITS['train'][1])
    assert identity['costs'] == COSTS['base']
    assert checkpoint['exact_resume_available'] and checkpoint['collector_state'] is not None
    replay = checkpoint['replay']
    assert replay['cur_size'] == replay['writes'] == expected_steps
    assert replay['timeouts'] == expected_steps // 32 and replay['terminals'] == 0
    assert replay['samples_drawn'] == expected_updates * 128
    arrays = [array.detach().cpu().numpy() for array in replay['arrays']]
    obs, action, reward, undone, unmask, nxt = arrays
    assert obs.shape == nxt.shape == (expected_steps, 13) and action.shape == (expected_steps, 1)
    assert all(np.isfinite(array).all() for array in arrays) and (np.abs(action) <= 1).all()
    np.testing.assert_array_equal(undone, np.ones((expected_steps, 1), dtype=np.float32))
    np.testing.assert_array_equal(unmask, np.ones((expected_steps, 1), dtype=np.float32))
    days = pd.DatetimeIndex([day for episode in completed for day in
                            pd.date_range(episode['start'], episode['end_exclusive'], freq='D', inclusive='left')])
    np.testing.assert_allclose(obs[:, :10], features.loc[days].to_numpy(dtype=np.float32), atol=2e-6, rtol=0)
    np.testing.assert_allclose(nxt[:, :10], features.loc[days + pd.Timedelta(days=1)].to_numpy(dtype=np.float32), atol=2e-6, rtol=0)
    np.testing.assert_allclose(obs[::32, 10:], np.tile([0., 1., 0.], (len(completed), 1)), atol=2e-6, rtol=0)
    for wallet in (obs[:, 10:], nxt[:, 10:]):
        np.testing.assert_allclose(wallet[:, :2].sum(axis=1), np.ones(expected_steps), atol=2e-6, rtol=0)
        assert (wallet >= -2e-6).all() and (wallet <= 1 + 2e-6).all()
    for name, updates in [('cri_optimizer', expected_updates), ('act_optimizer', counters['actor_updates']), ('alpha_optim', expected_updates)]:
        actual = {int(value['step'].item()) for value in checkpoint['optimizers'][name]['state'].values() if 'step' in value}
        assert actual == {updates}
    q_heads = {key.split('.')[0] for key in checkpoint['modules']['cri'] if key.startswith('decoder_q')}
    assert len(q_heads) == 8 and checkpoint['contract']['critic_heads'] == 8 and checkpoint['contract']['target_entropy'] == 0.
    params = checkpoint['parameters']
    assert params['learning_rate'] == .0003 and params['gamma'] == .995 and params['net_dims'] == [128, 128]
    assert params['batch_size'] == 128 and params['buffer_size'] == 100000 and params['learning_starts'] == 512
    assert params['tau'] == .005 and params['critic_tau'] == .995
    rollout = training_wallet_reward_audit(market, completed, obs, nxt, action, reward)
    return {'passed': True, 'actual_samples_checked': expected_steps, 'timeouts': expected_steps // 32,
            'bootstrap_preserved': True, 'terminal_next_features_checked': True, 'actual_adam_states_checked': True,
            'only_training_calendar_market_inputs': True, 'wallet_and_reward': rollout}


def training_wallet_reward_audit(market, episodes, obs, nxt, actions, rewards):
    """Replay stochastic training actions with independent closed-form spot math."""
    costs = COSTS['base']; fee, slip = costs['fee'], costs['slippage']
    sc, bc = 1 - (1 - slip) * (1 - fee), (1 + slip) * (1 + fee) - 1
    index = {stamp: number for number, stamp in enumerate(market.index)}
    source = market[['open', 'close']].to_numpy()
    cursor, maximum_wallet, maximum_reward = 0, 0., 0.
    for episode in episodes:
        cash, qty, peak, nav, last_close = 10000., 0., 10000., 10000., 1.
        for day in pd.date_range(episode['start'], episode['end_exclusive'], freq='D', inclusive='left'):
            offset = index[day]; hours = source[offset:offset + 24]
            assert hours.shape == (24, 2) and np.isfinite(hours).all()
            initial_dd = max(0., 1 - nav / peak)
            wallet = np.array([qty * last_close / nav, cash / nav, initial_dd])
            maximum_wallet = max(maximum_wallet, float(np.max(np.abs(wallet - obs[cursor, 10:]))))
            target = .95 * max(float(np.clip(actions[cursor, 0], -1, 1)), 0.)
            execute = (target <= 1e-12 and wallet[0] > 0) or abs(target - wallet[0]) >= .025
            at_zero_cash, at_zero_qty = cash, qty
            if execute:
                p0 = hours[0, 0]; initial = cash + qty * p0; held = qty * p0
                solved = (initial - sc * held) / (1 - sc * target) if held > target * initial else initial
                reduction = max(held - target * solved, 0.)
                if reduction > 1e-9:
                    sold = min(reduction / p0, qty); qty -= sold; cash += sold * p0 * (1 - slip) * (1 - fee)
                    if qty <= 1e-14: qty = 0.
                at_zero_cash, at_zero_qty = cash, qty
                p1 = hours[1, 0]; initial = cash + qty * p1; held = qty * p1
                solved = (initial + bc * held) / (1 + bc * target) if target * initial > held else initial
                desired = max(target * solved - held, 0.); reserve = max(.05, 1 - target)
                affordable = max(0., (cash - reserve * initial) / (1 + bc - reserve * bc))
                bought = min(desired, affordable)
                if bought > 1e-9:
                    qty += bought / p1; cash -= bought * (1 + bc)
            marks = cash + qty * hours[:, 1]
            marks[0] = at_zero_cash + at_zero_qty * hours[0, 1]
            peaks = np.maximum.accumulate(np.r_[peak, marks])[1:]
            deepest = max(initial_dd, float(np.max(1 - marks / peaks)))
            expected_reward = 100 * (np.log(marks[-1] / nav) - .25 * max(deepest - initial_dd, 0.))
            maximum_reward = max(maximum_reward, abs(expected_reward - float(np.asarray(rewards[cursor]).reshape(-1)[0])))
            nav, peak, last_close = marks[-1], peaks[-1], hours[-1, 1]
            next_wallet = np.array([qty * last_close / nav, cash / nav, max(0., 1 - nav / peak)])
            maximum_wallet = max(maximum_wallet, float(np.max(np.abs(next_wallet - nxt[cursor, 10:]))))
            cursor += 1
    assert cursor == len(obs)
    assert maximum_wallet <= 2e-6, 'Saved training own-wallet observation differs from independent spot rollout'
    assert maximum_reward <= 2e-5, 'Saved training reward differs from fees/hourly drawdown rule'
    return {'passed': True, 'actual_transitions': cursor, 'maximum_wallet_absolute_error': maximum_wallet,
            'maximum_reward_absolute_error': maximum_reward, 'fractional_cash_and_inventory_rebuilt': True}


def check_parity(folder, algorithm, model_file, manifest):
    """Use immutable independent actor math; never call the new predictor."""
    folder = Path(folder)
    certificate = read(folder / 'inference_registration.json')
    with np.load(folder / 'action_parity.npz', allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    obs = arrays['observations_float32']
    assert obs.shape == (65, 13) and obs.dtype == np.float32 and np.isfinite(obs).all()
    state = precision.checkpoint_actor(str(folder / model_file), algorithm)
    math = precision.mathematical_actor(state, algorithm, obs)
    cpu, gpu, api, native = (arrays[key] for key in ('cpu64_daily_actions_raw', 'gpu64_daily_actions_raw',
                                                   'cpu64_daily_api_actions_float32', 'original_gpu32_daily_actions'))
    assert cpu.dtype == gpu.dtype == np.float64 and api.dtype == native.dtype == np.float32
    assert all(array.shape == (65, 1) and np.isfinite(array).all() for array in (cpu, gpu, api, native))
    np.testing.assert_array_equal(api, cpu.astype(np.float32))
    native_error = float(np.max(np.abs(native.astype(np.float64) - api.astype(np.float64))))
    math_error = float(np.max(np.abs(math - cpu)))
    cross = float(np.max(np.abs(cpu - gpu)))
    assert native_error <= 2e-6 and max(math_error, cross) <= 2e-12
    for name, actual in [('cpu64_batch_actions_raw', cpu), ('gpu64_batch_actions_raw', gpu)]:
        assert np.max(np.abs(arrays[name] - actual)) <= 2e-12
    assert certificate['passed'] and certificate['source_model_sha256'] == manifest['model_sha256'] == sha(folder / model_file)
    assert certificate['source_actor_unchanged'] and certificate['algorithm'] == algorithm
    assert certificate['private_requests'] == certificate['real_orders'] == 0
    digest = precision.actor_digest(state)
    assert certificate['source_actor_sha256_before'] == certificate['source_actor_sha256_after'] == digest
    assert certificate['contract']['version'] == 'fixed-checkpoint-fp64-deterministic-inference-v2'
    for tag in ('cpu64_certificate', 'gpu64_certificate'):
        assert certificate[tag]['source_actor_sha256'] == digest
        assert certificate[tag]['promoted_actor_sha256'] == precision.actor_digest(state, True)
        assert certificate[tag]['promoted_roundtrip_exact'] and certificate[tag]['original_actor_unchanged']
    return {'passed': True, 'native_gpu32_daily_to_cpu64_max_error': native_error,
            'independent_raw_mathematical_error': math_error, 'cpu64_gpu64_raw_max_error': cross,
            'inference_registration_sha256': sha(folder / 'inference_registration.json')}


def verify_protocol(output):
    output = Path(output); check_helpers()
    p = read(output / 'protocol.json'); plan = p['plan']
    assert read(output / 'protocol_receipt.json')['protocol_sha256'] == sha(output / 'protocol.json')
    assert p['plan_sha256'] == sha(output / 'study_plan.json') and plan == read(output / 'study_plan.json')
    smoke = plan['role'] == 'diagnostic_smoke'
    assert plan['role'] in ('diagnostic_smoke', 'fixed_recipe_comparison')
    assert plan['seeds'] == ([3] if smoke else list(range(30)))
    assert plan['train'] == SPLITS['train'] and plan['validation'] == SPLITS['validation'] and plan['evaluation'] == SPLITS['evaluation']
    assert plan['steps'] == (1024 if smoke else 32768) and plan['episode_days'] == 32
    assert plan['parameters'] == {'learning_rate': .0003, 'gamma': .995, 'net_dims': [128, 128], 'batch_size': 128,
                                  'buffer_size': 100000, 'learning_starts': 512, 'tau': .005, 'critic_tau': .995}
    assert plan['primary'] == {'market': 'ethusdt10000', 'symbol': 'ETHUSDT', 'capital': 10000., 'filters': False}
    assert plan['secondary'] == {'market': 'ethfdusd200_transfer', 'symbol': 'ETHFDUSD', 'capital': 200., 'filters': True}
    assert plan['costs'] == COSTS and plan['training_costs'] == COSTS['base']
    assert plan['cash_floor'] == .05 and plan['max_asset_weight'] == .95 and plan['rebalance_band'] == .025 and plan['drawdown_penalty'] == .25
    assert not plan['protective_stop'] and not plan['parameter_search'] and not plan['seed_selection']
    assert plan['no_train_validation_merge'] and plan['test_year_already_observed'] and not plan['fresh_holdout']
    assert 'preserve native ModSAC target_entropy0' in plan['target_entropy_user_choice']
    assert plan['private_requests'] == plan['real_orders'] == 0 and not plan['production_deployment_authorized']
    assert p['vendor']['commit'] == '24228304867bdc80165de435a598ef90b1893598'
    metadata_revision = diagnostic_metadata_revision(output, p)
    for name, digest in p['source_sha256'].items():
        assert sha(output / 'frozen_source' / name) == digest
        # The diagnostic model is intentionally trained before this independent
        # checker is finished. Preserve that old audit snapshot; never exempt
        # a learning/inference/financial file or any formal-study audit source.
        exempt = smoke and (name == 'sac_runtime/modsac_usdt_audit.py' or
                            (metadata_revision is not None and name == 'sac_runtime/modsac_usdt_experiment.py'))
        if not exempt:
            assert sha(ROOT / name) == digest
    assert sha(ROOT / 'sac_runtime/modsac_model.py') == '0b8439e9cbfbd18330a13a769033b9bcf4e56416955aeb63ced861221c60f62a'
    assert p['dataset']['dataset_sha256'] == '415d74119995d2814d7cd900e01373ae059715e3b471748cebf744eb4c4ee705'
    assert sha(p['dataset']['path']) == p['dataset']['dataset_sha256']
    assert sha(Path(p['dataset']['path']).parent / 'manifest.json') == p['dataset']['manifest_sha256']
    assert sha(Path(p['fdusd_dataset']['directory']) / 'dataset.pkl.gz') == p['fdusd_dataset']['dataset_sha256']
    assert sha(Path(p['original_sac']['directory']) / 'protocol.json') == p['original_sac']['protocol_sha256']
    assert p['original_sac']['protocol_sha256'] == 'b803e41e8cd1f14907086d5e020b3e3bfbed443d65d56493e4174552623263c7'
    assert not p['original_sac']['retrained'] and not p['original_sac']['original_replay_available']
    for key in ('portable_usdt', 'portable_fdusd'):
        portable = p[key]
        assert sha(portable['path']) == portable['sha256']
        assert portable['index_preserved_without_new_rows'] and portable['missing_values_preserved'] and not portable['interpolation']
    return p


def audit_portable_identity(protocol):
    """Compare both exports with the immutable original data objects, including NaNs."""
    import pickle
    receipts = []
    for label, dataset_file, portable, symbol in (
            ('original_usdt', Path(protocol['dataset']['path']), protocol['portable_usdt'], 'ETHUSDT'),
            ('transfer_fdusd', Path(protocol['fdusd_dataset']['directory']) / 'dataset.pkl.gz', protocol['portable_fdusd'], 'ETHFDUSD')):
        with gzip.open(dataset_file, 'rb') as stream:
            original = pickle.load(stream)
        exported, _ = market_and_features(str(Path(portable['path']).resolve()))
        expected = pd.concat([original['hourly_' + name][symbol].rename(name)
                              for name in ('open', 'high', 'low', 'close', 'volume')], axis=1)
        assert exported.index.equals(expected.index)
        np.testing.assert_array_equal(exported.to_numpy(), expected.to_numpy())
        assert len(exported) == portable['rows']
        receipts.append({'source': label, 'rows': len(expected), 'missing_cells': int(expected.isna().sum().sum()),
                         'dataset_sha256': sha(dataset_file), 'portable_sha256': sha(portable['path']),
                         'all_original_values_and_missing_cells_equal': True})
    return receipts


def audit_model(task):
    output, algorithm, seed = task; output = Path(output)
    p = read(output / 'protocol.json'); folder = output / 'models' / algorithm / f'seed{seed}'
    manifest, record, complete = (read(folder / name) for name in ('manifest.json', 'record.json', 'complete.json'))
    assert complete['passed'] and complete['model_sha256'] == manifest['model_sha256'] == record['model_sha256']
    assert sha(folder / manifest['model_file']) == manifest['model_sha256']
    assert sha(folder / 'manifest.json') == complete['manifest_sha256'] == record['manifest_sha256']
    assert manifest['protocol_sha256'] == sha(output / 'protocol.json')
    assert manifest['algorithm'] == algorithm and manifest['seed'] == seed and manifest['trained_symbol'] == 'ETHUSDT'
    assert manifest['capital'] == 10000 and manifest['training'] == SPLITS['train']
    assert manifest['private_requests'] == manifest['real_orders'] == 0
    assert manifest['new_training'] == (algorithm == 'modsac') and manifest['original_checkpoint_reused'] == (algorithm == 'sac')
    assert pd.Timestamp(record['maximum_input_hour']) == pd.Timestamp(SPLITS['train'][1]) - pd.Timedelta(hours=1)
    device = record['device']
    assert device['pid'] == record['pid'] and device['fresh_interpreter_per_job']
    assert device['actual_gpu_uuid'] == device['requested_gpu_uuid'] and device['torch_device_uuid'] in device['actual_gpu_uuid']
    market, ten = market_and_features(str(Path(p['portable_usdt']['path']).resolve()))
    quality, eligible = quality_and_starts(market, ten)
    assert quality['eligible_dates_sha256'] == p['eligible_dates_sha256']
    for key, value in quality.items():
        if key != 'eligible_dates_sha256': assert value == record['training_window_quality'][key] == p['training_window_quality'][key]
    steps = p['plan']['steps'] if algorithm == 'modsac' else 32768
    assert manifest['steps'] == steps
    completed = check_episodes(record['training_episodes'], eligible, steps)
    parity = check_parity(folder, algorithm, manifest['model_file'], manifest)
    trace_result, replay_result = None, None
    if algorithm == 'modsac':
        import torch
        checkpoint = torch.load(folder / manifest['model_file'], map_location='cpu', weights_only=True)
        assert checkpoint['seed'] == seed and checkpoint['experiment_identity']['protocol_sha256'] == sha(output / 'protocol.json')
        assert checkpoint['experiment_identity']['trained_symbol'] == 'ETHUSDT'
        assert checkpoint['parameters'] == manifest['parameters'] == p['plan']['parameters']
        assert checkpoint['training_episodes'] == record['training_episodes']
        replay_result = check_mod_replay(checkpoint, record, market, ten, completed, steps)
        with gzip.open(folder / 'update_trace.jsonl.gz', 'rt', encoding='utf-8') as stream:
            rows = [json.loads(line) for line in stream]
        assert len(rows) == steps - 512
        trace_result = core.adaptive_trace_audit(rows, .995, 512)
        assert trace_result['actor_updates'] == record['counters']['actor_updates']
        assert trace_result['alpha_updates'] == record['counters']['entropy_updates']
        near(trace_result['final_ema'], record['counters']['critic_value'], 1e-10)
        assert trace_result['lambda_nonconstant'] and trace_result['actor_skips'] > 0
        native = read(folder / 'native_training_record.json')
        assert native['trace_sha256'] == sha(folder / 'update_trace.jsonl.gz') and native['counters'] == record['counters']
        with np.load(folder / 'action_parity.npz', allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays['observations_float32'], np.asarray(native['parity_observations'], dtype=np.float32))
        for tag in ('actor', 'critic', 'entropy'):
            observed = sum((row.get(tag + '_grad_norm') or 0) > 0 for row in rows)
            assert observed > 0 and record['counters']['gradient_nonzero_steps'][tag] == observed
    else:
        source = p['original_sac']['models'][str(seed)]; original = Path(source['directory'])
        for local, prior, key in [('model.zip', original / 'checkpoint/model.zip', 'model_sha256'),
                                  ('original_manifest.json', original / 'checkpoint/single_pair_model.json', 'manifest_sha256'),
                                  ('original_record.json', original / 'record.json', 'record_sha256')]:
            assert sha(folder / local) == sha(prior) == source[key]
        archived = read(folder / 'original_manifest.json'); old_record = read(folder / 'original_record.json')
        assert archived['symbol'] == old_record['symbol'] == 'ETHUSDT' and archived['seed'] == old_record['seed'] == seed
        assert archived['parameter_sha256'] == manifest['parameter_sha256']
        assert old_record['training']['counters'] == record['counters']
        assert old_record['training']['training_episode_history'] == record['training_episodes']
        recipe = archived['recipe']
        assert recipe == manifest['parameters']
        assert recipe['learning_rate'] == .0003 and recipe['gamma'] == .995 and recipe['policy_kwargs'] == {'net_arch': [128, 128]}
        assert recipe['batch_size'] == 128 and recipe['learning_starts'] == 512 and recipe['buffer_size'] == 100000
        assert recipe['tau'] == .005 and recipe['gradient_steps'] == recipe['train_freq'] == 1 and recipe['ent_coef'] == 'auto'
        assert record['counters']['environment_steps'] == old_record['training']['actual_steps'] == 32768
        assert record['counters']['optimizer_steps'] == {'actor': 32256, 'critic': 32256, 'entropy': 32256}
        import zipfile
        with zipfile.ZipFile(folder / 'model.zip') as archive:
            saved = json.loads(archive.read('data'))
            assert saved['target_entropy'] == -1 and saved['num_timesteps'] == 32768 and saved['_n_updates'] == 32256
    return {'passed': True, 'algorithm': algorithm, 'seed': seed, 'new_training': algorithm == 'modsac',
            'trained_symbol': 'ETHUSDT', 'capital': 10000., 'environment_steps': steps, 'complete_episodes': len(completed),
            'completed_episode_schedule': [(episode['start'], episode['end_exclusive']) for episode in completed],
            'episode_schedule_sha256': core.canonical([(episode['start'], episode['end_exclusive']) for episode in completed]),
            'model_sha256': manifest['model_sha256'], 'manifest_sha256': sha(folder / 'manifest.json'),
            'record_sha256': sha(folder / 'record.json'), 'trace': trace_result, 'replay': replay_result,
            'archived_replay_not_reaudited': algorithm == 'sac', 'precision': parity, 'device': device,
            'actor_updates': record['counters']['actor_updates'] if algorithm == 'modsac' else record['counters']['optimizer_steps']['actor'],
            'critic_updates': steps - 512, 'alpha_updates': steps - 512,
            'cpu_gpu_action_max_error': parity['native_gpu32_daily_to_cpu64_max_error'],
            'parity_arrays_sha256': sha(folder / 'action_parity.npz'),
            'trace_sha256': sha(folder / 'update_trace.jsonl.gz') if algorithm == 'modsac' else None,
            'native_record_sha256': sha(folder / 'native_training_record.json') if algorithm == 'modsac' else None}


def study_matrix(protocol):
    if protocol['plan']['role'] != 'diagnostic_smoke':
        return expected_matrix()
    return {f'{market}__{algorithm}__seed3__smoke_validation__{scenario}':
            {'market': market, 'algorithm': algorithm, 'seed': 3, 'window_id': 'smoke_validation', 'scenario': scenario,
             'start': SPLITS['validation'][0], 'end_exclusive': '2025-01-04T00:00:00Z', **definition}
            for market, definition in MARKETS.items() for algorithm in ('sac', 'modsac') for scenario in COSTS}


def audit_case(task):
    output, run_id, expected = task; output = Path(output)
    p = read(output / 'protocol.json'); directory = output / 'accounts' / run_id
    folder = output / 'models' / expected['algorithm'] / f"seed{expected['seed']}"
    manifest = read(folder / 'manifest.json')
    summary, meta, repeat, execution, actions = (read(directory / name) for name in
                                                ('summary.json', 'metadata.json', 'repeat_audit.json', 'execution.json', 'actions.json'))
    for key in ('market', 'algorithm', 'seed', 'scenario', 'window_id'):
        assert summary[key] == expected[key]
    assert summary['run_id'] == run_id
    assert pd.Timestamp(summary['start']) == pd.Timestamp(expected['start'])
    assert pd.Timestamp(summary['end_exclusive']) == pd.Timestamp(expected['end_exclusive'])
    assert summary['initial_capital'] == expected['capital'] and summary['quote'] == expected['quote']
    assert summary['trained_symbol'] == meta['trained_symbol'] == 'ETHUSDT'
    assert summary['evaluation_symbol'] == meta['evaluation_symbol'] == meta['pair'] == expected['symbol']
    assert summary['filters_enabled'] == expected['filters'] and not summary['protective_stop'] and not summary['training_performed']
    assert not meta['protective_stop'] and not meta['training_performed'] and not meta['source_identity_changed']
    assert meta['transfer'] == (expected['symbol'] == 'ETHFDUSD')
    if p['plan']['role'] != 'diagnostic_smoke' or (output / 'diagnostic_metadata_revision.json').exists():
        assert meta['native_usdt_checkpoint_reused'] == expected['filters']
        assert meta['checkpoint_reused_from_original'] == (expected['algorithm'] == 'sac')
    assert not meta.get('risk_locked', False)
    assert meta['cash_symbol'] == expected['quote'] and meta['observation_dim'] == 13 and meta['action_dim'] == 1
    assert meta['cash_floor_target'] == .05 and meta['max_asset_weight_target'] == .95
    assert meta['rebalance_band'] == .025 and meta['drawdown_penalty'] == .25 and not meta['bnb_fee_discount']
    if expected['filters']:
        assert meta['filters_enabled'] and meta['filter_assumptions'] == {'step_size': '0.0001', 'min_qty': '0.0001', 'min_notional': '5', 'tick_size': '0.01'}
    else:
        assert meta['quantity_model'] == 'fractional units; no historical exchange lot/minimum reconstruction'
    assert summary['model_sha256'] == manifest['model_sha256'] == sha(folder / manifest['model_file'])
    assert summary['model_manifest_sha256'] == sha(folder / 'manifest.json')
    assert execution['passed'] and execution['model_sha256'] == manifest['model_sha256'] and execution['model_identity'] == manifest
    assert execution['counters_before'] == execution['counters_after']
    assert not execution['training_performed'] and not execution['gpu_initialized']
    assert execution['private_requests'] == execution['real_orders'] == 0
    assert repeat['passed'] and repeat['passes'] == 2 and repeat['actions_equal']
    fingerprints = repeat['fingerprints']
    assert fingerprints == read(directory / 'fingerprints.json')
    assert hashlib.sha256(gzip.decompress((directory / 'equity_1h.csv.gz').read_bytes())).hexdigest() == fingerprints['equity']
    for key, filename in [('fills', 'fills.csv'), ('weights', 'weights.csv'), ('boundary_equity', 'boundary_equity.csv')]:
        assert sha(directory / filename) == fingerprints[key]
    portable = p['portable_usdt' if expected['symbol'] == 'ETHUSDT' else 'portable_fdusd']
    market, ten = market_and_features(str(Path(portable['path']).resolve()))
    equity = pd.read_csv(directory / 'equity_1h.csv.gz', float_precision='round_trip')
    fills = pd.read_csv(directory / 'fills.csv', float_precision='round_trip')
    costs = COSTS[expected['scenario']]
    near(meta['fee_rate'], costs['fee']); near(meta['slippage'], costs['slippage'])
    result, own, peaks = financial_replay(market, equity, fills, expected['start'], expected['end_exclusive'],
                                         costs, expected['symbol'], expected['capital'], expected['filters'])
    for key in ('net_return', 'max_drawdown', 'final_equity', 'final_cash', 'final_base_value', 'fees', 'slippage_cost',
                'total_notional', 'turnover', 'net_liquidation_equity', 'net_liquidation_return'):
        near(summary[key], result[key])
    assert summary['fills'] == result['fills'] and summary['observed_hours'] == result['observed_hours']
    if result['sharpe_daily'] is None: assert summary['sharpe_daily'] is None
    else: near(summary['sharpe_daily'], result['sharpe_daily'])
    exposure = float(np.mean(own[:, 3] / own[:, 0])); near(summary['average_exposure'], exposure)
    observations = core.observation_audit(ten, actions, expected['start'], expected['end_exclusive'], own, peaks)
    quantities = check_primary_quantities(market, actions, fills, own, costs) if not expected['filters'] else None
    state = precision.checkpoint_actor(str(folder / manifest['model_file']), expected['algorithm'])
    expected_actions = precision.mathematical_actor(state, expected['algorithm'],
                                                   np.asarray([row['observation'] for row in actions], dtype=np.float32)).astype(np.float32)
    actual_actions = np.asarray([row['action'] for row in actions], dtype=np.float32)
    action_error = float(np.max(np.abs(expected_actions.astype(np.float64) - actual_actions.astype(np.float64))))
    assert action_error <= 2e-7
    certificate = execution['uniform_inference']
    assert certificate['source_actor_sha256'] == precision.actor_digest(state)
    assert certificate['promoted_actor_sha256'] == precision.actor_digest(state, True)
    assert certificate['promoted_roundtrip_exact'] and certificate['original_actor_unchanged']
    assert certificate['contract']['version'] == 'fixed-checkpoint-fp64-deterministic-inference-v2'
    daily = pd.read_csv(directory / 'daily_equity.csv', float_precision='round_trip')
    daily_nav = np.r_[expected['capital'], own[23::24, 0]]
    daily_dd = np.r_[0., own[23::24, 0] / peaks[23::24] - 1]
    assert pd.DatetimeIndex(pd.to_datetime(daily.timestamp, utc=True)).equals(pd.date_range(expected['start'], expected['end_exclusive'], freq='D'))
    np.testing.assert_allclose(daily.equity, daily_nav, atol=1e-7, rtol=1e-10)
    np.testing.assert_allclose(daily.net_return, daily_nav / expected['capital'] - 1, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(daily.drawdown, daily_dd, atol=1e-10, rtol=1e-10)
    ends = {}
    for timestamp, value in zip(pd.to_datetime(equity.timestamp, utc=True), own[:, 0]):
        ends[timestamp.strftime('%Y-%m')] = value
    monthly = pd.read_csv(directory / 'monthly_returns.csv', float_precision='round_trip')
    assert monthly.month.tolist() == list(ends)
    values = np.asarray(list(ends.values()))
    np.testing.assert_allclose(monthly['return'], values / np.r_[expected['capital'], values[:-1]] - 1, atol=1e-10, rtol=1e-10)
    return {'run_id': run_id, 'passed': True, **{key: expected[key] for key in ('market', 'algorithm', 'seed', 'window_id', 'scenario')},
            **result, **observations, 'average_exposure': exposure, 'zero_fills': len(fills) == 0,
            'trained_symbol': 'ETHUSDT', 'evaluation_symbol': expected['symbol'], 'initial_capital': expected['capital'],
            'fractional_order_check': quantities, 'independent_action_api_max_error': action_error,
            'summary_sha256': sha(directory / 'summary.json'), 'execution_sha256': sha(directory / 'execution.json')}


def audit_study(output, phase, workers=20):
    output = Path(output).resolve(); protocol = verify_protocol(output); smoke = protocol['plan']['role'] == 'diagnostic_smoke'
    common = {'at': datetime.now(timezone.utc).isoformat(), 'passed': True, 'phase': phase,
              'protocol_sha256': sha(output / 'protocol.json'), 'auditor_source_sha256': sha(__file__),
              'immutable_helper_sha256': HELPERS, 'private_requests': 0, 'economic_requests': 0,
              'diagnostic_only': smoke, 'audit_source_completed_after_diagnostic_model_only': smoke,
              'fresh_holdout': False, 'live_authorization': False}
    if (output / 'diagnostic_metadata_revision.json').exists():
        common['diagnostic_metadata_revision'] = diagnostic_metadata_revision(output, protocol)
    if phase == 'preflight':
        portable = audit_portable_identity(protocol)
        data = audit_data(protocol['portable_usdt']['path'], protocol['portable_fdusd']['path'])
        assert data['training_quality']['eligible_dates_sha256'] == protocol['eligible_dates_sha256']
        for key, value in data['training_quality'].items():
            if key != 'eligible_dates_sha256': assert protocol['training_window_quality'][key] == value
        receipt = {**common, 'data': data, 'portable_identity': portable, 'models': 0, 'cases': 0}
    else:
        definitions = [(str(output), algorithm, seed) for algorithm in ('sac', 'modsac') for seed in protocol['plan']['seeds']]
        if phase in ('training', 'smoke'):
            with ProcessPoolExecutor(max_workers=min(workers, len(definitions))) as pool:
                models = list(pool.map(audit_model, definitions))
        else:
            previous = read(output / 'independent_training_audit.json')
            assert previous['passed'] and previous['protocol_sha256'] == common['protocol_sha256']
            assert previous['auditor_source_sha256'] == common['auditor_source_sha256']
            models = previous['model_checks']
            assert {(row['algorithm'], row['seed']) for row in models} == {(a, s) for _, a, s in definitions}
            for row in models:
                folder = output / 'models' / row['algorithm'] / f"seed{row['seed']}"
                manifest = read(folder / 'manifest.json')
                assert sha(folder / manifest['model_file']) == row['model_sha256']
                assert sha(folder / 'manifest.json') == row['manifest_sha256'] and sha(folder / 'record.json') == row['record_sha256']
                assert sha(folder / 'action_parity.npz') == row['parity_arrays_sha256']
                assert sha(folder / 'inference_registration.json') == row['precision']['inference_registration_sha256']
                if row['algorithm'] == 'modsac':
                    assert sha(folder / 'update_trace.jsonl.gz') == row['trace_sha256']
                    assert sha(folder / 'native_training_record.json') == row['native_record_sha256']
        paired = []
        for seed in protocol['plan']['seeds']:
            a = next(row for row in models if row['algorithm'] == 'sac' and row['seed'] == seed)
            b = next(row for row in models if row['algorithm'] == 'modsac' and row['seed'] == seed)
            assert b['completed_episode_schedule'] == a['completed_episode_schedule'][:len(b['completed_episode_schedule'])]
            paired.append({'seed': seed, 'completed_calendar_equal': True, 'compared_complete_episodes': b['complete_episodes']})
        assert len({row['device']['pid'] for row in models}) == len(models), 'Every GPU task requires a fresh process'
        receipt = {**common, 'models': len(models), 'new_trained_models': sum(row['new_training'] for row in models),
                   'reused_sac_models': sum(not row['new_training'] for row in models),
                   'model_checks': models, 'paired_training_episodes': paired,
                   'archived_sac_replay_not_available_or_claimed': True, 'cases': 0, 'accounts': 0}
        if phase in ('final', 'smoke'):
            expected = study_matrix(protocol); summaries = read(output / 'summary.json')
            assert len(summaries) == len(expected) and {row['run_id'] for row in summaries} == set(expected)
            with ProcessPoolExecutor(max_workers=min(workers, len(expected))) as pool:
                cases = list(pool.map(audit_case, [(str(output), run_id, wanted) for run_id, wanted in expected.items()]))
            summary_map = {row['run_id']: row for row in summaries}
            for case in cases:
                original = read(output / 'accounts' / case['run_id'] / 'summary.json')
                assert summary_map[case['run_id']] == original
            statistics = []
            for market, window, scenario, algorithm in sorted({(row['market'], row['window_id'], row['scenario'], row['algorithm']) for row in cases}):
                group = [row for row in cases if (row['market'], row['window_id'], row['scenario'], row['algorithm']) == (market, window, scenario, algorithm)]
                assert {row['seed'] for row in group} == set(protocol['plan']['seeds'])
                statistics.append({'market': market, 'window_id': window, 'scenario': scenario, 'algorithm': algorithm,
                                   **core.stability(group), 'zero_fill_models': sum(row['zero_fills'] for row in group),
                                   'median_average_exposure': float(np.median([row['average_exposure'] for row in group]))})
            receipt.update(cases=len(cases), accounts=len(cases), case_checks=cases, stability=statistics,
                           summary_sha256=sha(output / 'summary.json'),
                           maximum_equity_absolute_error=max(row['maximum_equity_absolute_error'] for row in cases),
                           maximum_observation_absolute_error=max(row['maximum_observation_absolute_error'] for row in cases),
                           maximum_action_math_absolute_error=max(row['independent_action_api_max_error'] for row in cases))
    write_new(output / f'independent_{phase}_audit.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('preflight', 'training', 'final', 'smoke'), required=True)
    parser.add_argument('--workers', type=int, default=20)
    args = parser.parse_args()
    result = audit_study(args.output, args.phase, args.workers)
    print(json.dumps({key: value for key, value in result.items() if key not in ('model_checks', 'case_checks', 'stability')}, allow_nan=False))
