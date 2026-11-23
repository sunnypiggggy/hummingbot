"""Offline V22 threshold counterfactual using the original gate and execution engines."""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from backtest_v22_365d import STRUCTURE, save_csv, write_json
import backtest_grid_v22_recovery_counters_2026 as grid
from grid_v22_recovery_ablation import CounterState, rollover
from prepare_v22_365d_inputs import validate, sha
from replay_v22_365d import dca_replay, metric
import xgboost_long_risk_gate_v22 as v22


ROOT = Path(__file__).resolve().parents[1]
RULES = ('ge', 'gt')
EPISODE_COLUMNS = [
    'rule', 'strategy', 'pair', 'signal_pair', 'enter_ts', 'recover_ts', 'enter_source',
    'left_censored', 'right_censored', 'episode_price_return_pct', 'episode_price_direction',
    'episode_worst_low_pct', 'episode_best_high_pct', 'v22_sell_fills',
    'v22_sell_notional_quote', 'v22_sell_cost_quote',
]
WINDOWS = {
    'annual': ('2025-10-17', '2026-10-17'),
    'holdout': ('2026-10-17', '2026-11-14'),
}


def unix(value):
    return int(pd.to_datetime(value, utc=True).timestamp())


def gate_inputs(probability, threshold, rule):
    """Modify only exact equality presented to the production >= comparison."""
    if rule not in RULES or not (0 <= probability <= 1 and 0 <= threshold <= 1):
        raise ValueError('invalid probability, threshold or comparison rule')
    if rule == 'gt' and probability == threshold:
        if threshold == 1:
            return math.nextafter(probability, 0), threshold
        return probability, math.nextafter(threshold, 1)
    return probability, threshold


def load_predictions(paths, start, end):
    # The default pandas float parser can turn equal scores one ULP apart.
    frames = [pd.read_csv(path, float_precision='round_trip') for path in paths]
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.loc[frame.signal_ts < end].sort_values(['pair', 'signal_ts'])
    if set(frame.pair) != set(v22.PAIRS):
        raise ValueError('both FDUSD signal pairs are required')
    first = int(frame.signal_ts.min())
    if first > start - 7 * 86400:
        raise ValueError('at least one complete week of continuous gate warmup required')
    expected = np.arange(first, end, 3600)
    for pair, part in frame.groupby('pair'):
        if not np.array_equal(part.signal_ts.to_numpy(), expected):
            raise ValueError(f'{pair}: missing, duplicate, or unaligned hourly signal')
        if not ((part.signal_ts >= part.week_start) & (part.signal_ts < part.week_start + 7 * 86400)).all():
            raise ValueError(f'{pair}: prediction outside its fold')
        changes = part.week_start.ne(part.week_start.shift()).to_numpy()
        if not np.array_equal(changes, part.fold.ne(part.fold.shift()).to_numpy()):
            raise ValueError(f'{pair}: inconsistent fold rollover')
        if not np.all(np.diff(part.week_start.to_numpy()[changes]) == 7 * 86400):
            raise ValueError(f'{pair}: non-contiguous model weeks')
        if not part.groupby('week_start').threshold.nunique().eq(1).all():
            raise ValueError(f'{pair}: multiple thresholds within one model week')
        if not np.array_equal(part.last_complete_4h_ts, part.signal_ts // 14400 * 14400):
            raise ValueError(f'{pair}: missing or misaligned completed 4h structure')
        if not np.isfinite(part[[*STRUCTURE, 'threshold', 'probability']]).all().all():
            raise ValueError(f'{pair}: incomplete model evidence')
    return frame


def gate_rows(part, rule):
    state = CounterState()
    pair = part.pair.iloc[0]
    config = v22.GATES[pair]
    recent = deque(maxlen=config.entry_bars)
    # Keep all live arming chains; a tie-assisted refresh does not invalidate
    # a previous strictly-above chain whose 48-hour arm is still valid.
    arms = deque()
    for row in part.itertuples(index=False):
        ts, fold = int(row.signal_ts), int(row.fold)
        probability, threshold = float(row.probability), float(row.threshold)
        effective_p, effective_t = gate_inputs(probability, threshold, rule)
        gate = state.gate
        if state.fold != fold and not gate.active:
            recent.clear()
            arms.clear()
        rollover(state, fold, int(row.week_start))
        eligible = gate.entry_evidence_not_before is None or ts > gate.entry_evidence_not_before
        qualifies = effective_p >= effective_t
        tie = probability == threshold
        if eligible and qualifies:
            recent.append((ts, tie))
        else:
            recent.clear()
        while arms and arms[0][0] + config.arm_hours * 3600 < ts:
            arms.popleft()
        refresh = not gate.active and len(recent) == config.entry_bars
        if refresh:
            arms.append((ts, recent[0][0], 'tie_assisted' if any(tied for _, tied in recent) else 'strict'))
        state.gate, snapshot = v22.advance_gate(
            pair=pair, probability=effective_p, entry_threshold=effective_t, signal_ts=ts,
            last_complete_4h_ts=int(row.last_complete_4h_ts),
            structure=tuple(float(getattr(row, k)) for k in STRUCTURE), state=gate)
        # Above, only the threshold==1 equality case needs a substitute score.
        state.gate.probability_history[-1] = (ts, probability)
        transition = snapshot['transition']
        enter_source = ''
        if transition == 'enter':
            if not arms:
                raise AssertionError('Risk-Off entered without any live identified candidate')
            sources = {entry[2] for entry in arms}
            enter_source = 'mixed' if len(sources) == 2 else next(iter(sources))
        yield dict(pair=pair, signal_ts=ts, rule=rule, fold=fold, provenance=row.provenance,
                   probability=probability, threshold=threshold, tie=tie, qualifies=qualifies,
                   entry_eligible=eligible, candidate_refreshed=refresh,
                   candidate_start_ts=arms[-1][1] if refresh else None,
                   candidate_source=arms[-1][2] if refresh else '',
                   risk_off=state.gate.active, transition=transition, enter_source=enter_source,
                   structure_confirmed=snapshot['entry_structure_confirmed'])
        if transition == 'recover':
            recent.clear()
            arms.clear()


def market_inputs(directory, manifest, start, end):
    metadata = json.loads(manifest.read_text(encoding='utf-8-sig'))
    filters = {pair: {k: float(v) for k, v in values.items()} for pair, values in metadata['filters'].items()}
    source_manifest = directory / 'market_data_manifest.json'
    evidence = {}
    if source_manifest.is_file():
        market = json.loads(source_manifest.read_text(encoding='utf-8-sig'))
        evidence = {entry['pair']: entry['sha256'] for entry in market.get('evidence', [])}
    candles, hashes = {}, {}
    for pair in (*v22.PAIRS, 'BTC-USDT', 'ETH-USDT'):
        name = f'binance_{pair}_5m.csv' if pair.endswith('FDUSD') else f"{pair.replace('-', '')}_5m.csv"
        path = directory / name
        hashes[name] = sha(path)
        if evidence and evidence.get(pair) != hashes[name]:
            raise ValueError(f'{pair}: candle hash differs from source manifest')
        # Keep the market-price parsing used in the archived annual replay.
        frame = pd.read_csv(path)
        selected = frame.loc[(frame.timestamp >= start) & (frame.timestamp < end)].reset_index(drop=True)
        validate(selected, start, end)
        candles[pair] = selected
    return candles, filters, hashes


def execution_metrics(strategy, rule, curve, fills, events, books):
    grid_mode = strategy == 'Grid'
    reserve, initial = (20., 200.) if grid_mode else (0., 190.)
    results = []
    for pair, book in books.items():
        part = curve.loc[curve.pair == pair]
        results.append(metric(strategy, pair, rule, part, fills, events, initial,
                              book.submitted if grid_mode else book.orders_placed,
                              None if grid_mode else book.rounds))
    shared = curve.groupby('ts').agg(equity=('equity', 'sum'), risk_off=('risk_off', 'any')).reset_index()
    shared.equity += reserve
    pooled_trades, pooled_events = fills.assign(pair='PORTFOLIO'), events.assign(pair='PORTFOLIO')
    results.append(metric(strategy, 'PORTFOLIO', rule, shared, pooled_trades, pooled_events,
                          initial * len(books) + reserve, sum(r['placed_orders'] for r in results),
                          None if grid_mode else sum(r['completed_rounds'] for r in results)))
    for r in results:
        subset = fills if r['pair'] == 'PORTFOLIO' else fills[fills.pair == r['pair']]
        exits = subset.loc[subset.reason.eq('V22_RISK_OFF') & subset.side.eq('SELL')]
        r['v22_exit_sell_fills'] = len(exits)
        r['v22_exit_notional_quote'] = float(exits.notional.sum())
        r['v22_exit_fees_quote'] = float(exits.fee.sum())
        r['v22_exit_slippage_quote'] = float(exits.slippage_cost.sum())
        r['rule'] = r.pop('scenario')
    return results


def episodes(signals, candles, fills, start, end):
    """Mark censored signal episodes; attach real simulated sell fills and direction."""
    rows = []
    for (rule, pair), group in signals.groupby(['rule', 'pair']):
        events = group[group.transition.isin(['enter', 'recover'])]
        entries = events[events.transition == 'enter']
        recoveries = events.loc[events.transition == 'recover', 'signal_ts'].to_numpy()
        for entry in entries.itertuples(index=False):
            t0 = entry.signal_ts + 300
            idx = np.searchsorted(recoveries, entry.signal_ts, side='right')
            recovered = int(recoveries[idx]) if idx < len(recoveries) else None
            t1 = recovered + 300 if recovered is not None else end
            if t1 <= start or t0 >= end:
                continue
            for strategy, market in [('Grid', pair), ('DCA', pair.replace('FDUSD', 'USDT'))]:
                bars = candles[market]
                interval = bars.loc[(bars.timestamp >= max(t0, start)) & (bars.timestamp < min(t1, end))]
                finish = bars.loc[bars.timestamp == t1, 'open']
                complete = t0 >= start and recovered is not None and not finish.empty
                price = float(interval.open.iloc[0])
                ret = 100 * (float(finish.iloc[0]) / price - 1) if complete else None
                direction = None
                if complete:
                    direction = 'rebound' if ret > 0 else 'decline' if ret < 0 else 'flat'
                sold = fills.loc[(fills.strategy == strategy) & (fills.pair == market) & (fills.rule == rule)
                                 & fills.reason.eq('V22_RISK_OFF') & fills.side.eq('SELL')
                                 & (fills.ts >= max(start,t0)) & (fills.ts < min(t1,end))]
                rows.append(dict(rule=rule, strategy=strategy, pair=market, signal_pair=pair,
                                 enter_ts=entry.signal_ts, recover_ts=recovered, enter_source=entry.enter_source,
                                 left_censored=t0 < start, right_censored=t1 >= end,
                                 episode_price_return_pct=ret, episode_price_direction=direction,
                                 episode_worst_low_pct=100*(interval.low.min()/price-1) if complete else None,
                                 episode_best_high_pct=100*(interval.high.max()/price-1) if complete else None,
                                 v22_sell_fills=len(sold), v22_sell_notional_quote=sold.notional.sum(),
                                 v22_sell_cost_quote=(sold.fee+sold.slippage_cost).sum()))
    return pd.DataFrame(rows, columns=EPISODE_COLUMNS)


def archive_parity(signals, summary, archive):
    base = pd.read_csv(archive/'hourly_signals.csv.gz', usecols=['pair','signal_ts','risk_off','transition'])
    replay = signals.loc[signals.rule == 'ge', base.columns]
    pd.testing.assert_frame_equal(base.sort_values(['pair','signal_ts']).reset_index(drop=True),
                                  replay.sort_values(['pair','signal_ts']).reset_index(drop=True),check_dtype=False)
    expected = pd.read_csv(archive/'summary.csv').query("scenario == 'with_v22'").set_index(['strategy','pair'])
    actual = summary.query("rule == 'ge' and pair != 'PORTFOLIO'").set_index(['strategy','pair']).loc[expected.index]
    fields = ['final_equity','net_pnl_quote','max_drawdown_pct','fills','fees_quote','slippage_quote',
              'exits','reentries','risk_off_hours','placed_orders']
    np.testing.assert_allclose(actual[fields], expected[fields], rtol=0, atol=1e-9)
    return {'hourly_states_and_transitions': len(base), 'economic_series': len(expected), 'fields': fields}


def run(paths, inputs, manifest, output, start, end, reference=None):
    if start >= end or start % 3600 or end % 3600:
        raise ValueError('use a nonempty UTC-hour-aligned window')
    output.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary)
        replay(paths, inputs, manifest, staging, start, end, reference)
        for artifact in sorted(staging.iterdir(), key=lambda p: p.name == 'manifest.json'):
            artifact.replace(output / artifact.name)


def replay(paths, inputs, manifest, output, start, end, reference):
    predictions = load_predictions(paths,start,end)
    candles, filters, candle_hashes = market_inputs(inputs,manifest,start,end)
    signals = pd.DataFrame(row for rule in RULES for _,group in predictions.groupby('pair')
                           for row in gate_rows(group,rule))
    save_csv(output/'signals.csv.gz',signals)
    rows, trades, log, days = [], [], [], []
    for rule in RULES:
        selected = signals.loc[signals.rule == rule].assign(arm=rule)
        for strategy in ('Grid','DCA'):
            if strategy == 'Grid':
                frames = {p:candles[p] for p in v22.PAIRS}
                curve,fills,events,books = grid.replay_grid(frames,selected,filters,rule,start,end)
            else:
                frames = {p:candles[p] for p in ('BTC-USDT','ETH-USDT')}
                curve,fills,events,books = dca_replay(frames,selected,filters,'with_v22')
            if fills.empty:
                fills = fills.reindex(columns=['pair','ts','reason','side','notional','fee','slippage_cost','kind'])
            if events.empty:
                events = events.reindex(columns=['pair','ts','kind','reason'])
            rows.extend(execution_metrics(strategy,rule,curve,fills,events,books))
            trades.append(fills.assign(strategy=strategy,rule=rule))
            log.append(events.assign(strategy=strategy,rule=rule))
            daily = curve.loc[(curve.ts % 86400 == 0) | (curve.ts == end),['pair','ts','equity']]
            days.append(daily.assign(strategy=strategy,rule=rule))
    summary, fills, events = pd.DataFrame(rows), pd.concat(trades,ignore_index=True), pd.concat(log,ignore_index=True)
    save_csv(output/'summary.csv',summary)
    save_csv(output/'fills.csv.gz',fills)
    save_csv(output/'events.csv.gz',events)
    save_csv(output/'daily_equity.csv',pd.concat(days,ignore_index=True))
    save_csv(output/'episodes.csv',episodes(signals,candles,fills,start,end))
    scored = signals.loc[(signals.signal_ts >= start) & (signals.signal_ts < end)]
    stats = (scored.assign(strict_refresh=scored.candidate_source.eq('strict'),
                           tie_refresh=scored.candidate_source.eq('tie_assisted'),
                           entered=scored.transition.eq('enter'),
                           entered_ties_only=scored.enter_source.eq('tie_assisted'),
                           entered_mixed=scored.enter_source.eq('mixed'),
                           entered_strict_only=scored.enter_source.eq('strict'))
             .groupby(['rule','pair'])[['tie','qualifies','candidate_refreshed','strict_refresh','tie_refresh',
                                        'entered','entered_ties_only','entered_mixed','entered_strict_only','risk_off']]
             .sum().reset_index())
    save_csv(output/'funnel.csv',stats)
    verification = archive_parity(signals,summary,reference) if reference else None
    dependencies = ('xgboost_long_risk_gate_v22.py', 'grid_v22_recovery_ablation.py',
                    'replay_v22_365d.py', 'backtest_grid_v22_recovery_counters_2026.py',
                    'backtest_v22_365d.py', 'prepare_v22_365d_inputs.py', 'grid_live_common.py')
    write_json(output/'manifest.json',dict(start=start,end_exclusive=end,
               gate_warmup_start=int(predictions.signal_ts.min()),offline_only=True,
               entry_compare=['>=','>'],capital_reset_at_window_start=True,
               score_files=[{'path':str(p),'sha256':sha(p)} for p in paths],
               filter_manifest_sha256=sha(manifest),candle_sha256=candle_hashes,
               research_code_sha256=sha(Path(__file__)),archived_parity=verification,
               replay_dependency_sha256={name:sha(ROOT/'scripts'/name) for name in dependencies},
               artifacts={p.name:sha(p) for p in sorted(output.iterdir()) if p.is_file()},
               risk_off_hours_portfolio='at least one pair gated',quote_reserve={'Grid':20,'DCA':0},
               completed_episode_price_return='from first usable open (+5m) to recovery usable open; excludes fees, distinct from PnL',
               tie_source='active confirmed consecutive-score chains containing >=1 tie; mixed = both strict and tie chains still live'))
    print(summary[['strategy','pair','rule','net_pnl_quote','max_drawdown_pct','v22_exit_sell_fills']].to_string(index=False),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions',nargs='+',type=Path,required=True)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--filters',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--window',choices=WINDOWS,default='annual')
    parser.add_argument('--start')
    parser.add_argument('--end')
    parser.add_argument('--verify-against',type=Path)
    args = parser.parse_args()
    start, end = WINDOWS[args.window]
    run(args.predictions,args.inputs,args.filters or args.inputs/'market_data_manifest.json',args.output,
        unix(args.start or start),unix(args.end or end),args.verify_against)


if __name__ == '__main__':
    main()
