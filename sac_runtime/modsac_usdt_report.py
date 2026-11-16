"""Reviewed report for fixed ETHUSDT10000 ModSAC and original SAC controls."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import hashlib
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from sac_runtime.modsac_report import read, write, distribution, paired_rows
from sac_runtime.data import sha
from scripts.crypto_rl_reporting import clean_json

MARKETS = {'ethusdt10000': ('ETHUSDT', 'USDT', 10000.),
           'ethfdusd200_transfer': ('ETHFDUSD', 'FDUSD', 200.)}
LABELS = {'sac': '原SAC', 'modsac': '新ModSAC'}


def reviewed_snapshot(root):
    root = Path(root).resolve()
    protocol = read(root / 'protocol.json'); plan = protocol['plan']
    audit = read(root / 'independent_final_audit.json')
    training = read(root / 'independent_training_audit.json')
    preflight_path = root.parent / 'independent_preflight_audit.json'
    preflight = read(preflight_path)
    registration = read(root / 'independent_registration_audit.json')
    revision_path = root / 'economic_inference_revision.json'
    revision, revision_sha = read(revision_path), sha(revision_path)
    complete = read(root / 'evaluation_complete.json')
    fit = read(root / 'fit_complete.json')
    protocol_sha, summary_sha = sha(root / 'protocol.json'), sha(root / 'summary.json')
    if not all(x['passed'] for x in (audit, training, preflight, registration, complete, fit)):
        raise ValueError('All actual training, execution and independent gates are required')
    if any(x['protocol_sha256'] != protocol_sha for x in (training, preflight)):
        raise ValueError('Preflight and training evidence must bind this exact study')
    if (audit['protocol_sha256'] != protocol_sha or audit['summary_sha256'] != summary_sha or
            complete['protocol_sha256'] != protocol_sha or complete['summary_sha256'] != summary_sha or
            audit['models'] != 60 or audit['new_trained_models'] != 30 or audit['reused_sac_models'] != 30 or
            audit['cases'] != 360 or audit['accounts'] != 360):
        raise ValueError('Final audit must bind the exact sixty models and360 accounts')
    if (revision['parent_protocol_sha256'] != protocol_sha or not revision['legacy_raw_gate_unchanged'] or
            not revision['canonical_cpu64_inference_unchanged'] or not revision['training_and_weights_unchanged'] or
            revision['new_training_performed'] or revision['uses_validation_or_evaluation'] or revision['seed_selection'] or
            revision['target_tolerance'] != 1.9e-6 or revision['legacy_raw_action_tolerance'] != 2e-6 or
            read(root / 'economic_revision_receipt.json')['revision_sha256'] != revision_sha or
            sha(root.parent / 'pipeline_complete.json') != revision['parent_pipeline_failure_sha256'] or
            read(root.parent / 'pipeline_complete.json')['passed']):
        raise ValueError('The isolated numerical-acceptance revision and original failure must remain explicit')
    auditor_sha = sha(root / 'revision_source/sac_runtime/modsac_usdt_economic_audit.py')
    for receipt in (registration, training, audit):
        if (receipt['revision_sha256'] != revision_sha or receipt['auditor_source_sha256'] != auditor_sha or
                receipt['original_raw_passed_models'] != 59 or receipt['original_raw_failed_models'] != 1 or
                receipt['economic_target_passed_models'] != 60 or receipt['new_training_this_revision'] != 0 or
                not receipt['legacy_raw_gate_still_failed'] or receipt['target_weight_threshold'] != 1.9e-6 or
                receipt['validation_or_year_outcomes_used_for_acceptance']):
            raise ValueError('Do not relabel the original raw failure as a passed raw gate')
    for name, digest in revision['sources_sha256'].items():
        if sha(root / 'revision_source' / name) != digest: raise ValueError('Frozen revision source changed')
    if (plan['seeds'] != list(range(30)) or plan['steps'] != 32768 or plan['protective_stop'] or
            plan['parameter_search'] or plan['seed_selection'] or not plan['no_train_validation_merge'] or
            plan['costs'] != {'base': {'fee': .001, 'slippage': .0002}, 'stress': {'fee': .002, 'slippage': .0005}} or
            plan['primary']['capital'] != 10000 or plan['primary']['filters'] or plan['secondary']['capital'] != 200):
        raise ValueError('Requested dates, capital, fixed seeds or transaction scope changed')
    if plan['parameters'] != {'learning_rate': .0003, 'gamma': .995, 'net_dims': [128, 128],
            'batch_size': 128, 'buffer_size': 100000, 'learning_starts': 512, 'tau': .005, 'critic_tau': .995}:
        raise ValueError('The user requested the original fixed common parameters')
    frame = pd.DataFrame(read(root / 'summary.json'))
    if len(frame) != 360 or frame.run_id.duplicated().any() or set(frame.market) != set(MARKETS):
        raise ValueError('Incomplete or duplicated matrix')
    expected = {(market, algo, seed, cost, window) for market in MARKETS for algo in LABELS
                for seed in range(30) for cost in ('base', 'stress')
                for window in (('validation', 'evaluation') if market == 'ethusdt10000' else ('evaluation',))}
    actual = set(zip(frame.market, frame.algorithm, frame.seed, frame.scenario, frame.window_id))
    if actual != expected: raise ValueError('Every predeclared market/model/cost/window is required')
    cases = {x['run_id']: x for x in audit['case_checks']}
    if set(cases) != set(frame.run_id) or len(cases) != 360: raise ValueError('Every account must be independently audited')
    model_checks = {(x['algorithm'], x['seed']): x for x in audit['model_checks']}
    if len(model_checks) != 60 or set(model_checks) != {(a, s) for a in LABELS for s in range(30)}:
        raise ValueError('Both complete fixed model groups must be independently audited')
    core = [root / x for x in ('protocol.json', 'summary.json', 'fit_complete.json', 'evaluation_complete.json',
                              'independent_registration_audit.json', 'independent_training_audit.json', 'independent_final_audit.json',
                              'economic_inference_revision.json', 'economic_revision_receipt.json')]
    core.extend([preflight_path, root.parent / 'pipeline_complete.json',
                 root.parent / 'models/modsac/seed29/failed.json'])
    core.extend(root / 'revision_source' / name for name in revision['sources_sha256'])
    inputs = list(core); curves = []; months = []; curve_files = []; month_files = []
    for (algorithm, seed), check in model_checks.items():
        folder = root / 'models' / algorithm / ('seed' + str(seed))
        economic = check['economic_acceptance']
        if not economic['economic_target_passed'] or economic['original_raw_passed'] != (not (algorithm == 'modsac' and seed == 29)):
            raise ValueError('Preserve the original per-model raw result independently of target acceptance')
        for name, digest in (('manifest.json', check['manifest_sha256']), ('record.json', check['record_sha256']),
                             ('inference_registration.json', economic['original_registration_sha256']),
                             ('action_parity.npz', economic['original_parity_sha256']),
                             ('economic_inference_registration.json', economic['economic_registration_sha256']),
                             ('economic_targets.npz', economic['economic_targets_sha256'])):
            if sha(folder / name) != digest: raise ValueError('Local model provenance differs from the independent audit')
            inputs.append(folder / name)
        manifest = read(folder / 'manifest.json'); checkpoint = folder / manifest['model_file']
        if sha(checkpoint) != check['model_sha256'] or manifest['new_training'] != (algorithm == 'modsac'):
            raise ValueError('Source weights or the new/reused model identity changed')
        inputs.append(checkpoint)
        if algorithm == 'modsac':
            for name, digest in (('update_trace.jsonl.gz', check['trace_sha256']),
                                 ('native_training_record.json', check['native_record_sha256'])):
                if sha(folder / name) != digest: raise ValueError('Actual learned update trace changed')
                inputs.append(folder / name)
    for record in frame.to_dict('records'):
        symbol, quote, capital = MARKETS[record['market']]
        if (record['trained_symbol'] != 'ETHUSDT' or record['evaluation_symbol'] != symbol or record['quote'] != quote or
                record['initial_capital'] != capital or record['capital_quote'] != capital or record['protective_stop'] or
                record['training_performed'] or record['filters_enabled'] != (record['market'] != 'ethusdt10000')):
            raise ValueError('Training identity, account funds or order rules changed')
        begin, end = plan[record['window_id']]
        if pd.Timestamp(record['start']) != pd.Timestamp(begin) or pd.Timestamp(record['end_exclusive']) != pd.Timestamp(end):
            raise ValueError('Account dates differ from the frozen plan')
        folder = root / 'accounts' / record['run_id']
        model_folder = root / 'models' / record['algorithm'] / ('seed' + str(record['seed']))
        if record['model_manifest_sha256'] != sha(model_folder / 'manifest.json'):
            raise ValueError('Account model manifest changed')
        repeat, execution = read(folder / 'repeat_audit.json'), read(folder / 'execution.json')
        check = cases[record['run_id']]
        if (check['summary_sha256'] != sha(folder / 'summary.json') or check['execution_sha256'] != sha(folder / 'execution.json') or
                not repeat['passed'] or repeat['passes'] != 2 or not repeat['actions_equal'] or
                not execution['passed'] or execution['training_performed'] or execution['gpu_initialized'] or
                execution['private_requests'] or execution['real_orders'] or execution['counters_before'] != execution['counters_after'] or
                execution['model_sha256'] != record['model_sha256']):
            raise ValueError('Inference/repeat evidence does not match the independently audited financial account')
        raw = gzip.decompress((folder / 'equity_1h.csv.gz').read_bytes())
        if hashlib.sha256(raw).hexdigest() != repeat['fingerprints']['equity']:
            raise ValueError('Actual hourly account changed')
        for key, name in (('fills', 'fills.csv'), ('weights', 'weights.csv'), ('boundary_equity', 'boundary_equity.csv')):
            if sha(folder / name) != repeat['fingerprints'][key]: raise ValueError('Actual financial fingerprints changed')
        marks = pd.read_csv(folder / 'equity_1h.csv.gz', float_precision='round_trip')
        times = pd.DatetimeIndex(pd.to_datetime(marks.timestamp, utc=True))
        if not times.equals(pd.date_range(begin, end, freq='h', inclusive='left')): raise ValueError('Incomplete accounting hours')
        nav = marks.equity.to_numpy(float); dd = nav / np.maximum.accumulate(np.r_[capital, nav])[1:] - 1
        if not np.isclose(nav[-1] / capital - 1, record['net_return'], atol=1e-10, rtol=0) or not np.isclose(dd.min(), record['max_drawdown'], atol=1e-10, rtol=0):
            raise ValueError('Headline metrics do not reconcile to hourly equity')
        if record['window_id'] == 'evaluation':
            daily = pd.read_csv(folder / 'daily_equity.csv', float_precision='round_trip')
            daily_nav, daily_dd = np.r_[capital, nav[23::24]], np.r_[0., dd[23::24]]
            if (len(daily) != 366 or not pd.DatetimeIndex(pd.to_datetime(daily.timestamp, utc=True)).equals(pd.date_range(begin, end, freq='D')) or
                    not np.allclose(daily.equity, daily_nav, atol=1e-8, rtol=0) or
                    not np.allclose(daily.net_return, daily_nav / capital - 1, atol=1e-10, rtol=0) or
                    not np.allclose(daily.drawdown, daily_dd, atol=1e-10, rtol=0)):
                raise ValueError('Each plotted boundary must match the actual hourly account')
            identity = {k: record[k] for k in ('market', 'algorithm', 'seed', 'scenario')}
            for i, stamp in enumerate(daily.timestamp):
                curves.append(dict(identity, timestamp=pd.Timestamp(stamp).isoformat(),
                    series=LABELS[record['algorithm']] + '(%)', return_pct=float((daily_nav[i] / capital - 1) * 100), drawdown_pct=float(daily_dd[i] * 100)))
            monthly = pd.read_csv(folder / 'monthly_returns.csv', float_precision='round_trip')
            endpoints = {}
            for stamp, value in zip(times, nav): endpoints[stamp.strftime('%Y-%m')] = value
            values = np.asarray(list(endpoints.values()), float)
            if monthly.month.tolist() != list(endpoints) or not np.allclose(monthly['return'], values / np.r_[capital, values[:-1]] - 1, atol=1e-10, rtol=0):
                raise ValueError('Monthly values do not reconcile individually')
            months.extend(dict(identity, month=r['month'], net_return=r['return']) for r in monthly.to_dict('records'))
            curve_files.extend(folder / n for n in ('daily_equity.csv', 'equity_1h.csv.gz'))
            month_files.append(folder / 'monthly_returns.csv')
        inputs.extend(folder / n for n in ('summary.json', 'repeat_audit.json', 'execution.json', 'actions.json', 'metadata.json',
                        'equity_1h.csv.gz', 'fills.csv', 'weights.csv', 'boundary_equity.csv', 'daily_equity.csv', 'monthly_returns.csv'))
    stats = []; pairs = []
    for market, group in frame.groupby('market'):
        for row in distribution(group): row.update(market=market, algorithm_label=LABELS[row['algorithm']], key=market + ':' + row['key']); stats.append(row)
        for row in paired_rows(group): row.update(market=market, key=market + ':' + row['key']); pairs.append(row)
    adaptive = []
    for model in audit['model_checks']:
        if model['algorithm'] == 'modsac':
            trace = model['trace']
            if not trace['passed'] or not trace['lambda_nonconstant'] or not trace['actor_skips']: raise ValueError('Real adaptive updates required')
            adaptive.append({'seed': model['seed'], **trace, 'actor_ratio': trace['actor_updates'] / trace['critic_updates']})
    if len(adaptive) != 30 or {x['seed'] for x in adaptive} != set(range(30)): raise ValueError('Thirty actual new learners required')
    rows = frame.to_dict('records')
    for row in rows: row.update(algorithm_label=LABELS[row['algorithm']], name=LABELS[row['algorithm']] + ' seed ' + str(row['seed']),
                                return_pct=row['net_return'] * 100, drawdown_pct=abs(row['max_drawdown']) * 100)
    hashes = {str(p): sha(p) for p in dict.fromkeys(inputs)}
    common = {'kind': 'local-research', 'label': '原ETH-USDT10000配置重新训练ModSAC；旧SAC权重直接复用',
        'files': [str(p) for p in core], 'fileHashes': {str(p): hashes[str(p)] for p in core},
        'timeRange': 'UTC train[2020-01-01,2025-01-01); validation[2025-01-01,2025-10-23); annual[2025-10-23,2026-10-23).',
        'metricDefinitions': [
            {'label': '收益与回撤', 'definition': '每个独立账户按现金加ETH市值估值，实际模拟成交扣费和不利滑点；最大回撤包含初始本金与全部小时收盘。未强制期末清仓。'},
            {'label': '多seed稳定性', 'definition': '固定全部seed0..29，中位数/线性分位数/样本标准差/盈利与零交易数；同年训练重复不等于独立未来市场。'},
            {'label': '主副口径', 'definition': '主组ETHUSDT10000原fractional成交；副组ETHFDUSD200启用5FDUSD最小金额/.0001ETH数量步长。权重保持ETHUSDT训练身份，无FDUSD再训练。'}],
        'caveats': ['本轮新训练30份ModSAC，旧30份SAC直接复用原权重，未重新训练。',
            '用户明确保留ModSAC原生目标熵0；旧SB3 SAC目标熵−1。Mod还保留8Q、ActorFixSAC与自适应更新；共同参数相同，不代表整个算法相同。',
            '参数与seed集合预先固定，不用本轮验证或年度结果调参，不合并验证数据训练。',
            '该年度已在历史研究中观察过，不是新的盲测；没有实盘请求或部署。',
            '统一FP32原权重训练、FP64推理副本、FP32输入输出；两算法使用同一推理数值接口。',
            '原始raw动作门59/60通过，ModSAC seed29仍失败；独立economic_v2对60份模型×65个既有训练样本统一检查实际仓位目标，60/60通过。指标修订不构成所有未来状态等价证明。',
            '这里是保守成交研究，不是maker盘口排队成交验证。']}
    queries = {}
    def query(name, data, method, extra=()):
        source = deepcopy(common)
        for p in extra: source['files'].append(str(p)); source['fileHashes'][str(p)] = hashes[str(p)]
        queries[name] = {'rows': clean_json(data), 'source': source, 'methods': [{'language': 'text', 'code': method}]}
    query('account_summary', rows, 'Complete360 independently audited, twice-executed accounts; no seed omitted.')
    query('seed_statistics', stats, 'Group by market/window/cost/algorithm. Require each seed0..29 once. Descriptive median, quantiles and sample standard deviation, never best-seed selection.')
    query('matched_seeds', pairs, 'Fixed seed identifier comparison within the same market/cost/window; never mix capitals or model weights.')
    query('equity_history', curves, 'Actual individual-model daily boundary samples, independently reconciled to hourly NAV. No synthetic median or ensemble account.', curve_files)
    query('monthly_returns', months, 'Every actual month-end checked against hourly NAV, including partial October endpoints.', month_files)
    query('adaptive_updates', adaptive, 'Actual critic-loss EMA, native reliable-lambda gate and optimizer steps reconstructed from the30 newly trained model traces.')
    query('protocol', [dict(plan, new_models=30, reused_models=30, compared_models=60, evaluated_accounts=360)], 'Frozen common recipe, actual original data/model identity, user-chosen native ModSAC target entropy0. No new parameter search.')
    query('numerical_revision', [{k: registration[k] for k in ('original_raw_passed_models', 'original_raw_failed_models',
        'economic_target_passed_models', 'target_weight_threshold', 'raw_threshold', 'maximum_target_error',
        'canonical_cpu64_inference_unchanged', 'validation_or_year_outcomes_used_for_acceptance')}],
        'Versioned admission metric changed before any full validation/year replay: 60x65 saved training probes; actual float64 long-only target map. Original raw failure is retained, checkpoints/inference unchanged. Not a universal economic equivalence proof.')
    query('audit_evidence', [{'scope': '数据与运行预检', 'passed': preflight['passed']},
        {'scope': '原始raw动作门：59通过／Mod seed29失败（保留）', 'passed': False},
        {'scope': '新版实际仓位目标门：60模型×65训练样本', 'passed': registration['passed']},
        {'scope': '新训练30模型及旧SAC30身份', 'passed': training['passed']},
        {'scope': '完整360账户及真实动作/账本', 'passed': audit['passed']}], 'Independent source, actual learner/replay/optimizer and causal financial-action evidence; archived SAC replay is not falsely claimed to be reaudited.')
    return {'surface': 'report', 'status': 'reviewed', 'buildStatus': 'complete',
        'title': 'ETH-USDT 10,000：ModSAC与原SAC的30-seed对照',
        'generatedAt': datetime.now(timezone.utc).isoformat(), 'filters': [], 'queries': queries,
        'report': {'asOf': '2026-10-22', 'scope': 'ethusdt10000_modsac_30seed', 'researchOnly': True}}, {'files': hashes, 'models': 60, 'new_models': 30, 'accounts': 360}


def build_report(root, wsl_node):
    from scripts.btceth_rl_report_app import DataRuntime, host_path
    root = Path(root).resolve(); snapshot, inputs = reviewed_snapshot(root)
    dest = root / 'report'; dest.mkdir(exist_ok=True)
    manifest = dest / 'report_input_manifest.json'; write(manifest, inputs)
    for query in snapshot['queries'].values():
        query['source']['files'].append(str(manifest)); query['source']['fileHashes'][str(manifest)] = sha(manifest)
    write(dest / 'reviewed_snapshot.json', snapshot)
    project = dest / 'report_app'; owner = project / '.modsac-usdt-authoring.json'
    if project.exists() and not owner.exists(): raise FileExistsError('Preserve unrelated report project')
    if owner.exists() and any(sha(project / p) != h for p, h in read(owner)['authored_sha256'].items()): raise ValueError('Preserve independent report edits')
    runtime = DataRuntime(build_mode='wsl', wsl_node=wsl_node)
    prep = (runtime.run('data-app.mjs', 'prepare', '--project-dir', project, cwd=dest) if project.exists() else
            runtime.run('prepare-data-app.mjs', '--surface', 'report', '--output', project, '--snapshot', dest / 'reviewed_snapshot.json', cwd=dest))
    if 'src/content/' not in (project / 'AGENTS.md').read_text(encoding='utf-8'): raise ValueError('Unexpected SDK boundary')
    host_path(prep['documentation']['entryPoint']).read_text(encoding='utf-8')
    for topic in ('narrative/reports.md', 'charts/charts.md', 'tables/tables.md', 'controls/controls.md', 'sources/sources.md'):
        (host_path(prep['documentation']['referenceRoot']) / topic).read_text(encoding='utf-8')
    prepared = read(project / 'src/data.json'); snapshot['id'] = prepared['id']
    if 'legacyPresentationTitle' in prepared: snapshot['legacyPresentationTitle'] = prepared['legacyPresentationTitle']
    write(project / 'src/data.json', snapshot)
    targets = {Path(__file__).with_suffix('.jsx'): project / 'src/content/report/ReportContent.jsx',
               Path(__file__).with_suffix('.css'): project / 'src/content/report/modsac-usdt-report.css'}
    for source, target in targets.items(): shutil.copyfile(source, target)
    write(owner, {'authored_sha256': {p.relative_to(project).as_posix(): sha(p) for p in targets.values()}})
    check = runtime.run('data-app.mjs', 'check', '--project-dir', project, '--json', cwd=dest)
    build = runtime.run('data-app.mjs', 'build', '--project-dir', project, '--separate-data', cwd=dest)
    export = runtime.run('data-app.mjs', 'export-html', '--project-dir', project, '--output', project / '.data-app-offline/exports/modsac-usdt.html', cwd=dest)
    shutil.copyfile(project / '.data-app-offline/exports/modsac-usdt.html', dest / 'report.html')
    receipt = {'built': True, 'published': False, 'html_sha256': sha(dest / 'report.html'), 'check': check, 'build': build, 'export': export}
    write(dest / 'report_build.json', receipt); return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True); parser.add_argument('--wsl-node', required=True)
    args = parser.parse_args(); print(build_report(args.root, args.wsl_node))
