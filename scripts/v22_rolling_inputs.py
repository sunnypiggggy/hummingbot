"""Read-only exchange and release inputs for rolling weekly-model backtest evidence."""
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import time
import zlib

import joblib
import numpy as np
import pandas as pd
import requests

import grid_v22_recovery_ablation as recovery
import xgboost_long_risk_gate_v22 as v22
import xgboost_long_risk_gate_v22_features as features
from verify_ethbtc_forced_exit_package import verify, sha256_file, canonical_hash
from v22_rolling_identity import parameter_snapshot, snapshot_sha256


BAR, HOUR, DAY = 300, 3600, 86400
MARKETS = (*v22.PAIRS, "BTC-USDT", "ETH-USDT")
COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
STRUCTURE = ("roc_48h_4h", "sqzmom_pct_4h", "di_spread", "ema20_slope_atr_12h", "below_ema20_ratio_72h")
RELEASE_FIELDS = ("package_id", "execution_policy_version", "model_sha256", "feature_schema_sha256",
                  "strategy_schema_sha256", "training_data_sha256", "effective_start", "effective_end",
                  "execution_policy_sha256", "lineage_manifest_sha256")


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _utc(stamp):
    return datetime.fromtimestamp(int(stamp), timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _window(request, now):
    start, end = request["window_start"], request["window_end"]
    if (type(start) is not int or type(end) is not int or end % BAR
            or end - start != 360 * DAY or end > int(now) // BAR * BAR):
        raise ValueError("回测窗口须为连续360天，截止于已收盘的五分钟边界")
    for key in ("release_sha256", "model_sha256", "parameter_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(request.get(key, ""))):
            raise ValueError(f"回测证据标识无效：{key}")
    return start, end


def _release(request, root):
    path = root / "releases" / request["release_sha256"]
    if not (path / "production_lock.json").is_file():
        raise ValueError(f"请求的签名发布包缺失：{path.name[:12]}")
    try:
        result = verify(path)
    except (ValueError, KeyError, OSError) as exc:
        raise ValueError(f"签名发布包 {path.name[:12]} 的文件或内容校验失败") from exc
    prod = _json(path / "production_lock.json")
    identity = {key: prod[key] for key in RELEASE_FIELDS}
    if "documentation_sha256" in prod:
        identity["documentation_sha256"] = prod["documentation_sha256"]
    if (result["release_sha256"] != request["release_sha256"] or canonical_hash(identity) != path.name
            or prod["model_sha256"] != request["model_sha256"]):
        raise ValueError("请求的发布版本与签名模型标识不符")
    policy = _json(path / "execution_policy.json")
    policy_hash = policy.pop("execution_policy_sha256")
    if canonical_hash(policy) != policy_hash or policy_hash != prod["execution_policy_sha256"]:
        raise ValueError("签名执行策略的校验值不符")
    simulated_policy = {"execution_policy_version": "v22-risk-off-forced-exit-v2", "bar_seconds": BAR,
                        "technical_cooldown_seconds": 0, "required_healthy_guard_cycles": 3,
                        "exit_fee_rate": .001, "exit_adverse_slippage_bps": 2., "grid_maker_fee_rate": 0.,
                        "grid_reentry_quote_per_pair": 100., "dca_reentry_quote_per_bot": 95.,
                        "ownership": "strategy_ledger_only", "risk_off_action": "cancel_orders_and_liquidate_owned_base"}
    if any(policy.get(key) != value for key, value in simulated_policy.items()):
        raise ValueError("该签名执行策略的交易或风控规则尚不能由本回测复现")
    try:
        bundle = joblib.load(path / "shadow_package/models/xgboost_long_risk_gate_v22_weekly.joblib")
    except Exception as exc:
        raise ValueError(f"签名模型 {request['model_sha256'][:12]} 无法在当前执行环境加载") from exc
    for pair in v22.PAIRS:
        expected = int(prod["effective_start"])
        for week in bundle.get("pairs",{}).get(pair,{}).get("weeks",[]):
            if int(week["test_start"]) != expected:
                raise ValueError(f"{pair} 在 {_utc(expected)} 的签名周缺失、重复或不连续")
            expected = int(week["test_end"])
        if expected != prod["effective_end"]:
            raise ValueError(f"{pair} 的签名周只覆盖至 {_utc(expected)}，合同截止为 {_utc(prod['effective_end'])}")
    try:
        v22.validate_weekly_bundle(bundle)
    except (ValueError, KeyError) as exc:
        raise ValueError("签名周的模型特征、阈值、训练边界或策略规范校验失败") from exc
    if (bundle["feature_schema_sha256"] != prod["feature_schema_sha256"]
            or bundle["strategy_schema_sha256"] != prod["strategy_schema_sha256"]):
        raise ValueError("模型中的特征或策略版本与发布包不符")
    for pair in v22.PAIRS:
        weeks = bundle["pairs"][pair]["weeks"]
        if (weeks[0]["test_start"] != prod["effective_start"] or weeks[-1]["test_end"] != prod["effective_end"]):
            raise ValueError(f"{pair} 签名模型的周覆盖起止与发布合同不符")
        for week in weeks:
            model = week["model"]
            raw = model.get_booster().save_raw(raw_format="ubj")
            if hashlib.sha256(raw).hexdigest() != week["model_sha256"]:
                raise ValueError(f"{pair} 自 {_utc(week['test_start'])} 起的周模型校验失败")
            model.set_params(n_jobs=1)
    return prod, bundle


def _validate(frame, start, end, pair):
    expected = np.arange(start, end, BAR)
    actual = frame.timestamp.to_numpy()
    if not np.array_equal(actual, expected):
        missing = np.setdiff1d(expected, actual)
        if len(missing):
            raise ValueError(f"{pair} 缺少 {_utc(missing[0])} 开盘的已收盘五分钟K线")
        raise ValueError(f"{pair} 在 {_utc(start)} 至 {_utc(end)} 之间有重复、乱序或越界K线")
    values = frame[COLUMNS[1:]].to_numpy()
    if (not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (values[:, 4] < 0).any()
            or (frame.high < frame[["open", "close"]].max(axis=1)).any()
            or (frame.low > frame[["open", "close"]].min(axis=1)).any()):
        raise ValueError(f"{pair} 在 {_utc(start)} 至 {_utc(end)} 之间有无效的收盘价、价格区间或成交量")


def _schema(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS candles(pair TEXT,ts INTEGER,o REAL,h REAL,l REAL,c REAL,v REAL,
                                          PRIMARY KEY(pair,ts)) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS imports(pair TEXT,sha TEXT,PRIMARY KEY(pair,sha));
        CREATE TABLE IF NOT EXISTS gate_weeks(digest TEXT PRIMARY KEY,state TEXT NOT NULL,rows BLOB NOT NULL);
    """)


def _store(db, pair, frame):
    db.executemany("INSERT OR IGNORE INTO candles VALUES(?,?,?,?,?,?,?)",
                   ((pair, int(t), o, h, l, c, v) for t, o, h, l, c, v in frame.itertuples(index=False,name=None)))


def _seed(db, seed):
    meta = _json(seed / "market_data_manifest.json")
    for item in meta["evidence"]:
        pair, digest = item["pair"], item["sha256"]
        if pair not in MARKETS or db.execute("SELECT 1 FROM imports WHERE pair=? AND sha=?", (pair,digest)).fetchone():
            continue
        path = seed / Path(str(item["path"]).replace("\\", "/")).name
        if sha256_file(path) != digest:
            raise ValueError(f"{pair} 预热行情文件校验失败")
        frame = pd.read_csv(path, usecols=COLUMNS)[COLUMNS]
        _validate(frame, item["start"], item["end_exclusive"], pair)
        with db:
            existing = pd.DataFrame.from_records(db.execute(
                "SELECT ts,o,h,l,c,v FROM candles WHERE pair=? AND ts>=? AND ts<? ORDER BY ts",
                (pair, item["start"], item["end_exclusive"])), columns=COLUMNS)
            if not existing.empty:
                overlap = frame.set_index("timestamp").loc[existing.timestamp, COLUMNS[1:]]
                if not np.allclose(existing[COLUMNS[1:]], overlap, rtol=1e-14, atol=0):
                    raise ValueError(f"{pair} 预热行情与本地已缓存K线冲突")
            _store(db, pair, frame)
            db.execute("INSERT OR IGNORE INTO imports VALUES(?,?)", (pair, digest))


def _public(session, path, params):
    for attempt in range(4):
        try:
            response = session.get("https://api.binance.com/api/v3/" + path, params=params, timeout=(8,25))
            if response.status_code == 429 or response.status_code >= 500:
                if attempt < 3:
                    time.sleep(min(8, 2**attempt))
                    continue
            response.raise_for_status()
            return response.json()
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def _market(db, session, pair, start, end):
    known = np.fromiter((r[0] for r in db.execute(
        "SELECT ts FROM candles WHERE pair=? AND ts>=? AND ts<? ORDER BY ts", (pair,start,end))), dtype=np.int64)
    missing = np.setdiff1d(np.arange(start, end, BAR), known, assume_unique=True)
    for group in np.split(missing, np.flatnonzero(np.diff(missing) != BAR) + 1):
        if not len(group):
            continue
        cursor, stop = int(group[0]), int(group[-1]) + BAR
        while cursor < stop:
            page_end = min(stop, cursor + 1000 * BAR)
            try:
                batch = _public(session, "klines", {"symbol": pair.replace("-", ""), "interval": "5m", "limit": 1000,
                                                    "startTime": cursor*1000, "endTime": page_end*1000-1})
            except requests.RequestException as exc:
                raise ValueError(f"{pair} 无法从币安获取 {_utc(cursor)} 起的已收盘五分钟K线") from exc
            if not batch or any(int(row[6]) != int(row[0]) + BAR*1000-1 or int(row[0]) % (BAR*1000) for row in batch):
                raise ValueError(f"{pair} 未取得 {_utc(cursor)} 起完整的已收盘五分钟K线")
            frame = pd.DataFrame([[int(row[0])//1000, *map(float,row[1:6])] for row in batch], columns=COLUMNS)
            _validate(frame, cursor, page_end, pair)
            with db:
                _store(db, pair, frame)
            cursor = page_end
    frame = pd.DataFrame.from_records(db.execute(
        "SELECT ts,o,h,l,c,v FROM candles WHERE pair=? AND ts>=? AND ts<? ORDER BY ts", (pair,start,end)), columns=COLUMNS)
    _validate(frame,start,end,pair)
    return frame


def _filters(session):
    try:
        info = _public(session, "exchangeInfo", {"symbols":json.dumps([p.replace("-","") for p in MARKETS],separators=(",",":"))})
    except requests.RequestException as exc:
        raise ValueError("无法取得币安四个交易对的挂单步长、价格精度和最小金额") from exc
    result = {}
    for item in info.get("symbols", []):
        pair = f'{item["baseAsset"]}-{item["quoteAsset"]}'
        rules = {r["filterType"]:r for r in item["filters"]}
        try:
            lot = rules["LOT_SIZE"]["stepSize"]
            market_lot = rules.get("MARKET_LOT_SIZE", {}).get("stepSize",lot)
            minimum = (rules.get("NOTIONAL") or rules["MIN_NOTIONAL"])["minNotional"]
            row = dict(tick_size=rules["PRICE_FILTER"]["tickSize"], step_size=lot,
                       market_step_size=market_lot if float(market_lot) > 0 else lot, minimum_notional=minimum)
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{pair} 缺少交易所的价格步长、数量步长或最小金额过滤器") from exc
        if not all(math.isfinite(float(value)) and float(value)>0 for value in row.values()):
            raise ValueError(f"{pair} 的交易所过滤器包含无效数值")
        result[pair] = row
    if set(result) != set(MARKETS):
        raise ValueError("交易所过滤器不完整，缺少 " + "、".join(sorted(set(MARKETS)-set(result))))
    return result


def _bar_digest(frames, start, end):
    digest = hashlib.sha256()
    for pair in v22.PAIRS:
        frame = frames[pair]
        chunk = frame.iloc[frame.timestamp.searchsorted(start):frame.timestamp.searchsorted(end)]
        digest.update(np.ascontiguousarray(chunk[COLUMNS],dtype="<f8").tobytes())
    return digest.hexdigest()


def _signals(db, frames, bundle, signed_start, end):
    # Cache only complete weeks. The hash chain binds the entire causal input
    # prefix, gate and feature code, previous checkpoint, threshold and model.
    panel = v22.build_inference_panel({p:frames[p] for p in v22.PAIRS})
    code = [sha256_file(Path(module.__file__)) for module in (v22, features, recovery)] + [sha256_file(Path(__file__))]
    origin = int(frames[v22.PAIRS[0]].timestamp.iloc[0])
    initial = snapshot_sha256([code, _bar_digest(frames, origin, signed_start)])
    digests = {}
    output = []
    for pair in v22.PAIRS:
        pair_panel = panel[panel.pair.eq(pair)]
        state, previous = recovery.CounterState(), initial
        for week in bundle["pairs"][pair]["weeks"]:
            start, stop = int(week["test_start"]), min(end,int(week["test_end"]))
            if start >= stop:
                break
            complete = stop == week["test_end"]
            if (start,stop) not in digests:
                digests[start,stop] = _bar_digest(frames,start,stop)
            threshold = float(week["entry_threshold"])
            previous = snapshot_sha256([previous, pair, week["fold"], start, stop, digests[start,stop],
                                        threshold, week["model_sha256"]])
            cached = db.execute("SELECT state,rows FROM gate_weeks WHERE digest=?", (previous,)).fetchone() if complete else None
            if cached:
                state = recovery.CounterState.restore(json.loads(cached[0]))
                output.extend(json.loads(zlib.decompress(cached[1])))
                continue
            block = pair_panel[pair_panel.signal_ts.between(start,stop,inclusive="left")]
            if not np.array_equal(block.signal_ts,np.arange(start,stop,HOUR)):
                missing = np.setdiff1d(np.arange(start,stop,HOUR),block.signal_ts)
                label = _utc(missing[0]) if len(missing) else _utc(start)
                raise ValueError(f"{pair} 第{week['fold']}个签名周在 {label} 的小时特征缺失或重复")
            probabilities = week["model"].predict_proba(block[bundle["pairs"][pair]["features"]])[:,1]
            records = []
            for row, probability in zip(block.itertuples(index=False), probabilities):
                result = recovery.step(state, arm="A", pair=pair, probability=float(probability), threshold=threshold,
                                       ts=int(row.signal_ts), structure_ts=int(row.last_complete_4h_ts),
                                       structure=tuple(float(getattr(row,k)) for k in STRUCTURE),
                                       fold=int(week["fold"]), boundary=start)
                records.append({k:result[k] for k in ("pair","arm","signal_ts","threshold","probability","fold","risk_off","transition")})
            if complete:
                with db:
                    db.execute("INSERT OR IGNORE INTO gate_weeks VALUES(?,?,?)",(
                        previous,json.dumps(state.dump(),allow_nan=False),
                        zlib.compress(json.dumps(records,allow_nan=False,separators=(",",":")).encode())))
            output.extend(records)
    return pd.DataFrame(output)


def prepare_inputs(request, releases_root, cache_dir, *, seed_dir=None, catalog=None):
    """Return (four spot OHLCV frames, causal hourly A-gates, spot filters, pinned parameters)."""
    start, end = _window(request, time.time())
    params = request.get("parameter_snapshot")
    if params is None and catalog is not None:
        params = parameter_snapshot(catalog)
    if not params or snapshot_sha256(params) != request["parameter_sha256"]:
        raise ValueError("本次回测的 Grid/DCA 生效参数快照缺失或校验失败")
    prod,bundle = _release(request,Path(releases_root))
    signed_start = int(prod["effective_start"])
    first_gate = (start-BAR)//HOUR*HOUR
    if signed_start > first_gate:
        raise ValueError(f"BTC/ETH 的签名始于 {_utc(signed_start)}，窗口首根K线需要 {_utc(first_gate)} 的风控信号")
    if end > prod["effective_end"]:
        raise ValueError(f"BTC/ETH 签名周覆盖截至 {_utc(prod['effective_end'])}，缺少覆盖至 {_utc(end)} 的签名周")
    # The archived native replay starts at 00 UTC 135 days before the first
    # signed hour, fixing recursive EMA/ATR seeds regardless of the display window.
    warm_start = signed_start//DAY*DAY - 135*DAY
    cache = Path(cache_dir)
    cache.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(cache/"v22_rolling_inputs.sqlite",timeout=30)) as db, requests.Session() as session:
        _schema(db)
        if seed_dir is not None:
            _seed(db,Path(seed_dir))
        frames = {pair:_market(db,session,pair,warm_start if pair in v22.PAIRS else start,end) for pair in MARKETS}
        filters = _filters(session)
        observed = int(time.time())
        signals = _signals(db,frames,bundle,signed_start,end)
    market_fingerprints = {}
    for pair, frame in frames.items():
        selected = frame.loc[frame.timestamp.between(start,end,inclusive="left"),COLUMNS]
        market_fingerprints[pair] = hashlib.sha256(np.ascontiguousarray(selected,dtype="<f8").tobytes()).hexdigest()
    signed_weeks = {pair:[{k:w[k] for k in ("fold","test_start","test_end","train_cutoff","model_sha256","entry_threshold")}
                          for w in bundle["pairs"][pair]["weeks"] if w["test_start"] < end] for pair in v22.PAIRS}
    signal_csv = signals.sort_values(["pair","signal_ts"]).to_csv(index=False,float_format="%.17g",lineterminator="\n")
    signals.attrs.update(filters_as_of=observed, market_filters_sha256=snapshot_sha256(filters),
                         candle_sha256=market_fingerprints, price_data_sha256=snapshot_sha256(market_fingerprints),
                         signed_weeks_sha256=snapshot_sha256(signed_weeks),
                         gate_signals_sha256=hashlib.sha256(signal_csv.encode("utf-8")).hexdigest(),
                         signed_start=signed_start, signed_end=prod["effective_end"],
                         execution_policy_sha256=prod["execution_policy_sha256"])
    return frames,signals,filters,params
