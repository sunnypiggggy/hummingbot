"""Public, stable strategy parameters shared by the rolling worker and management bot."""
import hashlib
import json


def snapshot_sha256(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def parameter_snapshot(catalog):
    """Capture applied order economics. Display timestamps, statuses and balances are excluded."""
    grid = catalog["grid"]
    runtime = grid["runtime"]
    if grid.get("application_state") != "APPLIED" or not runtime.get("active_parameter_sha256"):
        raise ValueError("Grid 运行参数尚未确认生效")
    common_fields = ("capital_limit_quote", "strategy_budget_quote", "pair_budget_quote",
                     "side_budget_quote", "reserve_quote", "fee_rate")
    selected = {
        "configured": {key: grid["configured"][key] for key in common_fields},
        "application_state": "APPLIED",
        "runtime": {"active_parameter_sha256": runtime["active_parameter_sha256"]},
        "pairs": {},
    }
    for pair in ("BTC-FDUSD", "ETH-FDUSD"):
        row = grid["pairs"][pair]
        if row.get("runtime_available") is not True or not row.get("effective"):
            raise ValueError(f"{pair} 缺少 Grid 实际运行参数")
        selected["pairs"][pair] = {"effective": dict(row["effective"]), "runtime_available": True}
    dca = {}
    for pair in ("BTC-USDT", "ETH-USDT"):
        row = catalog["dca"][pair]
        if row.get("application_state") != "APPLIED" or not row.get("effective"):
            raise ValueError(f"{pair} 缺少 DCA 已生效的控制器参数")
        if row.get("parameter_sha256") != snapshot_sha256(row["effective"]):
            raise ValueError(f"{pair} 的 DCA 控制器参数校验失败")
        dca[pair] = {key: row[key] for key in ("effective", "application_state", "parameter_sha256")}
    risks = {}
    for strategy in ("grid", "dca"):
        row = catalog["risks"][strategy]
        if not row.get("enabled") or not row.get("parameters"):
            raise ValueError(f"{strategy.upper()} 缺少风控配置")
        risks[strategy] = {key: row[key] for key in ("enabled", "parameters")}
    return {"grid": selected, "dca": dca, "risks": risks}
