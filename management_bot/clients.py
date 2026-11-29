from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from contextlib import contextmanager
from contextvars import ContextVar
from urllib.parse import quote, urlencode
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional

import requests

_expected_stock_mode = ContextVar("expected_stock_mode", default=None)


class ServiceError(RuntimeError):
    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


class JsonClient:
    def __init__(self, base_url: str, username: str, password: str, timeout: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.auth = (username, password)
        self.timeout = timeout

    def request(self, method: str, path: str, payload: Optional[dict] = None) -> Any:
        try:
            headers = {}
            if path.startswith("/stocks/") and method.upper() != "GET" and _expected_stock_mode.get():
                headers["X-Stock-Expected-Mode"] = _expected_stock_mode.get()
            response = self.session.request(
                method.upper(), f"{self.base_url}{path}", json=payload, timeout=self.timeout, headers=headers
            )
        except requests.RequestException as exc:
            raise ServiceError(f"{method.upper()} {path} connection failed: {type(exc).__name__}") from exc
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text[:300])
            except Exception:
                detail = response.text[:300]
            raise ServiceError(
                f"{method.upper()} {path} failed ({response.status_code}): {detail}",
                status_code=response.status_code,
            )
        if not response.content:
            return {}
        return response.json()


class HummingbotClient(JsonClient):
    def status(self) -> dict:
        value = self.request("GET", "/bot-orchestration/status")
        return value if isinstance(value, dict) else {"data": {}}

    def stop(self, bot_name: str) -> dict:
        return self.request("POST", "/bot-orchestration/stop-bot", {
            "bot_name": bot_name,
            "skip_order_cancellation": False,
            "async_backend": False,
        })

    def start(self, definition: dict[str, str]) -> dict:
        return self.request("POST", "/bot-orchestration/start-bot", {
            "bot_name": definition["bot_name"],
            "log_level": "INFO",
            "script": definition["script"],
            "conf": definition["conf"],
            "async_backend": False,
        })

    def restart(self, definition: dict[str, str]) -> dict:
        self.stop(definition["bot_name"])
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            raw = self.status().get("data", {})
            item = raw.get(definition["bot_name"], {}) if isinstance(raw, dict) else {}
            if str(item.get("status", "")).lower() not in {"running", "starting", "stopping"}:
                break
            time.sleep(1)
        else:
            raise ServiceError("bot did not stop within 30 seconds; restart was not attempted")
        return self.start(definition)


class StocksClient(JsonClient):
    def desk_read(self, route, **params):
        if route not in {"portfolio", "ticket", "order-feed", "session-orders", "session-rounds"}:
            raise ValueError("未知的交易台查询")
        prefix = "/stocks/desk/" if route in {"portfolio", "ticket", "order-feed"} else "/stocks/"
        return self.request("GET", prefix + route + ("?" + urlencode(params) if params else ""))

    def order_feed_detail(self, key):
        return self.request("GET", "/stocks/desk/order-feed/" + quote(key, safe=""))

    def session_rule(self, action, operation, value, *, operation_id=None, evidence=None, child_id=None):
        route = {"session_order": "session-orders", "session_round": "session-rounds"}[action]
        path = "/stocks/" + route
        if operation == "get":
            return self.request("GET", path + "/" + quote(value, safe=""))
        if action == "session_round" and operation in {
            "early-take-profit/preview", "early-take-profit", "early-take-profit/cancel",
        }:
            control = {}
            if operation == "early-take-profit":
                control = {"id": operation_id, "evidence": evidence}
            elif operation == "early-take-profit/cancel":
                control = {"id": operation_id, "child_id": child_id}
            return self.request("POST", path + "/" + quote(value, safe="") + "/" + operation, control)
        if operation in {"stop", "resume", "close", "cancel"}:
            control = {"id": operation_id} if operation != "cancel" else {}
            return self.request("POST", path + "/" + quote(value, safe="") + "/" + operation, control)
        if operation not in {"preview", "confirm"}:
            raise ValueError("未知的 24 小时意向操作")
        return self.request("POST", path + ("/preview" if operation == "preview" else ""), value)

    @contextmanager
    def expect_mode(self, mode: str):
        token = _expected_stock_mode.set(mode)
        try:
            yield
        finally:
            _expected_stock_mode.reset(token)

    def account_positions(self) -> dict:
        return self.request("GET", "/stocks/account-positions")

    def performance(self, window: str) -> dict:
        if window not in {"4h", "24h", "7d"}:
            raise ValueError("收益窗口无效")
        return self.request("GET", "/stocks/account-performance?" + urlencode({"window": window}))

    def history(self, kind: str, symbol: str = "") -> dict:
        routes = {"open": "open-orders", "orders": "order-history", "trades": "trade-history"}
        params = {"symbol": symbol} if symbol else {}
        return self.request("GET", "/stocks/" + routes[kind] + ("?" + urlencode(params) if params else ""))

    def preview_adopt(self, payload: dict) -> dict:
        return self.request("POST", "/stocks/adoptions/preview", payload)

    def adopt(self, payload: dict) -> dict:
        return self.request("POST", "/stocks/adoptions", payload)

    def adoption(self, adoption_id: str) -> dict:
        return self.request("GET", "/stocks/adoptions/" + quote(adoption_id, safe=""))

    def health(self) -> dict:
        return self.request("GET", "/stocks/health")

    def account(self) -> dict:
        return self.request("GET", "/stocks/account-summary")

    def positions(self) -> dict:
        return self.request("GET", "/stocks/managed-positions")

    def whitelist(self) -> list[dict]:
        value = self.request("GET", "/stocks/whitelist")
        return list(value.get("items", [])) if isinstance(value, dict) else []

    def put_whitelist(self, symbol: str, enabled: bool, max_position: str) -> dict:
        return self.request("PUT", f"/stocks/whitelist/{symbol}", {
            "symbol": symbol,
            "enabled": enabled,
            "max_position_notional": max_position,
        })

    def delete_whitelist(self, symbol: str) -> dict:
        return self.request("DELETE", f"/stocks/whitelist/{symbol}")

    def limits(self) -> dict:
        return self.request("GET", "/stocks/limits")

    def put_limits(self, order: str, symbol: str, total: str, daily_loss: Optional[str] = None) -> dict:
        payload = {
            "max_order_notional": order,
            "max_symbol_exposure": symbol,
            "max_managed_exposure": total,
        }
        if daily_loss is not None:
            payload["daily_loss_limit"] = daily_loss
        return self.request("PUT", "/stocks/limits", payload)

    def quote(self, symbol: str) -> dict:
        value = self.request("GET", f"/stocks/quotes/{symbol}")
        return value if isinstance(value, dict) else {}

    def market_status(self, symbol: str) -> dict:
        value = self.request("GET", f"/stocks/market-status/{symbol}")
        return value if isinstance(value, dict) else {}

    def preview(self, config: dict) -> dict:
        return self.request("POST", "/stocks/executors/preview", {
            "executor_config": config,
            "controller_id": "telegram-management-bot",
        })

    def preview_order(self, payload: dict) -> dict:
        return self.request("POST", "/stocks/order-executors/preview", payload)

    def preview_position(self, payload: dict) -> dict:
        return self.request("POST", "/stocks/position-executors/preview", payload)

    def create(self, config: dict) -> dict:
        return self.request("POST", "/stocks/executors", {
            "executor_config": config,
            "controller_id": "telegram-management-bot",
        })

    def create_order(self, payload: dict) -> dict:
        return self.request("POST", "/stocks/order-executors", payload)

    def create_position(self, payload: dict) -> dict:
        return self.request("POST", "/stocks/position-executors", payload)

    def executor(self, executor_id: str) -> dict:
        return self.request("GET", f"/stocks/executors/{executor_id}")

    def executors(self, active_only: bool = True) -> list[dict]:
        value = self.request("GET", f"/stocks/executors?active_only={'true' if active_only else 'false'}")
        return list(value.get("items", [])) if isinstance(value, dict) else []

    def pause(self, executor_id: str) -> dict:
        return self.request("POST", f"/stocks/executors/{executor_id}/cancel")

    def close(self, executor_id: str) -> dict:
        return self.request("POST", f"/stocks/executors/{executor_id}/close")

    def reduce(self, executor_id: str, amount: str, request_id: str) -> dict:
        return self.request("POST", f"/stocks/executors/{executor_id}/reduce", {
            "amount": amount, "request_id": request_id,
        })

    def scheduled(self, active_only: bool = True) -> list[dict]:
        value = self.request(
            "GET", f"/stocks/scheduled-executors?active_only={'true' if active_only else 'false'}"
        )
        return list(value.get("items", [])) if isinstance(value, dict) else []

    def scheduled_detail(self, schedule_id: str) -> dict:
        value = self.request("GET", f"/stocks/scheduled-executors/{schedule_id}")
        return value if isinstance(value, dict) else {}

    def refresh_scheduled(self, schedule_id: str) -> dict:
        value = self.request("POST", f"/stocks/scheduled-executors/{schedule_id}/refresh")
        return value if isinstance(value, dict) else {}

    def cancel_scheduled(self, schedule_id: str) -> dict:
        value = self.request("POST", f"/stocks/scheduled-executors/{schedule_id}/cancel")
        return value if isinstance(value, dict) else {}


class ContractReader:
    def __init__(self, grid_path: Path, dca_path: Path, inventory_path: Path, runtime_risk_path: Path | None = None):
        self.paths = {"grid": grid_path, "dca": dca_path, "inventory": inventory_path}
        self.runtime_risk_path = runtime_risk_path

    @staticmethod
    def _read(path: Path) -> tuple[dict, Optional[str]]:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            return (value if isinstance(value, dict) else {}), None
        except Exception as exc:
            return {}, f"{path.name}: {type(exc).__name__}"

    def snapshot(self) -> dict:
        result: dict[str, Any] = {"generated_at": time.time(), "sources": {}, "errors": [],
                                  "errors_by_source": {"runtime_risk": []},
                                  "runtime_risk_required": self.runtime_risk_path is not None}
        for name, path in self.paths.items():
            value, error = self._read(path)
            result["sources"][name] = value
            if error:
                result["errors"].append(error)
            else:
                stamp = value.get("generated_at") if name == "inventory" else value.get("last_success_at")
                try:
                    try:
                        timestamp = float(stamp)
                    except (TypeError, ValueError):
                        timestamp = datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp()
                    age = time.time() - timestamp
                    if not -30 <= age <= 180:
                        raise ValueError("stale")
                except (TypeError, ValueError, OverflowError):
                    result["errors"].append(f"{name}：时间缺失、过期或异常")
        if self.runtime_risk_path is not None:
            value, error = self._read(self.runtime_risk_path)
            result["sources"]["runtime_risk"] = value
            if error or not self._valid_runtime_export(value):
                result["errors_by_source"]["runtime_risk"].append("Grid运行风险导出缺失、过期或异常")
        return result

    @staticmethod
    def errors_for_strategy(snapshot: dict, strategy: str) -> list:
        """Only this explicitly Grid-only source is exempt for DCA.

        Existing shared errors and unknown source categories stay blocking.
        Error-message text is never used to decide its scope.
        """
        common = snapshot.get("errors", [])
        scoped = snapshot.get("errors_by_source", {})
        if not isinstance(common, list) or not isinstance(scoped, dict):
            return ["风控错误证据结构异常"]
        result = list(common)
        for source, errors in scoped.items():
            if not isinstance(errors, list) or any(not isinstance(error, str) for error in errors):
                result.append("风控错误来源结构异常")
            elif not (strategy == "dca" and source == "runtime_risk"):
                result.extend(errors)
        return result

    @staticmethod
    def _valid_runtime_export(value: Any) -> bool:
        try:
            grid = value["grid"]
            continuous = grid["continuous_risk"]
            stamp = value["generated_at"]
            try:
                timestamp = float(stamp)
            except (TypeError, ValueError):
                timestamp = datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp()
            return (value.get("schema") == "runtime-risk-review-v1"
                    and -5 <= time.time() - timestamp <= 180
                    and isinstance(grid, dict) and bool(grid.get("bot"))
                    and isinstance(continuous, dict) and continuous.get("mode") in {"off", "observe", "enforce"}
                    and isinstance(grid.get("portfolio_recovery"), dict)
                    and isinstance(grid.get("pair_recovery"), dict))
        except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
            return False

    @staticmethod
    def resume_allowed(strategy: str, snapshot: dict) -> tuple[bool, str]:
        sources = snapshot.get("sources") if isinstance(snapshot, dict) else None
        source = sources.get(strategy) if isinstance(sources, dict) else None
        if not isinstance(source, dict) or not source:
            return False, "风控合同不可用"
        try:
            age = time.time() - float(source["last_success_at"])
            valid_time = -5 <= age <= 180
        except (KeyError, ValueError, TypeError, OverflowError):
            valid_time = False
        if not valid_time or ContractReader.errors_for_strategy(snapshot, strategy):
            return False, "风控合同已过期"
        bots = source.get("bots", {})
        if not isinstance(bots, dict) or any(not isinstance(row, dict) for row in bots.values()):
            return False, "风控合同结构异常"
        current = [source, *bots.values()]
        runtime = sources.get("runtime_risk", {})
        grid = runtime.get("grid", {}) if isinstance(runtime, dict) else None
        if strategy == "grid" and (snapshot.get("runtime_risk_required") or "runtime_risk" in sources):
            if not ContractReader._valid_runtime_export(runtime):
                return False, "运行风险证据缺失、过期或异常"
            try:
                bot = grid["bot"]
                latest = bots[bot]["latest"]
                age = time.time() - float(latest["observed_at"])
                digest = grid["runtime_sha256"]
                inventory = sources["inventory"]
                running = inventory["runtime"]["robots"][bot]["running"]
                source_stamp = float(grid["source_time"])
                source_age = time.time() - source_stamp
                inventory_age = time.time() - float(inventory["generated_at"])
                if (not -5 <= age <= 90 or not isinstance(digest, str)
                        or re.fullmatch("[0-9a-f]{64}", digest) is None
                        or latest["runtime_state_sha256"] != digest or type(running) is not bool
                        or source_stamp <= 0 or not -5 <= source_age or (running and source_age > 90)
                        or not -5 <= inventory_age <= 90 or inventory.get("sources_healthy") is not True):
                    raise ValueError("runtime observation mismatch")
                expected = {"BTC-FDUSD", "ETH-FDUSD"}
                if set(grid["ledgers"]) != expected or set(grid["pair_recovery"]) != expected:
                    raise ValueError("runtime scope mismatch")
                for pair in expected:
                    values = (grid["ledgers"][pair]["base"], latest["pairs"][pair]["owned_base"],
                              inventory["assets"][pair.split("-")[0]]["owners"]["grid:" + bot])
                    quantities = [Decimal(str(value)) for value in values if not isinstance(value, bool)]
                    if (len(quantities) != 3 or any(not q.is_finite() or q < 0 for q in quantities)
                            or len(set(quantities)) != 1):
                        raise ValueError("runtime owner mismatch")
            except (KeyError, ValueError, TypeError, AttributeError, ArithmeticError, OverflowError):
                return False, "运行来源或归属证据不一致"
        if strategy == "grid" and not isinstance(grid, dict):
            return False, "运行风险证据异常"
        if strategy == "grid" and grid:
            if not isinstance(grid.get("pair_recovery"), dict) or not isinstance(grid.get("portfolio_recovery"), dict):
                return False, "运行风险证据异常"
            current += [grid["portfolio_recovery"], *grid["pair_recovery"].values()]
        for row in current:
            if not isinstance(row, dict) or not isinstance(row.get("recovery", {}), dict):
                return False, "风控合同结构异常"
            phase = str(row.get("recovery", {}).get("phase", row.get("phase", ""))).upper()
            if row.get("tripped") is True or row.get("latched") is True or phase == "LATCHED":
                return False, "存在锁存故障"
            if row.get("fail_closed") is True or phase == "FAIL_CLOSED":
                return False, "存在完整性 Fail-Closed"
            if phase in {"EXITING", "COOLDOWN", "REENTRY"}:
                return False, "退出或恢复阶段尚未完成"
        continuous = grid.get("continuous_risk", {}) if strategy == "grid" and grid else source.get("continuous_risk", {})
        if not isinstance(continuous, dict) or (continuous and continuous.get("mode") not in {"off", "observe", "enforce"}):
            return False, "累计风险预算证据异常"
        if continuous.get("mode") == "enforce":
            currency = "FDUSD" if strategy == "grid" else "USDT"
            pairs = continuous.get("pairs")
            if not isinstance(pairs, dict) or set(pairs) != {"BTC-" + currency, "ETH-" + currency}:
                return False, "累计风险预算证据不完整"
            decisions = [continuous.get("portfolio"), *pairs.values()]
            if any(not isinstance(row, dict) or row.get("source_valid") is not True
                   or row.get("status") != "HEALTHY" or row.get("latched") is not False
                   or row.get("ordinary_entry_allowed") is not True for row in decisions):
                return False, "累计风险预算需要人工复核"
        inventory = sources.get("inventory", {})
        assets = inventory.get("assets", {}) if isinstance(inventory, dict) else None
        if not isinstance(assets, dict):
            return False, "库存归属证据异常"
        for row in [source, *assets.values()]:
            if not isinstance(row, dict) or "ownership_deficit" not in row:
                continue
            try:
                deficit = Decimal(str(row["ownership_deficit"]))
                if not deficit.is_finite() or deficit < 0:
                    raise ValueError("invalid deficit")
                if deficit > 0:
                    return False, "库存归属存在缺口"
            except (ValueError, ArithmeticError):
                return False, "库存归属证据异常"
        return True, "当前合同未发现恢复阻塞"


class OperationsReportReader:
    """Read the report service's canonical trading status and owned-MTM snapshots."""

    def __init__(
        self, status_path: Path, profit_db_path: Path, max_age_seconds: int = 300,
        *, current_errors_path: Path | None = None,
    ):
        self.status_path = status_path
        self.profit_db_path = profit_db_path
        self.max_age_seconds = max_age_seconds
        self.current_errors_path = current_errors_path

    @staticmethod
    def _iso_timestamp(value: Any) -> float:
        text = str(value or "").strip()
        if not text:
            return 0.0
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return 0.0

    def status(self) -> dict:
        try:
            payload = json.loads(self.status_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ServiceError(f"运行状态快照不可用：{type(exc).__name__}") from exc
        robots = payload.get("robots", []) if isinstance(payload, dict) else []
        if not isinstance(robots, list) or not robots:
            raise ServiceError("运行状态快照没有机器人数据")
        generated_at = self._iso_timestamp(payload.get("generated_at"))
        age = time.time() - generated_at if generated_at else float("inf")
        if age > self.max_age_seconds:
            raise ServiceError(f"运行状态快照已过期（{int(age)}秒）")
        return {"generated_at": generated_at, "age_seconds": max(0.0, age), "robots": robots}

    def profits(self) -> dict:
        try:
            uri = self.profit_db_path.resolve().as_uri() + "?mode=ro"
            connection = sqlite3.connect(uri, uri=True, timeout=3)
            try:
                connection.execute("BEGIN")
                rows = connection.execute(
                    "SELECT p.strategy,p.pair,p.observed_at,p.mtm_quote,p.equity,"
                    "p.drawdown_pct,p.payload_json FROM profit_snapshot p "
                    "JOIN (SELECT strategy,pair,MAX(observed_at) AS latest "
                    "FROM profit_snapshot GROUP BY strategy,pair) x "
                    "ON p.strategy=x.strategy AND p.pair=x.pair AND p.observed_at=x.latest "
                    "ORDER BY p.strategy,p.pair"
                ).fetchall()
                anchors: dict[tuple[str, str, int], tuple[float, float] | None] = {}
                for strategy, pair, observed_at, *_ in rows:
                    latest = float(observed_at or 0)
                    for hours in (4, 24, 168):
                        target = latest - hours * 3600
                        anchor = connection.execute(
                            "SELECT observed_at,mtm_quote FROM profit_snapshot "
                            "WHERE strategy=? AND pair=? AND observed_at<=? "
                            "AND mtm_quote IS NOT NULL ORDER BY observed_at DESC LIMIT 1",
                            (strategy, pair, target),
                        ).fetchone()
                        anchors[(str(strategy), str(pair), hours)] = (
                            None if anchor is None else (float(anchor[0]), float(anchor[1]))
                        )
            finally:
                connection.close()
        except Exception as exc:
            raise ServiceError(f"收益快照不可用：{type(exc).__name__}") from exc
        if not rows:
            raise ServiceError("收益快照没有机器人数据")
        result = []
        newest = 0.0
        oldest = float("inf")
        now = time.time()
        for strategy, pair, observed_at, mtm, equity, drawdown, payload_json in rows:
            try:
                payload = json.loads(payload_json or "{}")
            except (TypeError, json.JSONDecodeError):
                payload = {}
            observed = float(observed_at or 0)
            newest = max(newest, observed)
            oldest = min(oldest, observed)
            cumulative = mtm
            if cumulative is None and isinstance(payload, dict):
                cumulative = payload.get("all_time_mtm_quote")
                if cumulative is None and isinstance(payload.get("profit"), dict):
                    cumulative = payload["profit"].get("all_time_mtm_quote")
            profit = {"all_time_mtm_quote": cumulative}
            complete: dict[str, bool] = {}
            for hours, key in (
                (4, "four_hour_mtm_quote"),
                (24, "twenty_four_hour_mtm_quote"),
                (168, "seven_day_mtm_quote"),
            ):
                anchor = anchors.get((str(strategy), str(pair), hours))
                target = observed - hours * 3600
                valid_anchor = bool(
                    anchor is not None
                    and target - anchor[0] <= self.max_age_seconds
                )
                complete[key] = valid_anchor
                profit[key] = (
                    None if cumulative is None or not valid_anchor
                    else float(cumulative) - float(anchor[1])
                )
            row_age = now - observed if observed else float("inf")
            result.append({
                "strategy": str(strategy), "pair": str(pair), "observed_at": observed,
                "age_seconds": max(0.0, row_age),
                "data_status": "FRESH" if row_age <= self.max_age_seconds else "STALE",
                "mtm_quote": mtm, "equity": equity, "drawdown_pct": drawdown,
                "profit": profit, "window_complete": complete,
            })
        age = now - oldest if oldest != float("inf") else float("inf")
        return {"observed_at": newest, "age_seconds": max(0.0, age), "robots": result}

    def current_errors(self) -> dict:
        if self.current_errors_path is None:
            return {"generated_at": time.time(), "age_seconds": 0.0, "errors": []}
        try:
            payload = json.loads(self.current_errors_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ServiceError(f"当前异常快照不可用：{type(exc).__name__}") from exc
        rows = payload.get("errors", []) if isinstance(payload, dict) else []
        if not isinstance(rows, list):
            raise ServiceError("当前异常快照格式错误")
        generated_at = self._iso_timestamp(payload.get("generated_at"))
        age = time.time() - generated_at if generated_at else float("inf")
        if age > self.max_age_seconds * 2:
            raise ServiceError(f"当前异常快照已过期（{int(age)}秒）")
        return {
            "generated_at": generated_at,
            "age_seconds": max(0.0, age),
            "errors": [row for row in rows if isinstance(row, dict) and row.get("active")],
        }


class ParameterCatalogReader:
    """Read the report service's sanitized parameter and evidence contracts."""

    def __init__(self, catalog_path: Path, evidence_catalog_path: Path,
                 report_root: Path, max_age_seconds: int = 300):
        self.catalog_path = catalog_path
        self.evidence_catalog_path = evidence_catalog_path
        self.report_root = report_root.resolve()
        self.max_age_seconds = max_age_seconds

    @staticmethod
    def _load(path: Path) -> dict:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ServiceError(f"参数合同不可用：{type(exc).__name__}") from exc
        if not isinstance(value, dict):
            raise ServiceError("参数合同格式无效")
        return value

    @staticmethod
    def _iso_timestamp(value: Any) -> float:
        text = str(value or "").strip()
        if not text:
            return 0.0
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return 0.0

    def catalog(self) -> dict:
        value = self._load(self.catalog_path)
        generated = self._iso_timestamp(value.get("generated_at"))
        age = time.time() - generated if generated else float("inf")
        if age > self.max_age_seconds:
            raise ServiceError(f"参数合同已过期（{int(age)}秒）")
        value["age_seconds"] = max(0.0, age)
        return value

    def evidence(self) -> dict:
        return self._load(self.evidence_catalog_path)

    def evidence_set(self, set_id: str) -> Optional[dict]:
        return next((item for item in self.evidence().get("sets", [])
                     if item.get("evidence_set_id") == set_id), None)

    def attachment(self, set_id: str, strategy: str, asset: str, window: str) -> dict:
        evidence = self.evidence_set(set_id)
        if not evidence:
            raise ServiceError("证据集不存在")
        item = next((row for row in evidence.get("attachments", [])
                     if row.get("strategy") == strategy
                     and str(row.get("pair", "")).split("-", 1)[0] == asset
                     and row.get("window") == window), None)
        if not item:
            raise ServiceError("所选证据图片不存在")
        path = (self.report_root / str(item.get("relative_path", ""))).resolve()
        try:
            path.relative_to(self.report_root)
        except ValueError as exc:
            raise ServiceError("证据路径越界") from exc
        if not path.is_file():
            raise ServiceError("证据文件缺失")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != item.get("sha256"):
            raise ServiceError("证据文件哈希不匹配")
        return {**item, "path": str(path), "notice": evidence.get("notice")}

    def model_attachment(self, release_sha256: str, model_sha256: str,
                         strategy: str, asset: str, window: str = "360d") -> dict:
        """Return only evidence bound to both the exact release and exact model."""
        if not release_sha256 or not model_sha256:
            raise ServiceError("模型身份不完整，不能读取证据")
        evidence_sets = [item for item in self.evidence().get("sets", [])
                         if item.get("release_sha256") == release_sha256
                         and item.get("production_model_sha256") == model_sha256]
        for evidence in evidence_sets:
            if any(row.get("strategy") == strategy
                   and str(row.get("pair", "")).split("-", 1)[0] == asset
                   and row.get("window") == window for row in evidence.get("attachments", [])):
                return self.attachment(str(evidence["evidence_set_id"]), strategy, asset, window)
        raise ServiceError("当前模型精确360天回测缺失")

    def history(self, digest_prefix: str) -> dict:
        catalog = self.catalog()
        match = next((item for item in catalog.get("history", [])
                      if str(item.get("catalog_sha256", "")).startswith(digest_prefix)), None)
        if not match:
            raise ServiceError("历史参数版本不存在")
        digest = str(match["catalog_sha256"])
        path = (self.report_root / "management" / "history" / f"{digest}.json").resolve()
        try:
            path.relative_to(self.report_root)
        except ValueError as exc:
            raise ServiceError("历史参数路径越界") from exc
        return self._load(path)
