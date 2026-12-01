from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import signal
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_DOWN
from pathlib import Path
from typing import Any, Mapping, Optional

from management_bot.approvals import ApprovalStore
from management_bot.btc_v23_approval import (
    AUTO_DEFAULT_DECISION, AUTOMATIC_APPROVAL_MODE, BTCV23ApprovalStore, CHECK_LABELS, PHASE_LABELS,
)
from management_bot import november_charts
from management_bot.clients import (
    ContractReader, HummingbotClient, OperationsReportReader, ParameterCatalogReader,
    ServiceError, StocksClient,
)
from management_bot.config import Settings
from management_bot import stock_chat
from management_bot.stock_desk import StockDesk
from management_bot.stock_miniapp import MiniApp
from management_bot.storage import BotStore
from management_bot.system_metrics import HostSystemMetrics
from management_bot.telegram_api import TelegramAPI, TelegramError
from management_bot.risk_display import render_risk
from management_bot.risk_display import RichText
from management_bot import parameter_display, scheduled_display
from management_bot.parameter_display import permission_cn as _permission_cn, state_cn as _state_cn
from management_bot import trading_view
from management_bot import simple_audit_view
from management_bot import recovery_reviews
from management_bot import rolling_evidence as rolling
from html import escape


logger = logging.getLogger("trading-management-bot")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
BEIJING_TZ = timezone(timedelta(hours=8))


HOME_ROWS = [
    [("📊 系统总览", "m:overview"), ("💰 盈亏报告", "m:profit")],
    [("🟦 Grid", "m:bot:grid"), ("🟩 DCA", "m:dca")],
    [("📈 Stock", "m:stock"), ("🛡 风控状态", "m:risk")],
    [("🧠 模型审批", "m:approvals"), ("⚠️ 当前异常", "m:errors")],
    [("⚙️ 模型与参数", "m:models"), ("🔧 系统维护", "m:maintenance")],
    [("🔎 简单稽核", "m:simple_audit")],
]

BOT_COMMANDS = [
    {"command": "start", "description": "打开管理主菜单"},
    {"command": "status", "description": "查看OCI主机资源状态"},
    {"command": "profit", "description": "查看 Grid / DCA / Stock 盈亏"},
]

COMMAND_ROUTES = {
    "/start": "m:home",
    "/menu": "m:home",
    "/status": "m:overview",
    "/profit": "m:profit",
    "/stocks": "m:stock-desk",
}


def _d(value: Any, default: str = "0") -> Decimal:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError("请输入有效数字")
    if not result.is_finite() or result <= 0:
        raise ValueError("数值必须大于0")
    return result


def _quote_price(payload: dict, side: str) -> Decimal:
    bid = Decimal(str(payload.get("bidPrice", payload.get("bid", "0")) or "0"))
    ask = Decimal(str(payload.get("askPrice", payload.get("ask", "0")) or "0"))
    price = ask if side == "BUY" else bid
    if price <= 0:
        price = bid if bid > 0 else ask
    if price <= 0:
        raise ValueError("没有可用的最新报价")
    return price


def _quote_timestamp(payload: dict) -> Optional[float]:
    for key in ("T", "E", "eventTime", "quoteTime", "updateTime", "timestamp", "time"):
        value = payload.get(key)
        if value in (None, ""):
            continue
        try:
            result = float(value)
        except (TypeError, ValueError):
            try:
                return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
            except ValueError:
                continue
        if result > 10**12:
            result /= 1000
        return result
    return None


def _safe_text(value: Any, limit: int = 500) -> str:
    return str(value).replace("`", "'")[:limit]


def _reason_cn(value: Any) -> str:
    raw = str(value or "").strip()
    return {
        "long_risk_gate_clear": "模型允许新增BUY",
        "no_active_fomc_window": "当前无FOMC限制窗口",
        "macro_state_healthy": "宏观状态正常",
        "not_triggered": "未触发",
        "all_sources_fresh": "全部数据源新鲜",
        "already_classified_dust": "仅有已归类Dust，不影响交易",
        "orders_submitted": "挂单已正常提交",
        "ACTIVE": "处于正常交易阶段",
        "runtime_consumed_current_gates": "运行时已应用当前门控",
        "unchanged": "控制器已同步",
        "insufficient_quote_budget": "报价币预算不足，仅告警",
        "ordinary_sell_creation_disabled_protective_exits_allowed": (
            "普通SELL建仓关闭，保护性退出仍允许"
        ),
    }.get(raw, _safe_text(raw or "无附加原因", 140))


class TradingManagementBot:
    def __init__(self, settings: Settings):
        self.settings = settings
        settings.state_dir.mkdir(parents=True, exist_ok=True)
        settings.approval_decision_root.mkdir(parents=True, exist_ok=True)
        self.store = BotStore(settings.state_dir / "management_bot.sqlite", settings.session_ttl_seconds)
        self.stock_desk = StockDesk(self.store.path, notify_private_chat=True)
        self.miniapp = MiniApp(settings, self.stock_desk) if settings.stocks_miniapp_public_url else None
        self.rolling = rolling.RollingEvidence(settings.rolling_root, self.store)
        self.telegram = TelegramAPI(settings.read_token())
        self.hummingbot = HummingbotClient(
            settings.hummingbot_api_url,
            settings.hummingbot_api_username,
            settings.hummingbot_api_password,
        )
        self.stocks = StocksClient(
            settings.stocks_api_url,
            settings.stocks_api_username,
            settings.stocks_api_password,
        )
        self.contracts = ContractReader(
            settings.grid_guard_path, settings.dca_guard_path, settings.inventory_path,
            settings.reports_root / "guard_contracts" / "runtime_risk.json",
        )
        self.reports = OperationsReportReader(
            settings.trading_status_path,
            settings.profit_snapshot_db_path,
            settings.operations_report_max_age_seconds,
            current_errors_path=settings.current_runtime_errors_path,
        )
        self.parameters = ParameterCatalogReader(
            settings.parameter_catalog_path,
            settings.model_evidence_catalog_path,
            settings.reports_root,
            settings.operations_report_max_age_seconds,
        )
        self.approvals = ApprovalStore(
            settings.approval_request_root,
            settings.approval_evidence_root,
            settings.approval_decision_root,
        )
        self.btc_v23_approvals = BTCV23ApprovalStore(
            settings.btc_v23_approval_request_root,
            settings.btc_v23_approval_evidence_root,
            settings.btc_v23_approval_decision_root,
        )
        self.system_metrics = HostSystemMetrics(
            proc_stat=settings.host_proc_stat_path,
            proc_meminfo=settings.host_proc_meminfo_path,
            proc_loadavg=settings.host_proc_loadavg_path,
            proc_uptime=settings.host_proc_uptime_path,
            root_disk=settings.host_root_disk_path,
            extra_disk=settings.host_extra_disk_path,
        )
        self.running = True

    def stop(self, *_: Any) -> None:
        self.running = False

    def _authorized(self, user_id: int, chat_id: int, chat_type: str) -> bool:
        return user_id == self.settings.admin_user_id and chat_id == user_id and chat_type == "private"

    def _stock_desk_rows(self) -> list[list[tuple[str, str]]]:
        if not self.miniapp:
            return []
        url = self.settings.stocks_miniapp_public_url.rstrip("/") + "/?entry=menu"
        return [[("打开美股交易台", url)]]

    def _home(self) -> tuple[str, list[list[tuple[str, str]]]]:
        return (
            "🐷 交易系统维护管理 Bot V3\n\n"
            "Grid / DCA / Stock 的交易判断仍由各自风控容器负责。\n"
            "请选择功能：",
            [*self._stock_desk_rows(), *HOME_ROWS],
        )

    def _command_route(self, route: str) -> tuple[str, list[list[tuple[str, str]]]]:
        if route == "m:home":
            return self._home()
        if route == "m:overview":
            return self._overview(), [[("🔄 刷新", "m:overview"), ("🏠 主菜单", "m:home")]]
        if route == "m:profit":
            return self._profit(), [[("🔄 刷新", "m:profit"), ("🏠 主菜单", "m:home")]]
        if route == "m:stock-desk":
            rows = self._stock_desk_rows()
            return ("美股交易台" if rows else "当前未启用美股交易小程序",
                    [*rows, [("🏠 主菜单", "m:home")]])
        raise ValueError("未知命令页面")

    @staticmethod
    def _back(target: str = "m:home") -> list[list[tuple[str, str]]]:
        return [[("⬅️ 返回", target), ("🏠 主菜单", "m:home")]]

    def _edit_or_send(self, chat_id: int, message_id: Optional[int], text: str,
                      rows: Optional[list[list[tuple[str, str]]]] = None) -> dict:
        if message_id:
            try:
                value = self.telegram.edit(chat_id, message_id, text, rows)
                return value if isinstance(value, dict) else {"message_id": message_id}
            except TelegramError:
                pass
        return self.telegram.send(chat_id, text, rows)

    def _api_bots(self) -> dict:
        value = self.hummingbot.status().get("data", {})
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _bot_line(name: str, raw: dict) -> str:
        status = str(raw.get("status", "unknown")).lower()
        chinese = {
            "running": "运行中", "stopped": "已停止", "starting": "启动中",
            "stopping": "停止中", "error": "错误",
        }.get(status, "状态未知")
        return f"• {name}：{chinese}"

    def _overview(self) -> str:
        lines = ["📊 系统总览 · OCI主机", "",
                 datetime.now(BEIJING_TZ).strftime("查询时间：%Y-%m-%d %H:%M:%S（北京时间）"),
                 "", "🖥 OCI宿主机资源"]
        try:
            metrics = self.system_metrics.snapshot()
        except Exception as exc:
            lines.append(f"⚪ 宿主机指标：不可用（{type(exc).__name__}）")
            return "\n".join(lines)
        cpu = metrics.get("cpu")
        load = metrics.get("load")
        if cpu:
            load_text = (
                f"｜Load {load['one']:.2f}/{load['five']:.2f}/{load['fifteen']:.2f}"
                if load else ""
            )
            lines.append(
                f"{self._resource_icon(cpu['used_pct'])} CPU：{cpu['used_pct']:.1f}% "
                f"/ {cpu['cores']}核{load_text}"
            )
        else:
            lines.append("⚪ CPU：数据不可用")
        memory = metrics.get("memory")
        if memory:
            lines.append(
                f"{self._resource_icon(memory['used_pct'])} 内存："
                f"{self._gib(memory['used_bytes'])}/{self._gib(memory['total_bytes'])} GiB "
                f"（{memory['used_pct']:.1f}%）｜可用 {self._gib(memory['available_bytes'])} GiB"
            )
        else:
            lines.append("⚪ 内存：数据不可用")
        disks = metrics.get("disks", {})
        for key, label in (("root", "根盘 /"), ("extra", "数据盘 extra_drive")):
            disk = disks.get(key)
            if disk:
                lines.append(
                    f"{self._resource_icon(disk['used_pct'])} {label}："
                    f"{self._gib(disk['used_bytes'])}/{self._gib(disk['total_bytes'])} GiB "
                    f"（{disk['used_pct']:.1f}%）｜可用 {self._gib(disk['available_bytes'])} GiB"
                )
            else:
                lines.append(f"⚪ {label}：数据不可用")
        uptime = metrics.get("uptime_seconds")
        if uptime is not None:
            days, remainder = divmod(int(uptime), 86400)
            hours = remainder // 3600
            lines.append(f"• 宿主机运行：{days}天{hours}小时")
        if metrics.get("errors"):
            lines.append("• 指标降级：" + ", ".join(metrics["errors"]))
        return "\n".join(lines)

    @staticmethod
    def _resource_icon(percent: float) -> str:
        if percent >= 85:
            return "🔴"
        if percent >= 70:
            return "🟠"
        return "🟢"

    @staticmethod
    def _gib(value: Any) -> str:
        return f"{float(value) / (1024 ** 3):.1f}"

    def _profit(self) -> str:
        try:
            snapshot = self.reports.profits()
        except Exception as exc:
            snapshot = None
            reports_error = _safe_text(exc, 160)
        else:
            reports_error = None

        def amount(value: Any, quote: str) -> str:
            try:
                return f"{Decimal(str(value)):+.4f} {quote}"
            except (InvalidOperation, TypeError, ValueError):
                return "无可信数据"

        lines = ["💰 Grid / DCA / Stock 收益"]
        if snapshot is None:
            lines.append(f"\n🟦 Grid / 🟩 DCA\n• 数据不可用：{reports_error}")
        else:
            lines.append(f"Grid/DCA最旧数据年龄：{int(snapshot['age_seconds'])}秒")
            indexed = {
                (str(row.get("strategy")), str(row.get("pair"))): row
                for row in snapshot["robots"]
            }
            expected = {
                "grid": ("BTC-FDUSD", "ETH-FDUSD"),
                "dca": ("BTC-USDT", "ETH-USDT"),
            }
            for strategy, title in (("grid", "🟦 Grid"), ("dca", "🟩 DCA")):
                lines.extend(("", title))
                for pair in expected[strategy]:
                    row = indexed.get((strategy, pair))
                    if row is None:
                        lines.append(f"• {pair}：数据不可用（缺少收益快照）")
                        continue
                    if str(row.get("data_status", "FRESH")).upper() != "FRESH":
                        lines.append(
                            f"• {pair}：数据不可用（快照已过期 {int(row.get('age_seconds', 0))}秒）"
                        )
                        continue
                    quote = pair.split("-")[-1]
                    profit = row.get("profit", {})
                    complete = row.get("window_complete", {})

                    def window(key: str) -> str:
                        if complete and not complete.get(key, False):
                            return "样本不足"
                        return amount(profit.get(key), quote)

                    lines.append(
                        f"• {pair}\n"
                        f"  4h {window('four_hour_mtm_quote')}｜"
                        f"24h {window('twenty_four_hour_mtm_quote')}\n"
                        f"  7d {window('seven_day_mtm_quote')}｜"
                        f"累计 {amount(profit.get('all_time_mtm_quote'), quote)}"
                    )
        lines.append("\n口径：Grid/DCA 使用各机器人归属的 MTM，按各自币种统计。")
        return "\n".join(lines)

    def _risk(self) -> str:
        try:
            snapshot = self.reports.status()
        except Exception as exc:
            return f"🛡 风控状态\n\n数据不可用：{_safe_text(exc)}"
        return render_risk(snapshot["robots"], snapshot["age_seconds"], _state_cn, _reason_cn)

    @staticmethod
    def _risk_rows() -> list[list[tuple[str, str]]]:
        return [
            [("Grid BTC", "r:grid:BTC-FDUSD"), ("Grid ETH", "r:grid:ETH-FDUSD")],
            [("DCA BTC", "r:dca:BTC-USDT"), ("DCA ETH", "r:dca:ETH-USDT")],
            [("🏠 主菜单", "m:home")],
        ]

    def _risk_detail(self, strategy: str, pair: str, page: int = 0) -> str:
        try:
            snapshot = self.reports.status()
        except Exception as exc:
            return f"🛡 风控详情\n\n数据不可用：{_safe_text(exc)}"
        robot = next((
            item for item in snapshot["robots"]
            if str(item.get("strategy")) == strategy and str(item.get("pair")) == pair
        ), None)
        if not robot:
            return f"🛡 风控详情\n\n没有找到 {strategy.upper()} {pair} 的状态。"
        return render_risk([robot], snapshot["age_seconds"], _state_cn, _reason_cn, detail=True, page=page)

    def _errors(self) -> str:
        blockers: list[str] = []
        warnings: list[str] = []
        normal = 0
        total = 0
        normal_pairs: set[tuple[str, str]] = set()
        try:
            status = self.reports.status()
            for robot in status["robots"]:
                total += 1
                pair = str(robot.get("pair", "未知交易对"))
                strategy = str(robot.get("strategy", "")).upper()
                permissions = robot.get("final_permissions", {})
                buy = "放行" if permissions.get("buy_enabled") else "阻止"
                sell = "放行" if permissions.get("sell_enabled") else "阻止"
                if robot.get("trading_normal"):
                    normal += 1
                    normal_pairs.add((strategy, pair))
                else:
                    reasons = robot.get("blockers", [])
                    reason = "；".join(_safe_text(item, 100) for item in reasons) or "存在生效中的风控门"
                    blockers.append(
                        f"{strategy} {pair}：交易受限，BUY={buy}、SELL={sell}；{reason}"
                    )
                for gate in robot.get("gate_statuses", []):
                    if not isinstance(gate, dict) or not gate.get("applicable", True):
                        continue
                    if gate.get("state") == "ALERT_ONLY":
                        quote = pair.split("-")[-1]
                        warnings.append(
                            f"{strategy} {pair}：可用 {quote} 低于预算提醒值；"
                            "仅告警，BUY/SELL仍放行。"
                        )
                    elif str(gate.get("health", "HEALTHY")).upper() != "HEALTHY" and robot.get("trading_normal"):
                        warnings.append(
                            f"{strategy} {pair}：{gate.get('label', '风控数据')}状态异常，"
                            "当前尚未阻塞交易。"
                        )
        except Exception as exc:
            blockers.append(_safe_text(exc))

        try:
            active_errors = self.reports.current_errors()["errors"]
        except Exception as exc:
            warnings.append(f"当前运行错误状态不可用：{_safe_text(exc)}")
        else:
            for error in active_errors:
                bot_name = str(error.get("bot") or error.get("source") or "未知组件")
                summary = _safe_text(error.get("summary") or "未知运行错误", 140)
                impact = _safe_text(error.get("trading_impact") or "当前权限以风控状态为准", 120)
                if str(error.get("component") or "").startswith("grid_order_execution:"):
                    pair = str(error.get("pair") or "未知交易对")
                    key = ("GRID", pair)
                    if key in normal_pairs:
                        normal_pairs.remove(key)
                        normal -= 1
                    try:
                        duration = max(0, int(time.time() - float(error.get("first_seen_at"))))
                        duration_text = f"已持续 {duration // 60} 分 {duration % 60} 秒"
                    except (ValueError, TypeError, OverflowError):
                        duration_text = "持续时间未记录"
                    orders = error.get("residual_orders") or []
                    lines = [f"GRID {pair}：网格执行异常，{duration_text}", summary]
                    lines.append(f"交易所残留挂单：{len(orders)} 笔")
                    for order in orders[:6]:
                        try:
                            remaining = Decimal(str(order.get("origQty") or "0")) - Decimal(str(order.get("executedQty") or "0"))
                            lines.append(_safe_text(f"{'买' if order.get('side') == 'BUY' else '卖'} @ {order.get('price')}，剩余 {remaining}", 120))
                        except (ValueError, TypeError, InvalidOperation):
                            lines.append("挂单明细暂不可用")
                    lines.append("解除条件：核对订单与成交、确认撤单终态并验证新网格；不清仓、不解除其他风控门。")
                    blockers.append("\n  ".join(lines))
                    continue
                warnings.append(f"{bot_name}：{summary}；{impact}")

        snapshot = self.contracts.snapshot()
        for error in ContractReader.errors_for_strategy(snapshot, "grid"):
            blockers.append(f"风控合同不可用：{error}")

        lines = ["⚠️ 当前异常"]
        if blockers:
            lines.append(f"结论：🔴 {len(blockers)}项正在影响或可能影响交易；正常交易 {normal}/{total}。")
            lines.extend(("", "交易阻塞："))
            lines.extend(f"• {item}" for item in blockers)
        else:
            lines.append(f"结论：✅ {normal}/{total} 正常交易；没有生效中的交易阻塞。")
        if warnings:
            lines.extend(("", "提醒（不阻塞交易）："))
            lines.extend(f"• {item}" for item in warnings)
        elif not blockers:
            lines.append("当前也没有需要处理的运行提醒。")
        return "\n".join(lines)

    @staticmethod
    def _pct(value: Any) -> str:
        return parameter_display.pct(value)

    @staticmethod
    def _duration(value: Any) -> str:
        return parameter_display.duration(value)

    def _parameter_catalog(self) -> dict:
        return self.parameters.catalog()

    def _models(self) -> tuple[str, list]:
        return parameter_display.models(self._parameter_catalog())

    def _grid_parameters(self, asset: str) -> tuple[str, list]:
        return parameter_display.grid_parameters(self._parameter_catalog(), asset)

    def _dca_parameters(self, asset: str) -> tuple[str, list]:
        return parameter_display.dca_parameters(self._parameter_catalog(), asset)

    @staticmethod
    def _parameter_text(parameters: Mapping[str, Any]) -> str:
        return parameter_display.parameter_text(parameters)

    def _risk_parameters(self, strategy: str, asset: str) -> tuple[str, list]:
        return parameter_display.risk_parameters(self._parameter_catalog(), strategy, asset)

    @staticmethod
    def _bj_time(value: Any) -> str:
        return parameter_display.bj_time(value)

    @staticmethod
    def _model_status_cn(value: Any) -> str:
        return parameter_display.model_status_cn(value)

    @staticmethod
    def _check_label(value: Any) -> str:
        return parameter_display.check_label(value)

    @staticmethod
    def _model_type_cn(value: Any) -> str:
        return parameter_display.model_type_cn(value)

    @staticmethod
    def _robot_line(active: Mapping[str, Any], strategy: str, pair: str) -> str:
        return parameter_display.robot_line(active, strategy, pair)

    def _v22_model(self) -> tuple[str, list]:
        catalog = self._parameter_catalog()
        text, rows = parameter_display.current_model(catalog)
        release = (catalog.get("models", {}).get("active") or {}).get("release_sha256")
        if isinstance(release, str) and len(release) == 64:
            rows.insert(-2, [("11 月重点回测图", f"p:nov:{release[:16]}")])
        return text, rows

    def _candidate_model(self) -> tuple[str, list]:
        catalog = self._parameter_catalog()
        text, rows = parameter_display.candidate_model(catalog, now=time.time())
        candidates = catalog.get("models", {}).get("candidate") or []
        if candidates and (release := candidates[0].get("release_sha256")):
            rows.insert(-2, [("11 月重点回测图", f"a:{release[:16]}:nov")])
        return text, rows

    def _november_charts_page(self, model, subject, callback, back, chat_id, window=None):
        rows = [[(label, f"{callback}:{key}")] for key, label in november_charts.WINDOWS.items()]
        rows.append([("⬅️ 返回模型证据", back)])
        label = "v22 / v23" if window == "comparison" else model
        title = f"📉 {label} · 11 月重点回测图"
        if window is None:
            return (f"{title}\n同图对比覆盖 11 月 3 日 00:00 至 24 日收盘（台北）。"
                    "\n每次发送 Grid BTC 和 DCA BTC 两张 PNG。", rows)
        evidence = next((row["sha256"] for row in subject.get("attachments", [])
                         if row["path"] == f"{subject['release_sha256']}/weekly_evidence.json"), "")
        try:
            charts = november_charts.images(
                self.settings.btc_v23_approval_evidence_root, model, subject["release_sha256"], window,
                model_sha=subject.get("model_sha256", ""), evidence_sha=evidence,
            )
        except ValueError as error:
            return f"{title}\n{error}。", rows
        for path, robot in charts:
            self.telegram.send_file(chat_id, str(path), f"{label} · {robot} · {november_charts.WINDOWS[window]}")
        return f"{title}\n已发送 {november_charts.WINDOWS[window]}两张回测图。", rows

    def _model_history(self) -> tuple[str, list]:
        return parameter_display.model_history(self._parameter_catalog())

    def _model_history_detail(self, index: int) -> tuple[str, list]:
        return parameter_display.model_history_detail(self._parameter_catalog(), index)

    def _send_model_image(self, parts: list[str], chat_id: int) -> tuple[str, list]:
        scope = parts[2]
        catalog = self._parameter_catalog()
        if scope == "current":
            return "当前模型已改用滚动360天回测，请从最新模型页选择交易对。", self._back("p:model")
        elif scope == "history":
            index, strategy, asset = int(parts[3]), parts[4], parts[5]
            history = catalog.get("models", {}).get("history", [])[:3]
            if index >= len(history):
                raise ValueError("历史模型不存在或列表已更新")
            subject = history[index]
            back = f"p:hist_model:{index}"
        else:
            raise ValueError("不支持的证据范围")
        attachment = self.parameters.model_attachment(
            str(subject.get("release_sha256") or ""), str(subject.get("model_sha256") or ""),
            strategy, asset, "360d",
        )
        quote = "FDUSD" if strategy == "grid" else "USDT"
        self.telegram.send_file(chat_id, attachment["path"],
                                f"v22 {strategy.upper()} {asset}-{quote}｜精确360天回测")
        return "✅ 已发送精确绑定的360天回测图。", [[("返回模型详情", back), ("🏠 主菜单", "m:home")]]

    def _rolling_subject(self, catalog, scope, token):
        models = catalog.get("models", {})
        active = models.get("active") or {}
        if scope == "current":
            return active if str(active.get("release_sha256") or "")[:16] == token else None
        for subject in models.get("candidate") or []:
            release = str(subject.get("release_sha256") or "")
            if (release[:16] == token and release != active.get("release_sha256")
                    and self.approvals.is_rolling_candidate(release)):
                return subject
        return None

    def _request_rolling(self, chat_id, scope, token, wanted, *, requested_at=None):
        if requested_at is None:
            requested_at = time.time()
        back = "p:model" if scope == "current" else "p:candidate"
        catalog = self._parameter_catalog()
        subject = self._rolling_subject(catalog, scope, token)
        if not subject:
            return "模型已切换或候选已撤回，请刷新模型页面。", self._back(back)
        request = rolling.prepare_request(catalog, subject, scope, requested_at)
        self.rolling.subscribe(request, chat_id, wanted)
        # The delivery loop re-verifies all four images before making any upload.
        try:
            cached = bool(rolling.verified_images(self.settings.rolling_root, request))
        except (ValueError, KeyError, OSError):
            cached = False
        message = "已命中同一窗口的已验证回测，正在发至本私聊。" if cached else "已受理滚动360天回测，计算完成后发至本私聊。"
        return (f"{message}\n窗口截止（台北） {rolling.local_time(request['window_end'])}", self._back(back))

    def _rolling_delivery_request(self, catalog, request):
        models = catalog.get("models", {})
        def matches(subject):
            return all(subject.get(k) == request[k] for k in ("release_sha256", "model_sha256"))
        active = models.get("active") or {}
        if request["scope"] == "current":
            if matches(active):
                label = "当前模型"
            elif active.get("release_sha256"):
                label = "查看时的模型（已切换）"
            else:
                label = "查看时的模型（现状待核实）"
        elif matches(active) or any(matches(old) for old in models.get("history", [])):
            label = "查看时的候选（已激活）"
        else:
            subject = self._rolling_subject(catalog, "candidate", request["release_sha256"][:16])
            if not subject or not matches(subject) or subject.get("effective_start") != request.get("candidate_week_start"):
                return None
            label = "候选模型"
        try:
            original_parameters = rolling.snapshot_sha256(rolling.parameter_snapshot(catalog)) != request["parameter_sha256"]
        except (ValueError, TypeError, KeyError):
            original_parameters = True
        return {**request, "delivery_label": label, "original_parameters": original_parameters}

    def _notify_rolling(self):
        pending = self.rolling.pending()
        if not pending:
            return
        try:
            catalog = self._parameter_catalog()
        except ServiceError:
            catalog = {}
        images_by_key = {}
        closed = set()
        for row in pending:
            group = (row["key"], row["scope"], row["chat"])
            if group in closed:
                continue
            if row["chat"] != self.settings.admin_user_id:
                self.rolling.finish(row, group=True)
                closed.add(group)
                continue
            request = json.loads(row["request_json"])
            if not catalog and request["scope"] == "candidate":
                continue
            try:
                delivery = self._rolling_delivery_request(catalog, request)
            except (OSError, ValueError, KeyError):
                continue
            if delivery is None:
                self.telegram.send(row["chat"], "原候选已撤回或已退出审批，已取消本次推送。请从最新模型页查看。")
                self.rolling.finish(row, group=True)
                closed.add(group)
                continue
            try:
                if row["key"] not in images_by_key:
                    images_by_key[row["key"]] = self.rolling.inspect(request)
                images = images_by_key[row["key"]]
                if not images:
                    continue
                with tempfile.TemporaryDirectory(dir=self.settings.state_dir) as scratch:
                    image = Path(scratch) / "rolling.png"
                    rolling.stamp(images[(row["strategy"], row["pair"])], image, delivery)
                    self.telegram.send_file(row["chat"], str(image))
            except (KeyError, ValueError, OSError) as exc:
                last = rolling.last_success(self.settings.rolling_root, request)
                self.telegram.send(row["chat"], f"滚动360天回测暂不可用：{_safe_text(exc, 160)}。\n"
                                   f"本次窗口（台北）：{rolling.local_time(request['window_start'])} 至 {rolling.local_time(request['window_end'])}\n"
                                   f"相同模型和参数最近成功截止（台北）：{rolling.local_time(last) if last else '无已验证记录'}")
                self.rolling.finish(row, group=True)
                closed.add(group)
                continue
            self.rolling.finish(row)

    def _handle_parameters(self, data: str, chat_id: int, *, requested_at=None) -> tuple[str, list]:
        parts = data.split(":")
        action = parts[1] if len(parts) > 1 else "home"
        if action == "nov" and len(parts) in (3, 4):
            active = self._rolling_subject(self._parameter_catalog(), "current", parts[2])
            if not active:
                return "当前模型已切换，请刷新后查看回测图。", self._back("p:model")
            return self._november_charts_page(
                "v22", active, f"p:nov:{parts[2]}", "p:model", chat_id, parts[3] if len(parts) == 4 else None,
            )
        if action == "roll" and len(parts) == 6:
            _, _, scope, token, strategy, asset = parts
            if scope not in {"current", "candidate"} or strategy not in {"grid", "dca"} or asset not in {"BTC", "ETH"}:
                raise ValueError("无效的回测范围")
            pair = f"{asset}-{'FDUSD' if strategy == 'grid' else 'USDT'}"
            return self._request_rolling(chat_id, scope, token, [(strategy, pair)], requested_at=requested_at)
        if action == "probability":
            rows = [
                [("Grid BTC", "p:probability:grid:BTC"), ("Grid ETH", "p:probability:grid:ETH")],
                [("DCA BTC", "p:probability:dca:BTC"), ("DCA ETH", "p:probability:dca:ETH")],
                [("返回模型与参数", "m:models")],
            ]
            if len(parts) == 2:
                return "📈 近一周概率与阈值\n选择机器人，每次发送一张168小时合并曲线PNG。\n仅使用已保存线上记录，缺失历史不重算。", rows
            from management_bot.probability_chart import snapshot, render
            contract_path = self.settings.reports_root / "model_probability_history.json"
            if not contract_path.is_file():
                return "历史曲线尚未生成，请等待报告服务采集后刷新。", rows
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
            # Missing archive is unknown; never silently reuse another risk
            # history source once this consumer uses the canonical contract.
            contract["observed_risk_history"] = {}
            archive = self.settings.reports_root / "risk_history.json"
            if archive.is_file():
                try:
                    history = json.loads(archive.read_text(encoding="utf-8"))
                    if history.get("schema") == "report-risk-history-v1":
                        contract["observed_risk_history"] = history
                except (OSError, ValueError):
                    contract["observed_risk_history"] = {}
            data = snapshot(contract, parts[2], parts[3], time.time())
            path = render(data, self.settings.state_dir / "charts" / f"v22-{parts[2]}-{parts[3]}.png")
            self.telegram.send_file(chat_id, str(path))
            return "✅ 已发送该机器人的近一周曲线。实际覆盖以图中记录时间为准；点击机器人可刷新。", rows
        if action == "grid":
            return self._grid_parameters(parts[2] if len(parts) > 2 else "BTC")
        if action == "dca":
            return self._dca_parameters(parts[2] if len(parts) > 2 else "BTC")
        if action == "risk":
            return self._risk_parameters(
                parts[2] if len(parts) > 2 else "grid",
                parts[3] if len(parts) > 3 else "BTC",
            )
        if action == "model":
            return self._v22_model()
        if action == "candidate":
            return self._candidate_model()
        if action == "model_history":
            return self._model_history()
        if action == "hist_model":
            return self._model_history_detail(int(parts[2]))
        if action == "img":
            return self._send_model_image(parts, chat_id)
        return self._models()

    def _bot_menu(self, key: str) -> tuple[str, list[list[tuple[str, str]]]]:
        return trading_view.page(self.settings.reports_root, 'grid' if key=='grid' else 'dca', reason_cn=_reason_cn)

    def _maintenance_menu(self, key: str) -> tuple[str, list[list[tuple[str, str]]]]:
        definition = self.settings.bots[key]
        name = definition["bot_name"]
        try:
            raw = self._api_bots().get(name, {})
            status = self._bot_line(name, raw)
        except Exception as exc:
            status = f"{name}：数据不可用（{type(exc).__name__}）"
        rows = [
            [("⏸ 停止并撤单", f"mt:{key}:stop"), ("▶️ 恢复", f"mt:{key}:start")],
            [("🔄 安全重启", f"mt:{key}:restart"), ("刷新", f"m:maint:{key}")],
            [("返回系统维护", "m:maintenance"), ("🏠 主菜单", "m:home")],
        ]
        return f"🤖 机器人管理\n\n{status}\n\n变更前会再次预检并要求确认。", rows

    def _dca_menu(self) -> tuple[str, list[list[tuple[str, str]]]]:
        return trading_view.page(self.settings.reports_root, 'dca', reason_cn=_reason_cn)

    def _stock_menu(self) -> tuple[str, list[list[tuple[str, str]]]]:
        try:
            health = self.stocks.health()
        except ServiceError:
            health = {}
        if not isinstance(health, dict):
            health = {}
        mode = str(health.get("runtime_mode", "UNKNOWN")).upper()
        if mode not in {"LIVE", "SHADOW"}:
            return (
                "📈 Stock 管理\n\nRuntime 交易状态不可用。",
                [[("🔄 刷新", "m:stock"), ("🏠 主菜单", "m:home")]],
            )
        status = f"Runtime {health.get('status', 'unknown')} / {mode}"
        order_nav = ([("单笔订单预检", "s:new:order"), ("仓位交易预检", "s:new:position")] if mode == "SHADOW"
                     else [("🧾 单笔订单", "s:new:order"), ("📈 仓位交易", "s:new:position")])
        rows = [
            order_nav,
            [("首报价限价单", "d:rule:session_order"), ("单轮策略", "d:rule:session_round")],
            [("币安账户持仓", "d:b:account:0"), ("已纳管批次", "d:b:managed:0")],
            [("未结委托", "d:b:open:0"), ("订单历史", "d:b:orders:0"), ("逐笔成交", "d:b:trades:0")],
            [("账户权益", "d:b:24h:0"), ("股票行情", "d:quote")],
            [("⏰ 待开市订单", "s:scheduled")],
            [("📋 白名单", "s:whitelist"), ("📏 交易限制", "s:limits")],
            [("Executor管理", "s:positions")],
            [("交易意向与回执", "d:intents")],
            [("🔄 刷新", "m:stock"), ("🏠 主菜单", "m:home")],
        ]
        maintenance_switch = "已开放" if self.settings.mutations_enabled else "已关闭"
        live_authorized = bool(health.get("live_authorized"))
        economic_requests = bool(health.get("economic_requests_enabled"))
        live_switch = "已授权" if (mode == "LIVE" and live_authorized and economic_requests
                                  and self.settings.stocks_live_trading_enabled) else "未授权"
        if self.miniapp:
            rows.insert(0,[("打开美股交易台", self.miniapp.launch(self.settings.admin_user_id))])
        connector = "正常" if health.get("connector_ready") else "未就绪"
        market_phase = str(health.get("market_phase", "UNKNOWN"))
        economic_count = health.get("economic_http_request_count", "-")
        positions = "已更新" if health.get("account_positions_status") == "fresh" else "不可用"
        buy = "允许" if live_switch == "已授权" and health.get("new_risk_enabled") is True else "受限"
        return (
            f"📈 Stock 管理\n\n状态：{status}\n"
            f"配置维护：{maintenance_switch}\n"
            f"LIVE交易：{live_switch}\n"
            f"账户持仓：{positions}｜成交对账：{health.get('history_reconciliation', '未知')}｜新增买入：{buy}\n"
            f"Connector：{connector}｜市场阶段：{market_phase}\n"
            f"Binance真实经济请求计数：{economic_count}\n"
            "旧固定限价单使用延长时段。首报价限价单和单轮策略支持盘中及 24 小时。",
            rows,
        )

    @staticmethod
    def _scheduled_status_cn(status: Any) -> str:
        return {
            "QUEUED": "已排队", "WAITING_SESSION": "等待交易时段",
            "WAITING_PREFLIGHT": "等待开市预检", "ACTIVATING": "正在激活",
            "ACTIVE": "已激活", "CANCELED": "已撤销", "EXPIRED": "已过期",
            "REJECTED": "已拒绝", "FAILED": "创建失败",
        }.get(str(status or "").upper(), str(status or "未知"))

    @staticmethod
    def _target_session_cn(target: Any) -> str:
        return "正式开市（RTH）" if str(target) == "MARKET_OPEN" else "盘前起（EXTENDED）"

    def _stock_scheduled_menu(self, page: int = 0) -> tuple[str, list]:
        items = sorted(self.stocks.scheduled(active_only=True),
                       key=lambda item: (str(item.get("created_at", "")), str(item.get("schedule_id", ""))))
        pages = max(1, (len(items) + 5) // 6)
        page = min(max(0, page), pages - 1)
        lines = ["<b>⏰ 待开市订单</b>", f"共 {len(items)} 笔 · 第 {page + 1}/{pages} 页",
                 "选择订单，查看入场价、止盈止损或撤销。", ""]
        rows = []
        for item in items[page * 6:page * 6 + 6]:
            title = scheduled_display.label(item)
            lines += [escape(title), "状态：" + escape(self._scheduled_status_cn(item.get("status"))), ""]
            rows.append([(title, f"q:{item['schedule_id']}:view")])
        if not items:
            lines.append("当前没有待开市订单。")
        if pages > 1:
            rows.append([("上一页", f"s:scheduled:{(page - 1) % pages}"),
                         ("下一页", f"s:scheduled:{(page + 1) % pages}")])
        rows.append([("刷新列表", f"s:scheduled:{page}"), ("⬅️ 返回", "m:stock")])
        return RichText("\n".join(lines)), rows

    def _stock_scheduled_detail(self, schedule_id: str) -> tuple[str, list]:
        item = self.stocks.scheduled_detail(schedule_id)
        payload = item.get("request_payload") or {}
        try:
            quote_text, quote = self._stock_quote_context(
                str(payload.get("symbol", "")), str(payload.get("side", "BUY")))
        except Exception:
            quote_text, quote = "行情查询失败；以下已保存的订单参数仍有效。", {}
        try:
            mode = str(self.stocks.health().get("runtime_mode") or "未确认")
        except Exception:
            mode = "未确认（Runtime状态不可用）"
        text = scheduled_display.detail(item, self._scheduled_status_cn, self._target_session_cn,
                                        quote_text=quote_text, quote=quote, mode=mode)
        rows = [[("刷新详情", f"q:{schedule_id}:view")]]
        if item.get("status") in scheduled_display.CANCELABLE:
            rows.append([("撤销这笔订单", f"q:{schedule_id}:cancel")])
        elif item.get("status") == "ACTIVE":
            rows.append([("Executor管理", "s:positions")])
        rows.append([("返回订单列表", "s:scheduled")])
        return text, rows

    def _stock_scheduled_cancel(self, schedule_id: str, *, confirmed: bool = False) -> tuple[str, list]:
        item = self.stocks.scheduled_detail(schedule_id)
        if item.get("status") not in scheduled_display.CANCELABLE:
            return self._stock_scheduled_detail(schedule_id)
        if confirmed:
            return "旧版撤单确认已失效，请重新查看订单并预检。", self._back("s:scheduled")
        item = self.stock_desk.prepare(self.stocks, self.settings.admin_user_id,
                                       "cancel_schedule", {"target":schedule_id})
        text, buttons = stock_chat.intent_page(item)
        return "确认撤销这笔待开市订单？\n" + text, buttons

    def _notify_stock_schedules(self) -> None:
        subscriptions = self.store.stock_schedule_subscriptions()
        if not subscriptions:
            return
        for subscription in subscriptions:
            schedule_id = str(subscription["schedule_id"])
            try:
                item = self.stocks.scheduled_detail(schedule_id)
            except ServiceError as exc:
                if exc.status_code == 404:
                    self.store.remove_stock_schedule_subscription(schedule_id)
                    logger.info("retired missing Stocks schedule subscription id=%s", schedule_id)
                    continue
                logger.warning("scheduled Stocks notification refresh failed id=%s: %s", schedule_id, exc)
                continue
            except Exception as exc:
                logger.warning("scheduled Stocks notification refresh failed id=%s: %s", schedule_id, exc)
                continue
            version = int(item.get("version") or 0)
            status = str(item.get("status") or "")
            if status == "ACTIVE" and item.get("resulting_executor_id"):
                try:
                    result = self.stocks.executor(str(item["resulting_executor_id"]))
                    executor_status = str((result.get("ledger") or {}).get("status") or "")
                except Exception:
                    executor_status = ""
                active_states = {
                    "RESERVED", "RUNNING", "EXIT_PENDING", "CLOSING", "QUEUED",
                    "WAITING_SESSION", "WAITING_PREFLIGHT", "ACTIVATING",
                }
                if executor_status and executor_status not in active_states:
                    final_status = f"EXECUTOR_{executor_status}"
                    if subscription.get("last_status") == final_status:
                        continue
                    payload = item.get("request_payload") or {}
                    self.telegram.send(
                        int(subscription["chat_id"]),
                        f"🏁 Stock Executor最终结果\n计划ID：{schedule_id}\n"
                        f"股票：{payload.get('symbol', '-')}\n结果：{_safe_text(executor_status, 120)}",
                        [[("Executor管理", "s:positions")]],
                    )
                    self.store.mark_stock_schedule_notified(
                        schedule_id, final_status, version, str(item.get("resulting_executor_id"))
                    )
                    self.store.remove_stock_schedule_subscription(schedule_id)
                    continue
            # Scheduler retry cadence is not a user-visible lifecycle event.
            # Notify only when the semantic status changes; version may advance
            # while the same closed-market preflight is retried.
            if status == subscription.get("last_status"):
                continue
            payload = item.get("request_payload") or {}
            text = (
                f"📣 Stock 异步订单状态\n计划ID：{schedule_id}\n"
                f"股票：{payload.get('symbol', '-')} / {payload.get('side', 'BUY')}\n"
                f"状态：{self._scheduled_status_cn(status)}\n"
                f"原因：{_safe_text(item.get('last_block_reason') or '-', 180)}"
            )
            rows = [[(f"查看 {scheduled_display.identity(item)[0]} #{scheduled_display.short_id(item)}", f"q:{schedule_id}:view")]] if status != "ACTIVE" else [[("Executor管理", "s:positions")]]
            self.telegram.send(int(subscription["chat_id"]), text, rows)
            self.store.mark_stock_schedule_notified(
                schedule_id, status, version, str(item.get("resulting_executor_id") or "")
            )
            if status in {"CANCELED", "EXPIRED", "REJECTED", "FAILED"}:
                self.store.remove_stock_schedule_subscription(schedule_id)

    def _enabled_symbols(self) -> list[str]:
        return [str(row["symbol"]) for row in self.stocks.whitelist() if row.get("enabled")]

    def _new_stock_session(self, flow: str, user_id: int, chat_id: int, message_id: int) -> tuple[str, list]:
        session = self.store.create_session(user_id, chat_id, flow, message_id)
        symbols = self._enabled_symbols()
        rows = [[(symbol, f"w:{session['session_id']}:symbol:{symbol}")] for symbol in symbols[:12]]
        rows.append([("取消", f"w:{session['session_id']}:cancel:-")])
        return (f"📈 {'单笔订单' if flow == 'stock_order' else '仓位交易'}\n\n请选择白名单股票：", rows)

    def _stock_order_step(self, session: dict, action: str, value: str) -> tuple[str, list]:
        sid = session["session_id"]
        if action == "symbol":
            session = self.store.update_session(sid, step="side", payload={"symbol": value})
            return "请选择方向：", [[("BUY", f"w:{sid}:side:BUY"), ("SELL", f"w:{sid}:side:SELL")], [("取消", f"w:{sid}:cancel:-")]]
        if action == "side":
            self.store.update_session(sid, step="order_type", payload={"side": value})
            return "请选择订单类型：", [[("LIMIT（推荐）", f"w:{sid}:otype:LIMIT"), ("MARKET", f"w:{sid}:otype:MARKET")], [("取消", f"w:{sid}:cancel:-")]]
        if action == "otype":
            self.store.update_session(sid, step="amount", payload={"order_type": value})
            return "请选择下单金额或输入自定义值：", [
                [("100 USDC（推荐）", f"w:{sid}:amount:100"), ("50 USDC", f"w:{sid}:amount:50")],
                [("自定义金额", f"w:{sid}:input:amount"), ("自定义股数", f"w:{sid}:input:shares")],
                [("取消", f"w:{sid}:cancel:-")],
            ]
        if action == "amount":
            session = self.store.update_session(sid, payload={"amount_usdc": value, "amount_basis": "quote"})
            if session["payload"]["order_type"] == "LIMIT":
                return self._limit_price_step(session)
            return self._stock_preview(session)
        if action == "price_latest":
            session = self._capture_latest_limit_price(session)
            return self._stock_preview(session)
        if action == "price_refresh":
            return self._limit_price_step(session)
        if action == "confirm":
            return self._execute_stock(session)
        if action == "refresh":
            return self._executor_result(session)
        raise ValueError("未知订单向导动作")

    def _stock_position_step(self, session: dict, action: str, value: str) -> tuple[str, list]:
        sid = session["session_id"]
        if action == "symbol":
            self.store.update_session(sid, step="amount", payload={"symbol": value, "side": "BUY"})
            return "请选择目标仓位金额：", [
                [("100 USDC（推荐）", f"w:{sid}:amount:100"), ("50 USDC", f"w:{sid}:amount:50")],
                [("自定义金额", f"w:{sid}:input:amount")], [("取消", f"w:{sid}:cancel:-")],
            ]
        if action == "amount":
            self.store.update_session(sid, step="entry", payload={"amount_usdc": value, "amount_basis": "quote"})
            return "请选择入场方式：", [[("LIMIT（推荐）", f"w:{sid}:entry:LIMIT"), ("MARKET", f"w:{sid}:entry:MARKET")], [("取消", f"w:{sid}:cancel:-")]]
        if action == "entry":
            session = self.store.update_session(sid, step="barriers", payload={
                "order_type": value, "take_profit": "0.03", "stop_loss": "0.02", "days": "7",
            })
            if value == "LIMIT":
                return self._limit_price_step(session)
            return self._position_barriers_step(session)
        if action == "barriers":
            return self._stock_preview(self.store.get_session(sid) or session)
        if action == "price_latest":
            session = self._capture_latest_limit_price(session)
            return self._position_barriers_step(session)
        if action == "price_refresh":
            return self._limit_price_step(session)
        if action == "confirm":
            return self._execute_stock(session)
        if action == "refresh":
            return self._executor_result(session)
        raise ValueError("未知仓位向导动作")

    def _limit_price_step(self, session: dict) -> tuple[str, list]:
        sid = session["session_id"]
        self.store.update_session(sid, step="price")
        side = str(session["payload"].get("side", "BUY"))
        context, quote = self._stock_quote_context(session["payload"]["symbol"], side)
        reference = Decimal(str(quote["reference"]))
        reference_label = "卖一" if side.upper() == "BUY" else "买一"
        return (
            f"限价设置\n\n{context}\n\n"
            f"建议：{side.upper()} LIMIT 可从最新{reference_label}价开始判断；偏离盘口会影响成交速度。",
            [[(f"按最新{reference_label} {reference}", f"w:{sid}:price_latest:-"),
              ("自定义限价", f"w:{sid}:input:price")],
             [("刷新行情", f"w:{sid}:price_refresh:-"), ("取消", f"w:{sid}:cancel:-")]],
        )

    def _stock_quote_context(self, symbol: str, side: str) -> tuple[str, dict]:
        raw = self.stocks.quote(symbol)
        bid = Decimal(str(raw.get("bidPrice", raw.get("bid", "0")) or "0"))
        ask = Decimal(str(raw.get("askPrice", raw.get("ask", "0")) or "0"))
        if bid <= 0 or ask <= 0 or ask < bid:
            raise ValueError("最新Bid/Ask无效，暂时不能辅助定价")
        mid = (bid + ask) / 2
        spread = ask - bid
        spread_pct = spread / mid * 100 if mid > 0 else Decimal("0")
        quote_ts = _quote_timestamp(raw)
        if quote_ts is None:
            quote_time = datetime.now(BEIJING_TZ).strftime("查询于 %Y-%m-%d %H:%M:%S %z")
            age_text = "交易所未提供事件时间，无法计算"
        else:
            quote_time = datetime.fromtimestamp(quote_ts, tz=timezone.utc).astimezone(BEIJING_TZ).strftime(
                "%Y-%m-%d %H:%M:%S %z"
            )
            age_text = f"{max(0, time.time() - quote_ts):.1f}秒"
        try:
            market = self.stocks.market_status(symbol)
        except Exception:
            market = {}
        phase = _state_cn(market.get("market_phase", "未知"))
        trading = _state_cn(market.get("trading_status", "未知"))
        reference = ask if side.upper() == "BUY" else bid
        text = (
            f"📍 {symbol} 最新行情\n"
            f"买一 Bid：{bid} USDC｜卖一 Ask：{ask} USDC\n"
            f"中间价：{mid.quantize(Decimal('0.0001'))} USDC｜"
            f"价差：{spread} USDC（{spread_pct.quantize(Decimal('0.0001'))}%）\n"
            f"{side.upper()}参考价：{reference} USDC\n"
            f"行情时间：{quote_time}｜数据年龄：{age_text}\n"
            f"市场阶段：{phase}｜标的状态：{trading}"
        )
        return text, {
            "bid": str(bid), "ask": str(ask), "mid": str(mid),
            "reference": str(reference), "quote_ts": quote_ts,
        }

    def _capture_latest_limit_price(self, session: dict) -> dict:
        side = str(session["payload"].get("side", "BUY"))
        _, quote = self._stock_quote_context(session["payload"]["symbol"], side)
        return self.store.update_session(session["session_id"], payload={
            "price": quote["reference"],
            "price_source": "latest_ask" if side.upper() == "BUY" else "latest_bid",
            "quote_bid": quote["bid"], "quote_ask": quote["ask"],
            "quote_ts": quote["quote_ts"],
        })

    def _position_barriers_step(self, session: dict) -> tuple[str, list]:
        sid = session["session_id"]
        session = self.store.update_session(sid, step="barriers")
        data = session["payload"]
        context, quote = self._stock_quote_context(data["symbol"], "BUY")
        entry = Decimal(str(data.get("price", quote["ask"])))
        amount = Decimal(str(data.get("amount_usdc", "100")))
        tp = Decimal(str(data.get("take_profit", "0.03")))
        sl = Decimal(str(data.get("stop_loss", "0.02")))
        days = Decimal(str(data.get("days", "7")))
        tp_price = entry * (1 + tp)
        sl_price = entry * (1 - sl)
        reward = amount * tp
        risk = amount * sl
        ratio = reward / risk if risk > 0 else Decimal("0")
        entry_note = (
            "LIMIT入场价" if data.get("order_type") == "LIMIT"
            else "MARKET估算入场价（最终成交可能滑移）"
        )
        text = (
            f"仓位退出参数\n\n{context}\n\n"
            f"{entry_note}：{entry} USDC\n"
            f"止盈3% → 约 {tp_price.quantize(Decimal('0.0001'))} USDC，"
            f"预计 +{reward.quantize(Decimal('0.01'))} USDC\n"
            f"止损2% → 约 {sl_price.quantize(Decimal('0.0001'))} USDC，"
            f"预计 -{risk.quantize(Decimal('0.01'))} USDC\n"
            f"预期盈亏比：{ratio.quantize(Decimal('0.01'))}:1｜最长持仓：{days}天\n\n"
            "以上为价格辅助，不含跳空、滑点和费用；最终参数由Stock Runtime再次校验。"
        )
        return text, [
            [("采用以上 3% / 2% / 7天", f"w:{sid}:barriers:default"),
             ("自定义参数", f"w:{sid}:input:barriers")],
            [("取消", f"w:{sid}:cancel:-")],
        ]

    def _build_stock_request(self, session: dict) -> tuple[dict, Decimal]:
        data = session["payload"]
        symbol = data["symbol"]
        side = data.get("side", "BUY")
        quote = self.stocks.quote(symbol)
        market_price = _quote_price(quote, side)
        price = _d(data.get("price", market_price))
        if data.get("amount_basis") == "shares":
            shares = _d(data["shares"])
        else:
            shares = (_d(data.get("amount_usdc", "100")) / price).quantize(Decimal("0.000001"), rounding=ROUND_DOWN)
        if shares <= 0:
            raise ValueError("金额低于可表示的最小股数")
        order_type = data.get("order_type", "LIMIT")
        common = {
            "symbol": symbol,
            "amount": str(shares),
            "controller_id": "telegram-management-bot",
            "activation_policy": "QUEUE_IF_CLOSED",
        }
        if session["flow"] == "stock_order":
            request = {**common, "side": side, "order_type": order_type}
            if order_type == "LIMIT":
                request["price"] = str(price)
            elif side == "BUY":
                request["quote_budget"] = str(
                    _d(data.get("amount_usdc", shares * market_price))
                    if data.get("amount_basis") != "shares" else shares * market_price
                )
        else:
            request = {
                **common,
                "entry_order_type": order_type,
                "stop_loss": data.get("stop_loss", "0.02"),
                "take_profit": data.get("take_profit", "0.03"),
                "time_limit": int(Decimal(data.get("days", "7")) * 86400),
            }
            if order_type == "LIMIT":
                request["entry_price"] = str(price)
            else:
                request["quote_budget"] = str(_d(data.get("amount_usdc", shares * market_price)))
        canonical = json.dumps([session["session_id"], request], sort_keys=True, separators=(",", ":"))
        request["id"] = "tg-" + hashlib.sha256(canonical.encode()).hexdigest()[:24]
        return request, price

    def _stock_preview(self, session: dict) -> tuple[str, list]:
        if session["payload"].get("stock_intent"):
            self.stock_desk.discard(session["user_id"], session["payload"]["stock_intent"])
        request, price = self._build_stock_request(session)
        runtime_mode = str(self.stocks.health().get("runtime_mode", "")).upper()
        if session["flow"] == "stock_order":
            preview = self.stocks.preview_order(request)
            request_type = "order"
        else:
            preview = self.stocks.preview_position(request)
            request_type = "position"
        notional = Decimal(request["amount"]) * price
        if not bool(preview.get("allowed", False)):
            violation = preview.get("violation") or {}
            return (
                "⚠️ Stock 预检未通过\n"
                f"原因：{violation.get('code', '业务条件不满足')}\n"
                f"说明：{violation.get('message', '-')}\n"
                f"请求本金：{notional.quantize(Decimal('0.01'))} USDC\n"
                f"当前占用：{violation.get('current', '-')} USDC\n"
                f"当前可用额度：{violation.get('available', '-')} USDC\n"
                "向导已保留，可修改金额或运行限额后重新预检。",
                [[("修改金额", f"w:{session['session_id']}:input:amount"), ("修改限额", "s:limits_input")],
                 [("取消", f"w:{session['session_id']}:cancel:-")]],
            )
        intent = self.stock_desk.prepare(self.stocks, session["user_id"], request_type, request,
                                         mode=runtime_mode, preview=preview)
        if not intent["can_confirm"]:
            self.store.delete_session(session["session_id"])
            return stock_chat.intent_page(intent)
        session = self.store.update_session(
            session["session_id"], step="confirm",
            payload={"request": request, "request_type": request_type, "stock_intent":intent["id"]},
        )
        loss = notional * Decimal(str(request.get("stop_loss", "0")))
        side = str(session["payload"].get("side", "BUY"))
        quote_context, latest_quote = self._stock_quote_context(session["payload"]["symbol"], side)
        lines = [
            "✅ Stock 权威预检通过",
            f"股票：{session['payload']['symbol']} / {request.get('side', 'BUY')}",
            f"类型：{'OrderExecutor' if request_type == 'order' else 'PositionExecutor'} / "
            f"{session['payload'].get('order_type', 'LIMIT')}",
            quote_context,
            f"数量：{request['amount']} 股",
            f"参考价格：{price} USDC",
            f"预计金额：{notional.quantize(Decimal('0.01'))} USDC",
            f"预计费用预留：{preview.get('fee_reserve', '-')} USDC",
            f"当前总本金占用：{preview.get('current_total_principal', '-')} USDC",
            f"当前单股本金占用：{preview.get('current_symbol_principal', '-')} USDC",
            f"当前费用预留：{preview.get('current_fee_reserve', '-')} USDC",
            f"可用现金：{preview.get('available_cash', '-')} USDC",
            "执行范围：LIVE（仍需Runtime与Telegram双重实盘授权）",
            "激活时将再次验证免责声明、账户资格、持仓Provider及实盘授权。",
        ]
        market = self.stocks.market_status(session["payload"]["symbol"])
        phase = str(market.get("market_phase", "UNKNOWN")).upper()
        is_market = session["payload"].get("order_type") == "MARKET"
        eligible = phase == "MARKET_OPEN" if is_market else phase in {
            "PRE_MARKET", "MARKET_OPEN", "POST_MARKET", "AFTER_HOURS"
        }
        lines.extend((
            f"激活方式：{'立即执行' if eligible else '闭市排队'}",
            f"目标时段：{'正式开市（RTH）' if is_market else '盘前起（EXTENDED）'}",
            "有效期：下一个有效交易日结束；市场状态始终不可信时最多保留7天",
            (
                f"冻结口径：{request.get('quote_budget')} USDC预算，开市按最新Ask重算股数"
                if request.get("quote_budget") else
                f"冻结口径：{request['amount']}股 / 限价{request.get('price', request.get('entry_price', '-'))}"
            ),
        ))
        if session["payload"].get("order_type") == "LIMIT":
            latest_reference = Decimal(str(latest_quote["reference"]))
            deviation = (price / latest_reference - 1) * 100 if latest_reference > 0 else Decimal("0")
            lines.append(
                f"限价相对最新{'卖一' if side.upper() == 'BUY' else '买一'}："
                f"{deviation.quantize(Decimal('0.0001'))}%"
            )
        if loss > 0:
            lines.append(f"止损最大估算：{loss.quantize(Decimal('0.01'))} USDC（不含跳空滑点）")
        if request_type == "position":
            take_profit = Decimal(str(request.get("take_profit", "0")))
            stop_loss = Decimal(str(request.get("stop_loss", "0")))
            lines.extend([
                f"止盈触发参考：{(price * (1 + take_profit)).quantize(Decimal('0.0001'))} USDC "
                f"（+{take_profit * 100}%）",
                f"止损触发参考：{(price * (1 - stop_loss)).quantize(Decimal('0.0001'))} USDC "
                f"（-{stop_loss * 100}%）",
                f"最长持仓：{Decimal(request['time_limit']) / Decimal(86400)}天",
            ])
        lines.append("确认后由 Stock Runtime 再次执行同一套校验。")
        lines.append(f"交易意向 {intent['id']} · 五分钟内有效")
        return "\n".join(lines), [[(f"确认{runtime_mode}创建", "d:confirm:"+intent["id"]), ("取消", "d:discard:"+intent["id"])]]

    def _execute_stock(self, session: dict) -> tuple[str, list]:
        intent = session.get("payload", {}).get("stock_intent")
        if not intent or session.get("step") not in {"confirm", "result"}:
            return "订单预览已失效，请重新预检。", self._back("m:stock")
        return self._confirm_stock_intent(session["user_id"], intent)

    def _confirm_stock_intent(self, owner, key):
        try:
            item = self.stock_desk.confirm(self.stocks, self.settings, owner, key)
        except (PermissionError, ValueError) as exc:
            return str(exc), self._back("m:stock")
        text, rows = stock_chat.intent_page(item)
        if item["action"] in {"order","position"} and item["state"] in {"QUEUED","ACCEPTED","FILLED","PARTIAL"}:
            text = item["mode"] + "创建请求已处理\n" + text
        if item["state"] == "QUEUED":
            text += "\n已持久化排队，开市自动激活。"
        return text, rows

    def _executor_result(self, session: dict) -> tuple[str, list]:
        executor_id = str(session["payload"].get("executor_id", ""))
        if not executor_id:
            raise ValueError("没有可查询的Executor")
        result = self.stocks.executor(executor_id)
        ledger = result.get("ledger") or {}
        runtime = result.get("runtime") or {}
        orders = ledger.get("orders", []) if isinstance(ledger, dict) else []
        filled = sum(Decimal(str(item.get("cumulative_base", 0))) for item in orders if isinstance(item, dict))
        fees = sum(Decimal(str(item.get("cumulative_fee", 0))) for item in orders if isinstance(item, dict))
        text = (
            f"📈 Executor 执行结果\nID：{executor_id}\n"
            f"账本状态：{ledger.get('status', '-')}\n运行状态：{runtime.get('status', '-')}\n"
            f"累计成交：{filled} 股\n累计费用：{fees} USDC"
        )
        return text, [[("刷新", f"w:{session['session_id']}:refresh:-"), ("Stock菜单", "m:stock")]]

    def _stock_whitelist(self) -> tuple[str, list]:
        try:
            items = self.stocks.whitelist()
        except Exception as exc:
            return f"📋 白名单\n\n数据不可用：{_safe_text(exc)}", self._back("m:stock")
        lines = ["📋 Stock 白名单", ""]
        rows: list[list[tuple[str, str]]] = []
        for item in items[:20]:
            symbol = str(item.get("symbol"))
            lines.append(f"• {symbol}：白名单内；上限 {item.get('max_position_notional')} USDC")
            rows.append([(f"删除 {symbol}", f"s:wl_delete:{symbol}")])
        rows.append([("➕ 添加/修改", "s:wl_input"), ("⬅️ 返回", "m:stock")])
        return "\n".join(lines), rows

    def _stock_limits(self) -> str:
        value = self.stocks.limits()
        active, usage = value.get("active", {}), value.get("usage", {})
        return (
            "📏 Stock 交易限制\n\n"
            f"单笔本金：{active.get('max_order_notional')} USDC\n"
            f"单股票本金：{active.get('max_symbol_exposure')} USDC\n"
            f"总持仓本金/MTM：{active.get('max_managed_exposure')} USDC\n"
            f"日亏损：{active.get('daily_loss_limit')} USDC\n\n"
            f"当前本金/MTM占用：{usage.get('principal_and_mtm', '-')} USDC\n"
            f"排队及未成交BUY本金：{usage.get('pending_buy_principal', '-')} USDC\n"
            f"费用预留：{usage.get('fee_reserve', '-')} USDC\n"
            f"可用现金：{usage.get('available_cash', '-')} USDC\n"
            "运行限额保存在PostgreSQL；最终可设置范围取决于可信账户资金。"
        )

    def _stock_executors_menu(self, user_id: int, chat_id: int, message_id: int, page: int = 0) -> tuple[str, list]:
        items = self.stocks.executors(active_only=True)
        last = max(0, (len(items) - 1) // 6)
        page = min(last, max(page, 0))
        lines = [f"📈 Stock 活动仓位与订单 · 第 {page+1}/{last+1} 页", ""]
        rows: list[list[tuple[str, str]]] = []
        for item in items[page*6:page*6+6]:
            executor_id = str(item.get("executor_id", ""))
            lines.append(
                f"• {item.get('symbol', '-')} / {item.get('executor_type', '-')} / {item.get('status', '-')}"
            )
            session = self.store.create_session(user_id, chat_id, "executor_action", message_id)
            self.store.update_session(session["session_id"], payload={"executor_id": executor_id})
            rows.append([(f"{item.get('symbol','-')} {item.get('side','')} · {executor_id[-10:]}",
                          f"x:{session['session_id']}:exec_view")])
        if not items:
            lines.append("当前没有活动 Executor。")
        if last:
            rows.append([("上一页",f"s:positions:{max(0,page-1)}"),("下一页",f"s:positions:{min(last,page+1)}")])
        rows.append([("刷新", f"s:positions:{page}"), ("⬅️ 返回", "m:stock")])
        return "\n".join(lines), rows

    def _stock_executor_detail(self, session: dict) -> tuple[str, list]:
        executor_id = session["payload"]["executor_id"]
        result = self.stocks.executor(executor_id)
        ledger = result.get("ledger") or {}
        actions = [("撤单并保留持仓", f"x:{session['session_id']}:exec_pause")]
        if ledger.get("executor_type") == "position_executor":
            actions += [("减仓", f"x:{session['session_id']}:exec_reduce"),
                        ("平仓", f"x:{session['session_id']}:exec_close")]
        rows = [actions, [("⬅️ 返回", "s:positions")]]
        return (
            f"📈 Executor\nID：{executor_id}\n股票：{ledger.get('symbol', '-')}\n"
            f"类型：{ledger.get('executor_type', '-')}\n状态：{ledger.get('status', '-')}",
            rows,
        )

    def _approvals_menu(self) -> tuple[str, list]:
        pending = [item for item in self.approvals.pending() if item["status"] == "PENDING"]
        capability = "已启用（批准/拒绝）" if self.settings.model_approval_enabled else "未启用（仅查询）"
        lines = ["🧠 模型审批", f"审批操作：{capability}", f"v22 待审批：{len(pending)}", ""]
        rows: list[list[tuple[str, str]]] = []
        for index, item in enumerate(pending[:10], 1):
            deadline = item.get("review_deadline")
            remain = max(0, int(deadline) - int(time.time())) if deadline else 0
            lines.append(f"• {self._model_type_cn(item['model_type'])} 候选{index} / 剩余{remain // 3600}小时")
            rows.append([(f"查看候选 {index}", f"a:{item['candidate_id']}:view")])
        if not pending:
            lines.append("当前没有待审批的 v22 模型。")
        btc = self.btc_v23_approvals.candidate()
        btc_label = "BTC v23 周审批 · 待审核" if btc and btc["phase"] == "AWAITING_APPROVAL" else "BTC v23 周审批"
        rows.append([(btc_label, "m:v23approvals")])
        rows.append([("刷新", "m:approvals"), ("🏠 主菜单", "m:home")])
        return "\n".join(lines), rows

    def _notify_new_model_candidates(self) -> None:
        """Send one private inline approval card per hash-bound pending candidate."""
        for item in self.approvals.pending():
            if item.get("status") != "PENDING":
                continue
            release = item["release_sha256"]
            marker = f"approval_notified:{release}"
            if self.store.metadata(marker) == "true":
                continue
            deadline = item.get("review_deadline")
            deadline_text = (
                time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(int(deadline)))
                if deadline else "-"
            )
            self.telegram.send(
                self.settings.admin_user_id,
                "🧠 新模型候选等待审批\n\n"
                f"类型：{self._model_type_cn(item['model_type'])}\n"
                f"默认审批截止：{deadline_text}\n"
                "截止前无人拒绝且硬门槛持续通过时自动批准；当前模型继续交易。",
                [[("查看证据并审批", f"a:{item['candidate_id']}:view")]],
            )
            self.store.set_metadata(marker, "true")
        item = self.btc_v23_approvals.candidate()
        if item and item["phase"] == "AWAITING_APPROVAL":
            marker = f"btc_v23_approval_notified:{item['request_sha256']}"
            if self.store.metadata(marker) != "true":
                automatic = item.get("default_decision") == AUTO_DEFAULT_DECISION
                if automatic and not self.settings.model_approval_enabled:
                    return
                title = "待审核" if automatic else "待人工审批"
                instruction = (
                    "截止前可批准或拒绝。无人拒绝且硬门槛复核通过后自动批准。"
                    if automatic else "请先查看历史表现和 11 月下跌保护的回放证据，再于截止前作出决定。"
                )
                message = (
                    f"🧠 BTC v23 周候选{title}\n\n"
                    f"审核截止（台北）{self._v23_review_time(item['review_deadline'])}\n"
                    f"{instruction}"
                )
                buttons = [[("查看回测证据并审批", self._v23_review_callback(item, "view"))]]
                if automatic:
                    try:
                        self._deliver_v23_approval(item, message, buttons)
                    except (OSError, ValueError, TelegramError):
                        logger.warning("BTC v23 automatic approval evidence delivery did not complete")
                        return
                else:
                    self.telegram.send(self.settings.admin_user_id, message, buttons)
                self.store.set_metadata(marker, "true")

    def _deliver_v23_approval(self, item: dict, message: str, buttons: list) -> None:
        photos = self.btc_v23_approvals.delivery_images(item)
        key = f"btc_v23_delivered:{item['request_sha256']}"
        destination = self.settings.admin_user_id
        for path, name in photos:
            marker = f"{key}:{name}"
            if self.store.metadata(marker) == "true":
                continue
            window, strategy, _ = Path(name).stem.split("_")
            caption = f"BTC v23 · {november_charts.WINDOWS[window]} · {november_charts.ROBOTS[strategy]}"
            self.telegram.send_file(destination, str(path), caption)
            self.store.set_metadata(marker, "true")
        card = f"{key}:card"
        if self.store.metadata(card) != "true":
            self.telegram.send(destination, message, buttons)
            self.store.set_metadata(card, "true")
        self.btc_v23_approvals.record_delivery(item)

    @staticmethod
    def _v23_review_time(value: Any) -> str:
        if type(value) is not int or not 0 < value < 2**32:
            return "暂无"
        return datetime.fromtimestamp(value, BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _v23_review_callback(item: dict, action: str) -> str:
        return f"a23:{item['candidate_id']}:{item['request_sha256'][:24]}:{action}"

    def _v23_review_page(self, item: dict | None = None) -> tuple[str, list]:
        rows = [[("刷新", "m:v23approvals"), ("⬅️ 模型审批", "m:approvals")]]
        state = self.btc_v23_approvals.state()
        if item is None:
            item = self.btc_v23_approvals.candidate() or self.btc_v23_approvals.failed_report()
        lines = ["🧠 BTC v23 周审批"]
        if not item:
            phase = state.get("phase")
            if phase == "AWAITING_APPROVAL":
                lines.append("候选资料缺失或身份核验失败。")
            else:
                lines.append(PHASE_LABELS.get(phase, "暂无可审核的 BTC v23 周候选。"))
            boundary = state.get("activation_boundary") or state.get("next_activation_boundary")
            if boundary:
                lines.append(f"计划周界（台北）{self._v23_review_time(boundary)}")
            cause = state.get("last_error")
            if isinstance(cause, str) and cause.strip():
                lines.append(_safe_text(" ".join(cause.split()), 200))
            return "\n".join(lines), rows

        phase = item["phase"]
        automatic = item.get("default_decision") == AUTO_DEFAULT_DECISION
        lines.append("待审核" if automatic and phase == "AWAITING_APPROVAL"
                     else PHASE_LABELS.get(phase, "当前审批状态待核对"))
        if phase != "VALIDATION_FAILED":
            lines.append(f"审核截止（台北）{self._v23_review_time(item.get('review_deadline'))}")
        lines += [
            f"计划模型周（台北）{self._v23_review_time(item.get('activation_boundary'))} 至 "
            f"{self._v23_review_time(item.get('candidate_effective_end'))}",
            "行情来源 BTC-FDUSD",
        ]
        lines.extend(f"• {CHECK_LABELS.get(key, '其他候选检查')} {'通过' if passed else '未通过'}"
                     for key, passed in item["checks"].items())
        if phase == "AWAITING_APPROVAL":
            if automatic:
                lines.append("截止前无人拒绝且硬门槛复核通过后自动批准。批准后按周界流程预热、核验和切换。")
            else:
                lines.append("人工批准后进入后台预热核验，按周界切换。")
        if item.get("approval_mode") == AUTOMATIC_APPROVAL_MODE:
            lines.append("本候选已按默认策略自动批准。")
        cause = state.get("last_error")
        if isinstance(cause, str) and cause.strip():
            lines.append(_safe_text(" ".join(cause.split()), 200))
        rows.insert(0, [("查看回测图片", self._v23_review_callback(item, "nov"))])
        if item["phase"] == "AWAITING_APPROVAL" and self.settings.model_approval_enabled:
            review = [("拒绝", self._v23_review_callback(item, "reject"))]
            if all(item["checks"].values()):
                review.insert(0, ("批准", self._v23_review_callback(item, "approve")))
            rows.insert(1, review)
        return "\n".join(lines), rows

    def _handle_v23_review(self, data: str, callback: dict) -> tuple[str, list]:
        _, candidate_id, request_prefix, action = data.split(":", 3)
        msg = callback["message"]
        user_id = int(callback["from"]["id"])
        chat_id = int(msg["chat"]["id"])
        if not self._authorized(user_id, chat_id, str(msg["chat"].get("type", ""))):
            raise ValueError("请在管理员私聊中审核")
        item = (self.btc_v23_approvals.candidate(candidate_id)
                or self.btc_v23_approvals.failed_report(candidate_id))
        if not item or item["request_sha256"][:24] != request_prefix:
            return "BTC v23 候选或审批材料已变化，请重新查看。", self._back("m:v23approvals")
        if action == "view":
            return self._v23_review_page(item)
        if action == "nov" or action.startswith("nov:") or action in {"nov-2", "nov-4"} or action.startswith("files-"):
            _, _, window = action.partition(":")
            return self._november_charts_page(
                "v23", item, self._v23_review_callback(item, "nov"),
                self._v23_review_callback(item, "view"), chat_id, window or None,
            )
        if action not in {"approve", "reject"}:
            raise ValueError("未知 BTC v23 审批动作")
        if not self.settings.model_approval_enabled:
            return "当前只开放查看 BTC v23 审批资料。", self._back("m:v23approvals")
        if item["phase"] != "AWAITING_APPROVAL":
            return "这个 BTC v23 候选已结束审批。", self._back("m:v23approvals")
        if action == "approve":
            if not all(item["checks"].values()):
                return "BTC v23 回放门槛未全部通过。", self._back("m:v23approvals")
            self.btc_v23_approvals.attachments(item)
        session = self.store.create_session(user_id, chat_id, "model_btc_v23_review", int(msg["message_id"]))
        sid = session["session_id"]
        self.store.update_session(sid, step="confirm" if action == "approve" else "reason", payload={
            "candidate_id": candidate_id, "request_sha256": item["request_sha256"], "decision": action,
        })
        if action == "reject":
            return "请输入拒绝这版 BTC v23 候选的原因（3–300 字）。", [[("取消", "m:v23approvals")]]
        return (
            f"确认批准 BTC v23 下周候选？\n模型周从 {self._v23_review_time(item['activation_boundary'])} 开始（台北）。\n"
            "批准后还须完成后台预热核验。",
            [[("确认批准", f"x:{sid}:v23_review_confirm"), ("取消", "m:v23approvals")]],
        )

    def _approval_detail(self, candidate_id: str) -> tuple[str, list]:
        item = self.approvals.find(candidate_id)
        if not item:
            return "模型候选不存在或已归档。", self._back("m:approvals")
        evidence = self.approvals.evidence(item)
        checks = item.get("checks", {})
        check_lines = [f"• {self._check_label(key)}：{'通过' if value else '失败'}"
                       for key, value in checks.items()]
        lines = [
            f"🧠 {self._model_type_cn(item['model_type'])}",
            f"状态：{item['status']}",
            f"证据附件：{len(evidence['attachments'])}",
            "硬门槛：",
            *(check_lines or ["• 无门槛数据"]),
            "默认行为：截止前无人拒绝且硬门槛持续通过则自动批准。",
        ]
        rows = [
            *([[("查看滚动 360 天回测", f"a:{candidate_id}:rolling")]]
              if item["status"] == "PENDING" and item["model_type"] == "v22_weekly_buy_gate" else []),
            [("查看发布时PNG/PDF附件", f"a:{candidate_id}:evidence")],
            *([[("11 月重点回测图", f"a:{candidate_id}:nov")]]
              if item["model_type"] == "v22_weekly_buy_gate" else []),
            [("✅ 批准", f"a:{candidate_id}:approve"), ("❌ 拒绝", f"a:{candidate_id}:reject")],
            [("⬅️ 返回", "m:approvals")],
        ]
        return "\n".join(lines), rows

    def _handle_model_approval(self, data: str, callback: dict, update_id: int, *, requested_at=None) -> tuple[str, list]:
        _, candidate_id, action = data.split(":", 2)
        if action == "view":
            return self._approval_detail(candidate_id)
        candidate = self.approvals.find(candidate_id)
        if (action == "nov" or action.startswith("nov:")) and candidate and candidate["model_type"] == "v22_weekly_buy_gate":
            _, _, window = action.partition(":")
            return self._november_charts_page(
                "v22", candidate, f"a:{candidate_id}:nov", f"a:{candidate_id}:view",
                int(callback["message"]["chat"]["id"]), window or None,
            )
        if not candidate or candidate.get("status") != "PENDING":
            return "候选已不再等待审批。", self._back("m:approvals")
        if action == "rolling" and candidate["model_type"] == "v22_weekly_buy_gate":
            return self._request_rolling(int(callback["message"]["chat"]["id"]), "candidate",
                                         candidate["release_sha256"][:16], rolling.IMAGES, requested_at=requested_at)
        if action in {"approve", "approve2", "reject"} and not self.settings.model_approval_enabled:
            return "🔒 模型审批操作当前未启用，未写入审批决定。", self._back("m:approvals")
        if action == "evidence":
            evidence = self.approvals.evidence(candidate)
            attachments = [
                item for item in evidence["attachments"]
                if str(item["name"]).lower().endswith((".png", ".jpg", ".jpeg", ".pdf"))
            ]
            for number, item in enumerate(attachments[:8], 1):
                self.telegram.send_file(
                    int(callback["message"]["chat"]["id"]),
                    item["path"],
                    f"{self._model_type_cn(candidate['model_type'])}候选证据 {number}",
                )
            return (
                f"已发送 {min(len(attachments), 8)} 个PNG/PDF证据附件。"
                if attachments else "该候选当前没有可发送的PNG/PDF证据附件。",
                self._back(f"a:{candidate_id}:view"),
            )
        if action == "approve":
            return (
                "确认批准这个模型候选？\n后台仍会绑定并复核完整请求和证据身份。",
                [[("确认批准", f"a:{candidate_id}:approve2"), ("取消", f"a:{candidate_id}:view")]],
            )
        if action == "reject":
            session = self.store.create_session(
                int(callback["from"]["id"]), int(callback["message"]["chat"]["id"]),
                "model_reject", int(callback["message"]["message_id"]),
            )
            self.store.update_session(session["session_id"], step="reason", payload={"candidate_id": candidate_id})
            return "请输入拒绝原因：", [[("取消", "m:approvals")]]
        if action == "approve2":
            key = f"approval:{candidate['release_sha256']}:approve"
            claimed, existing = self.store.claim_action(key)
            if claimed:
                result = self.approvals.decide(
                    candidate, "approve", operator=f"telegram:{self.settings.admin_user_id}", reason="",
                    telegram_user_id=int(callback["from"]["id"]),
                    telegram_chat_id=int(callback["message"]["chat"]["id"]),
                    telegram_update_id=update_id,
                    telegram_callback_query_id=str(callback["id"]),
                )
                self.store.finish_action(key, "APPROVED", result)
            else:
                result = existing or {}
            return "✅ 模型候选已批准\nScheduler 将再次验证后预热和激活。", self._back("m:approvals")
        raise ValueError("未知审批动作")

    def _handle_text_session(self, message: dict, session: dict) -> tuple[str, list]:
        text = str(message.get("text", "")).strip()
        sid = session["session_id"]
        flow, step = session["flow"], session["step"]
        if flow == "stock_quote" and step == "input":
            from management_bot.stock_desk import SYMBOL
            symbol = text.upper()
            if not SYMBOL.fullmatch(symbol):
                raise ValueError("股票代码无效")
            quote_text, _ = self._stock_quote_context(symbol, "BUY")
            self.store.delete_session(sid)
            return quote_text, self._back("m:stock")
        if flow in {"stock_order", "stock_position"}:
            if step == "input_amount":
                _d(text)
                session = self.store.update_session(sid, payload={"amount_usdc": text, "amount_basis": "quote"})
                if flow == "stock_position" and "order_type" not in session["payload"]:
                    return "请选择入场方式：", [[("LIMIT（推荐）", f"w:{sid}:entry:LIMIT"), ("MARKET", f"w:{sid}:entry:MARKET")]]
                if session["payload"].get("order_type") == "LIMIT":
                    return self._limit_price_step(session)
                return self._stock_preview(session)
            if step == "input_shares":
                _d(text)
                session = self.store.update_session(sid, payload={"shares": text, "amount_basis": "shares"})
                if session["payload"].get("order_type") == "LIMIT":
                    return self._limit_price_step(session)
                return self._stock_preview(session)
            if step == "input_price":
                _d(text)
                session = self.store.update_session(sid, payload={"price": text})
                if flow == "stock_position":
                    return self._position_barriers_step(session)
                return self._stock_preview(session)
            if step == "input_barriers":
                parts = [part.strip() for part in text.replace("，", ",").split(",")]
                if len(parts) != 3:
                    raise ValueError("请输入：止盈%,止损%,持仓天数，例如 3,2,7")
                tp, sl, days = (_d(value) for value in parts)
                if tp > 50 or sl > 20 or days > 365:
                    raise ValueError("止盈≤50%，止损≤20%，持仓≤365天")
                session = self.store.update_session(sid, payload={
                    "take_profit": str(tp / 100), "stop_loss": str(sl / 100), "days": str(days),
                })
                return self._stock_preview(session)
        if flow == "whitelist_input":
            parts = text.upper().split()
            if len(parts) not in {1, 2}:
                raise ValueError("请输入：股票代码 [单股票上限]，例如 AAPL 1000")
            limit = str(_d(parts[1] if len(parts) == 2 else "1000"))
            session = self.store.update_session(sid, step="confirm", payload={"symbol": parts[0], "limit": limit})
            return f"确认添加/更新 {parts[0]}，单股票上限 {limit} USDC？", [[("确认", f"x:{sid}:wl_confirm"), ("取消", "m:stock")]]
        if flow == "limits_input":
            parts = [part.strip() for part in text.replace("，", ",").split(",")]
            if len(parts) not in {3, 4}:
                raise ValueError("请输入：单笔,单股票,总持仓[,日亏损]，例如 500,1000,2000,200")
            values = [str(_d(part)) for part in parts]
            if not (Decimal(values[0]) <= Decimal(values[1]) <= Decimal(values[2])):
                raise ValueError("必须满足：单笔 ≤ 单股票 ≤ 总持仓")
            self.store.update_session(sid, step="confirm", payload={"limits": values})
            daily = values[3] if len(values) == 4 else "维持当前值"
            return f"确认更新限额为 {values[0]} / {values[1]} / {values[2]}，日亏损={daily} USDC？", [[("确认", f"x:{sid}:limits_confirm"), ("取消", "m:stock")]]
        if flow == "model_btc_v23_review" and step == "reason":
            if not 3 <= len(text) <= 300:
                raise ValueError("拒绝原因需要 3–300 字")
            candidate = self.btc_v23_approvals.candidate(session["payload"]["candidate_id"])
            if (
                not candidate or candidate["phase"] != "AWAITING_APPROVAL"
                or candidate["request_sha256"] != session["payload"]["request_sha256"]
            ):
                self.store.delete_session(sid)
                return "BTC v23 候选或审批材料已变化，请重新查看。", self._back("m:v23approvals")
            self.store.update_session(sid, step="confirm", payload={"reason": text})
            return (
                f"确认拒绝 BTC v23 下周候选？\n原因 {text}",
                [[("确认拒绝", f"x:{sid}:v23_review_confirm"), ("取消", "m:v23approvals")]],
            )
        if flow == "model_reject" and step == "reason":
            if len(text) < 3:
                raise ValueError("拒绝原因至少3个字符")
            self.store.update_session(sid, step="confirm", payload={"reason": text})
            return f"确认拒绝候选 {session['payload']['candidate_id']}？\n原因：{text}", [[("确认拒绝", f"x:{sid}:reject_confirm"), ("取消", "m:approvals")]]
        if flow == "executor_action" and step == "input_reduce":
            amount = str(_d(text))
            intent = self.stock_desk.prepare(self.stocks, session["user_id"], "reduce",
                                             {"target":session["payload"]["executor_id"], "amount":amount})
            return stock_chat.intent_page(intent)
        if session["flow"] == "stock_adoption" and session["step"] == "input":
            return stock_chat.adopt_input(self, session, text)
        raise ValueError("当前没有等待文本输入的向导")

    def _handle_session_action(self, data: str, callback: dict, update_id: int) -> tuple[str, list]:
        _, sid, action = data.split(":", 2)
        session = self.store.get_session(sid)
        if not session:
            return "向导已过期，请重新开始。", self._back()
        if session["flow"] == "model_btc_v23_review" and action != "v23_review_confirm":
            return "请从 BTC v23 审批页继续审核。", self._back("m:v23approvals")
        if action.startswith("exec_") and (
            session["user_id"] != callback["from"]["id"] or session["chat_id"] != callback["message"]["chat"]["id"]
            or session["message_id"] != callback["message"]["message_id"] or session["flow"] != "executor_action"
        ):
            return "请从当前仓位重新打开管理页。", self._back("s:positions")
        if action == "wl_toggle_confirm":
            self.store.delete_session(sid)
            return "ℹ️ 白名单停用功能已移除，请在列表中直接删除。", self._back("s:whitelist")
        if action == "wl_delete_confirm":
            if not self.settings.mutations_enabled:
                return "🔒 白名单维护当前未启用，未删除任何项目。", self._back("s:whitelist")
            symbol = session["payload"]["symbol"]
            result = self.stocks.delete_whitelist(symbol)
            self.store.delete_session(sid)
            return (
                f"✅ {symbol} 已从白名单移除\n已有仓位保持不变，仍可SELL或平仓。\n{_safe_text(result)}",
                self._back("s:whitelist"),
            )
        if action == "wl_confirm":
            if not self.settings.mutations_enabled:
                return "🔒 白名单维护当前未启用，未修改任何项目。", self._back("m:stock")
            payload = session["payload"]
            result = self.stocks.put_whitelist(payload["symbol"], True, payload["limit"])
            self.store.delete_session(sid)
            return f"✅ 白名单已更新\n{_safe_text(result)}", self._back("s:whitelist")
        if action == "limits_confirm":
            if not self.settings.mutations_enabled:
                return "🔒 交易限额维护当前未启用，未修改任何限额。", self._back("m:stock")
            values = session["payload"]["limits"]
            order, symbol, total = values[:3]
            result = self.stocks.put_limits(order, symbol, total, values[3] if len(values) == 4 else None)
            self.store.delete_session(sid)
            return f"✅ 限额已更新\n{_safe_text(result)}", self._back("m:stock")
        if action == "v23_review_confirm":
            msg = callback["message"]
            user_id, chat_id = int(callback["from"]["id"]), int(msg["chat"]["id"])
            if not (
                self._authorized(user_id, chat_id, str(msg["chat"].get("type", "")))
                and session["flow"] == "model_btc_v23_review" and session["step"] == "confirm"
                and (session["user_id"], session["chat_id"], session["message_id"])
                == (user_id, chat_id, int(msg["message_id"]))
            ):
                return "请从原始私聊消息继续 BTC v23 审核。", self._back("m:v23approvals")
            if not self.settings.model_approval_enabled:
                return "当前只开放查看 BTC v23 审批资料。", self._back("m:v23approvals")
            payload = session["payload"]
            self.btc_v23_approvals.decide(
                payload["candidate_id"], payload["request_sha256"], payload["decision"],
                operator=f"telegram:{user_id}", reason=payload.get("reason", ""),
                telegram_user_id=user_id, telegram_chat_id=chat_id, telegram_update_id=update_id,
                telegram_callback_query_id=str(callback["id"]),
            )
            self.store.delete_session(sid)
            result = (
                "已记录 BTC v23 批准。后台完成预热核验后在计划周界切换。"
                if payload["decision"] == "approve" else "已记录 BTC v23 拒绝及原因。"
            )
            return result, self._back("m:v23approvals")
        if action == "reject_confirm":
            if not self.settings.model_approval_enabled:
                return "🔒 模型审批操作当前未启用，未写入拒绝决定。", self._back("m:approvals")
            candidate = self.approvals.find(session["payload"]["candidate_id"])
            if not candidate:
                raise ValueError("候选已不存在")
            result = self.approvals.decide(
                candidate, "reject", operator=f"telegram:{self.settings.admin_user_id}",
                reason=session["payload"]["reason"],
                telegram_user_id=int(callback["from"]["id"]),
                telegram_chat_id=int(callback["message"]["chat"]["id"]),
                telegram_update_id=update_id,
                telegram_callback_query_id=str(callback["id"]),
            )
            self.store.delete_session(sid)
            return "❌ 模型候选已拒绝，原因已记录。", self._back("m:approvals")
        if action == "exec_view":
            return self._stock_executor_detail(session)
        if action in {"exec_pause", "exec_close"}:
            intent = self.stock_desk.prepare(self.stocks, session["user_id"], action.removeprefix("exec_"),
                                             {"target":session["payload"]["executor_id"]})
            return stock_chat.intent_page(intent)
        if action == "exec_reduce":
            self.store.update_session(sid, step="input_reduce")
            return "请输入需要减仓的股数：", [[("取消", f"x:{sid}:exec_view")]]
        if action in {"exec_pause2","exec_close2","exec_reduce_confirm"}:
            return "旧确认已失效，请重新预检。", self._back("s:positions")
        raise ValueError("未知确认动作")

    def _risk_review_material(self, key: str, snapshot=None) -> dict:
        definition = self.settings.bots[key]
        strategy = "grid" if key == "grid" else "dca"
        snapshot = self.contracts.snapshot() if snapshot is None else snapshot
        try:
            status = self.reports.status()
            events = recovery_reviews.read_events(self.settings.reports_root / "risk_history.sqlite", strategy)
            return recovery_reviews.build_review(strategy, definition["bot_name"], snapshot, status, events, now=time.time())
        except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError, ServiceError):
            content = {"strategy": strategy, "bot": definition["bot_name"], "budgets": {}, "checks": {}}
            return {"ready": False, "missing": ["当前完整风险材料"], "content": content, "sha256": ""}

    def _risk_review_page(self, key: str, snapshot=None) -> tuple[str, list]:
        review = self._risk_review_material(key, snapshot)
        rows = [[("刷新复核材料", "rr:" + key), ("返回", "m:maint:" + key)]]
        if review["ready"]:
            rows.insert(0, [("申请人工复核（未恢复交易）", "rq:" + key)])
        return RichText(recovery_reviews.render(review)), rows

    def _confirm_risk_review(self, session: dict, *, user_id: int, chat_id: int, message_id: int) -> tuple[str, list]:
        key = session["payload"]["key"]
        review = self._risk_review_material(key)
        if not review["ready"] or review["sha256"] != session["payload"]["material_sha256"]:
            return "复核资料已变化或不再可信，原确认已失效；未提交申请、未恢复交易。", [[("重新查看", "rr:" + key)]]
        result = recovery_reviews.record_request(
            self.settings.state_dir / "risk_budget_reviews", review, session_id=session["session_id"],
            user_id=user_id, chat_id=chat_id, message_id=message_id, now=time.time(),
        )
        self.store.audit("RISK_BUDGET_REVIEW_REQUESTED", user_id=user_id, chat_id=chat_id,
                         details={"request_id": result["request_id"], "material_sha256": review["sha256"],
                                  "status": result["status"], "execution_authorized": False})
        return ("人工复核申请已记录：待复核，未恢复交易。\n"
                "当前没有自动恢复执行器；历史损失与 HWM、模型/宏观/Guard 限制均保留。\n"
                "真正恢复还需明确批准新预算及后端执行。", self._back("m:maintenance"))

    def _maintenance_action(self, key: str, action: str) -> tuple[str, list]:
        definition = self.settings.bots[key]
        if action == "view":
            return self._maintenance_menu(key)
        if action in {"stop", "start", "restart"}:
            snapshot = self.contracts.snapshot()
            if action in {"start", "restart"} and recovery_reviews.needs_review("grid" if key == "grid" else "dca", snapshot):
                return self._risk_review_page(key, snapshot)
            allowed, reason = ContractReader.resume_allowed(
                "grid" if key == "grid" else "dca", snapshot
            )
            if action in {"start", "restart"} and not allowed:
                return f"⛔ 当前不能恢复/重启交易\n原因：{reason}", self._back(f"m:maint:{key}")
            label = {"stop": "停止并撤单", "start": "恢复交易", "restart": "安全重启"}[action]
            return (
                f"确认{label} {definition['bot_name']}？\n风控预检：{reason}",
                [[("确认执行", f"c:{key}:{action}"), ("取消", f"m:maint:{key}")]],
            )
        raise ValueError("未知机器人动作")

    def _confirm_maintenance(self, key: str, action: str, *, request_id: str) -> tuple[str, list]:
        if action not in {"stop","start","restart"}:
            raise ValueError("未知维护动作")
        if action in {"start","restart"}:
            snapshot = self.contracts.snapshot()
            if recovery_reviews.needs_review("grid" if key == "grid" else "dca", snapshot):
                return self._risk_review_page(key, snapshot)
            allowed, reason = ContractReader.resume_allowed("grid" if key=="grid" else "dca", snapshot)
            if not allowed:
                return "⛔ 当前风控阻止恢复／重启："+reason, self._back("m:maintenance")
        if not self.settings.mutations_enabled:
            return "🔒 机器人维护操作当前未启用，未执行任何变更。", self._back(f"m:maint:{key}")
        definition = self.settings.bots[key]
        idempotency = f"bot-maintenance:{request_id}:{definition['bot_name']}:{action}"
        claimed, existing = self.store.claim_action(idempotency)
        if claimed:
            try:
                if action == "stop":
                    result = self.hummingbot.stop(definition["bot_name"])
                elif action == "start":
                    result = self.hummingbot.start(definition)
                else:
                    result = self.hummingbot.restart(definition)
                self.store.finish_action(idempotency, "COMPLETE", result)
            except Exception as exc:
                self.store.finish_action(idempotency, "FAILED", {"error": _safe_text(exc)})
                raise
        else:
            result = existing or {}
        return f"维护请求结果\n机器人：{definition['bot_name']}\n结果：{_safe_text(result)}", self._back(f"m:maint:{key}")

    def _handle_callback(self, update_id: int, callback: dict) -> None:
        received_at = time.time()
        user_id = int(callback.get("from", {}).get("id", 0))
        message = callback.get("message", {})
        chat = message.get("chat", {})
        chat_id = int(chat.get("id", 0))
        message_id = int(message.get("message_id", 0))
        callback_id = str(callback.get("id", ""))
        data = str(callback.get("data", ""))
        if not self._authorized(user_id, chat_id, str(chat.get("type", ""))):
            self.store.audit("ACCESS_DENIED", user_id=user_id, chat_id=chat_id, update_id=update_id,
                             callback_id=callback_id, details={"surface": "callback"})
            self.telegram.answer_callback(callback_id, "无权访问", True)
            return
        try:
            if data.startswith("m:") or data in {
                "s:whitelist", "s:limits", "s:positions", "s:scheduled",
            }:
                self.store.clear_sessions(user_id, chat_id)
            if data.startswith(("d:rule:", "d:rf:", "d:ruleop:")):
                text, rows = stock_chat.rule_editor(self,data,user_id,chat_id,message_id)
            elif data == "d:intents":
                text, rows = stock_chat.browse(self, "intents")
            elif data == "d:quote":
                session = self.store.create_session(user_id, chat_id, "stock_quote", message_id)
                self.store.update_session(session["session_id"], step="input")
                text, rows = "请输入股票代码，例如 AAPL。", self._back("m:stock")
            elif data.startswith("d:b:"):
                _, _, name, page = data.split(":")
                text, rows = stock_chat.browse(self, name, int(page))
            elif data.startswith("d:view:"):
                text, rows = stock_chat.intent_page(self.stock_desk.reconcile(self.stocks, user_id, data[7:]))
            elif data.startswith("d:confirm:"):
                text, rows = self._confirm_stock_intent(user_id, data[10:])
            elif data.startswith("d:discard:"):
                text, rows = stock_chat.intent_page(self.stock_desk.discard(user_id, data[10:]))
            elif data.startswith("d:adopt:"):
                symbol = data.split(":",2)[2]
                session = self.store.create_session(user_id, chat_id, "stock_adoption", message_id)
                self.store.update_session(session["session_id"], step="input", payload={"symbol":symbol})
                text = (f"纳管 {symbol} · 输入股数,每股成本(USDC),止损%,持仓天数。"
                        "\n可继续填写 ,止盈%，再选填 ,追踪启动%,追踪回撤%。")
                rows = self._back("m:stock")
            elif data in {"m:home", "m:overview", "m:profit"}:
                text, rows = self._command_route(data)
            elif data == "m:simple_audit":
                text, rows = simple_audit_view.page(self.settings.reports_root)
            elif data in {"sa:account", "sa:robots"}:
                try:
                    path = simple_audit_view.chart(self.settings.reports_root, data.split(":")[1])
                    self.telegram.send_file(chat_id, str(path), caption="")
                    text, rows = simple_audit_view.page(self.settings.reports_root)
                except Exception:
                    text, rows = "图片尚未生成、校验失败或发送失败，请稍后重试。", simple_audit_view.ROWS
            elif data == "m:audit" or data.startswith("au:"):
                text, rows = "账户稽核功能已撤回；交易和原有收益报告不受影响。", self._back("m:home")
            elif data == "m:risk":
                text, rows = self._risk(), self._risk_rows()
            elif data.startswith("r:"):
                parts = data.split(":")
                _, strategy, pair = parts[:3]
                page = max(0, int(parts[3])) if len(parts) > 3 else 0
                text, rows = self._risk_detail(strategy, pair, page), [
                    [("⬅️ 风控总览", "m:risk"), ("🏠 主菜单", "m:home")]
                ]
                pages = getattr(text, "pages", 1)
                page = getattr(text, "page", 0)
                rows.insert(0, [("🔄 刷新", f"r:{strategy}:{pair}:{page}")])
                if pages > 1:
                    rows.insert(0, [("上一页", f"r:{strategy}:{pair}:{(page-1)%pages}"),
                                    ("下一页", f"r:{strategy}:{pair}:{(page+1)%pages}")])
            elif data == "m:errors":
                text, rows = self._errors(), self._back()
            elif data == "m:models":
                text, rows = self._models()
            elif data.startswith("p:"):
                text, rows = self._handle_parameters(data, chat_id, requested_at=received_at)
            elif data == "m:approvals":
                text, rows = self._approvals_menu()
            elif data == "m:v23approvals":
                text, rows = self._v23_review_page()
            elif data == "m:stock":
                text, rows = self._stock_menu()
            elif data == "m:dca":
                text, rows = self._dca_menu()
            elif data == "m:maintenance":
                text, rows = "🔧 系统维护\n\n所有变更都需二次确认；恢复不会绕过风控门。", [[("Grid", "m:maint:grid")],[("DCA BTC", "m:maint:dca_btc"),("DCA ETH", "m:maint:dca_eth")], [("🏠 主菜单", "m:home")]]
            elif data.startswith("m:maint:"):
                text, rows = self._maintenance_menu(data.split(":",2)[2])
            elif data.startswith("m:bot:"):
                text, rows = self._bot_menu(data.split(":", 2)[2])
            elif data.startswith("tv:"):
                _,strategy,index=data.split(":")
                text,rows=trading_view.page(self.settings.reports_root,strategy,int(index),reason_cn=_reason_cn)
            elif data.startswith(("b:","c:")):
                text,rows="旧控制按钮已停用；请进入系统维护重新选择并确认。",self._back("m:maintenance")
            elif data.startswith("mt:"):
                _,key,action=data.split(":")
                text,rows=self._maintenance_action(key,action)
                if any(callback.startswith('c:') for row in rows for _,callback in row):
                    self.store.clear_sessions(user_id,chat_id)
                    session=self.store.create_session(user_id,chat_id,'maintenance',message_id)
                    self.store.update_session(session['session_id'],step='confirm',payload={'key':key,'action':action})
                    rows=[[("确认执行",'mc:'+session['session_id']),("取消",'m:maintenance')]]
            elif data.startswith("mc:"):
                session=self.store.get_session(data.split(":",1)[1])
                if not session or session['flow']!='maintenance' or session['step']!='confirm' or session['user_id']!=user_id or session['chat_id']!=chat_id or session['message_id']!=message_id:
                    text,rows="维护确认已失效，请从系统维护重新发起。",self._back("m:maintenance")
                else:
                    self.store.update_session(session['session_id'],step='consumed')
                    text,rows=self._confirm_maintenance(session['payload']['key'],session['payload']['action'],request_id=session['session_id'])
            elif data.startswith("rr:"):
                self.store.clear_sessions(user_id, chat_id)
                text, rows = self._risk_review_page(data.split(":", 1)[1])
            elif data.startswith("rq:"):
                key = data.split(":", 1)[1]
                review = self._risk_review_material(key)
                self.store.clear_sessions(user_id, chat_id)
                if not review["ready"]:
                    text, rows = self._risk_review_page(key)
                else:
                    session = self.store.create_session(user_id, chat_id, "risk_budget_review", message_id)
                    self.store.update_session(session["session_id"], step="confirm", payload={
                        "key": key, "material_sha256": review["sha256"],
                    })
                    text = RichText(recovery_reviews.render(review) + "\n\n确认提交人工复核申请？此确认不批准新预算、不恢复交易。")
                    rows = [[("确认申请（仅待复核）", "rc:" + session["session_id"]), ("取消", "m:maintenance")]]
            elif data.startswith("rc:"):
                session = self.store.get_session(data.split(":", 1)[1])
                if (not session or session["flow"] != "risk_budget_review" or session["step"] != "confirm"
                        or session["user_id"] != user_id or session["chat_id"] != chat_id or session["message_id"] != message_id):
                    text, rows = "复核确认已失效；未提交申请、未恢复交易。", self._back("m:maintenance")
                else:
                    self.store.update_session(session["session_id"], step="consumed")
                    text, rows = self._confirm_risk_review(session, user_id=user_id, chat_id=chat_id, message_id=message_id)
            elif data == "s:new:order":
                text, rows = self._new_stock_session("stock_order", user_id, chat_id, message_id)
            elif data == "s:new:position":
                text, rows = self._new_stock_session("stock_position", user_id, chat_id, message_id)
            elif data == "s:whitelist":
                text, rows = self._stock_whitelist()
            elif data == "s:limits":
                text, rows = self._stock_limits(), [[("修改", "s:limits_input"), ("⬅️ 返回", "m:stock")]]
            elif data == "s:positions" or data.startswith("s:positions:"):
                page = int(data.rsplit(":",1)[1]) if data.startswith("s:positions:") else 0
                text, rows = self._stock_executors_menu(user_id, chat_id, message_id, page)
            elif data == "s:scheduled" or data.startswith("s:scheduled:"):
                page = int(data.rsplit(":", 1)[1]) if data.startswith("s:scheduled:") else 0
                text, rows = self._stock_scheduled_menu(page)
            elif data == "s:wl_input":
                session = self.store.create_session(user_id, chat_id, "whitelist_input", message_id)
                self.store.update_session(session["session_id"], step="input")
                text, rows = "请输入：股票代码 [单股票上限]\n例如：AAPL 1000", [[("取消", "m:stock")]]
            elif data == "s:limits_input":
                session = self.store.create_session(user_id, chat_id, "limits_input", message_id)
                self.store.update_session(session["session_id"], step="input")
                text, rows = "请输入：单笔,单股票,总持仓[,日亏损]\n例如：500,1000,2000,200", [[("取消", "m:stock")]]
            elif data.startswith("s:wl_toggle:"):
                text, rows = "ℹ️ 白名单停用功能已移除，请直接删除。", self._back("s:whitelist")
            elif data.startswith("s:wl_delete:"):
                symbol = data.split(":", 2)[2]
                row = next((item for item in self.stocks.whitelist() if item.get("symbol") == symbol), None)
                if not row:
                    raise ValueError("白名单项目不存在")
                session = self.store.create_session(user_id, chat_id, "whitelist_delete", message_id)
                self.store.update_session(session["session_id"], step="confirm", payload={"symbol": symbol})
                text, rows = (
                    f"确认删除 {symbol}？\n这会立即禁止新增BUY，但不会自动卖出已有仓位。",
                    [[("确认删除", f"x:{session['session_id']}:wl_delete_confirm"), ("取消", "s:whitelist")]],
                )
            elif data.startswith("w:"):
                _, sid, action, value = data.split(":", 3)
                session = self.store.get_session(sid)
                if not session:
                    text, rows = "向导已过期，请重新开始。", self._back("m:stock")
                elif (session["user_id"], session["chat_id"], session["message_id"]) != (user_id, chat_id, message_id):
                    text, rows = "请从原始私聊消息继续操作。", self._back("m:stock")
                elif action == "confirm":
                    text, rows = "旧确认已失效，请按交易意向编号核对。", [[("查看意向","d:intents")]]
                elif action == "cancel":
                    self.store.delete_session(sid)
                    text, rows = "已取消，未执行任何变更。", self._back("m:stock")
                elif action == "input":
                    step = {"amount": "input_amount", "shares": "input_shares", "price": "input_price", "barriers": "input_barriers"}[value]
                    self.store.update_session(sid, step=step)
                    prompts = {
                        "amount": "请输入USDC金额：", "shares": "请输入股数：", "price": "请输入限价：",
                        "barriers": "请输入：止盈%,止损%,持仓天数，例如 3,2,7",
                    }
                    if value == "price":
                        side = str(session["payload"].get("side", "BUY"))
                        context, _ = self._stock_quote_context(session["payload"]["symbol"], side)
                        text = f"{context}\n\n请输入自定义LIMIT入场价（USDC）："
                    elif value == "barriers" and session["flow"] == "stock_position":
                        context, quote = self._stock_quote_context(session["payload"]["symbol"], "BUY")
                        entry = session["payload"].get("price", quote["ask"])
                        text = (
                            f"{context}\n\n当前入场参考：{entry} USDC\n"
                            "请输入：止盈%,止损%,持仓天数，例如 3,2,7"
                        )
                    else:
                        text = prompts[value]
                    rows = [[("取消", f"w:{sid}:cancel:-")]]
                elif session["flow"] == "stock_order":
                    text, rows = self._stock_order_step(session, action, value)
                else:
                    text, rows = self._stock_position_step(session, action, value)
            elif data.startswith("q:"):
                _, schedule_id, action = data.split(":", 2)
                if action in {"view", "refresh"}:
                    text, rows = self._stock_scheduled_detail(schedule_id)
                elif action in {"cancel", "confirm_cancel"}:
                    text, rows = self._stock_scheduled_cancel(schedule_id, confirmed=action == "confirm_cancel")
                else:
                    raise ValueError("未知待开市订单操作")
            elif data.startswith("a:"):
                text, rows = self._handle_model_approval(data, callback, update_id, requested_at=received_at)
            elif data.startswith("a23:"):
                text, rows = self._handle_v23_review(data, callback)
            elif data.startswith("x:"):
                text, rows = self._handle_session_action(data, callback, update_id)
            else:
                raise ValueError("未知操作")
            edited = self._edit_or_send(chat_id, message_id, text, rows)
            if data.startswith("a23:") and data.rsplit(":", 1)[-1] in {"approve", "reject"}:
                session = self.store.active_session(user_id, chat_id)
                new_message_id = edited.get("message_id")
                if (
                    session and session["flow"] == "model_btc_v23_review"
                    and session["message_id"] == message_id and new_message_id and new_message_id != message_id
                ):
                    self.store.update_session(session["session_id"], message_id=new_message_id)
            self.telegram.answer_callback(callback_id, "已处理")
            self.store.audit("CALLBACK_COMPLETE", user_id=user_id, chat_id=chat_id, update_id=update_id,
                             callback_id=callback_id, details={"action": data})
        except Exception as exc:
            logger.warning("callback failed action=%s type=%s", data, type(exc).__name__)
            self.telegram.answer_callback(callback_id, _safe_text(exc, 180), True)
            self.store.audit("CALLBACK_FAILED", user_id=user_id, chat_id=chat_id, update_id=update_id,
                             callback_id=callback_id, details={"action": data, "error": _safe_text(exc)})
            return
        if data.startswith("p:roll:") or (data.startswith("a:") and data.endswith(":rolling")):
            # The private inline response has been acknowledged. A cache hit can
            # be sent before the next Telegram poll or periodic maintenance.
            self._notify_rolling()

    def _handle_message(self, update_id: int, message: dict) -> None:
        user_id = int(message.get("from", {}).get("id", 0))
        chat = message.get("chat", {})
        chat_id = int(chat.get("id", 0))
        if not self._authorized(user_id, chat_id, str(chat.get("type", ""))):
            self.store.audit("ACCESS_DENIED", user_id=user_id, chat_id=chat_id, update_id=update_id,
                             details={"surface": "message"})
            return
        text = str(message.get("text", "")).strip()
        try:
            command = text.split(maxsplit=1)[0].split("@", 1)[0].lower() if text else ""
            route = "m:home" if text == "菜单" else COMMAND_ROUTES.get(command)
            if route:
                self.store.clear_sessions(user_id, chat_id)
                rendered, rows = self._command_route(route)
            else:
                session = self.store.active_session(user_id, chat_id)
                if not session:
                    rendered, rows = "请使用菜单按钮开始操作。", HOME_ROWS
                else:
                    rendered, rows = self._handle_text_session(message, session)
            if not route and session and session["flow"] in {
                "stock_order", "stock_position", "executor_action", "stock_adoption", "stock_quote", "model_btc_v23_review",
            }:
                msg = self._edit_or_send(chat_id, session.get("message_id"), rendered, rows)
                if msg.get("message_id") and self.store.get_session(session["session_id"]):
                    self.store.update_session(session["session_id"], message_id=msg["message_id"])
            else:
                self.telegram.send(chat_id, rendered, rows)
            self.store.audit("MESSAGE_COMPLETE", user_id=user_id, chat_id=chat_id, update_id=update_id,
                             details={"command": text[:50]})
        except Exception as exc:
            self.telegram.send(chat_id, f"输入无效：{_safe_text(exc)}", [[("🏠 主菜单", "m:home")]])
            self.store.audit("MESSAGE_FAILED", user_id=user_id, chat_id=chat_id, update_id=update_id,
                             details={"error": _safe_text(exc)})

    def handle_update(self, update: dict) -> None:
        update_id = int(update.get("update_id", -1))
        if update_id < 0 or not self.store.claim_update(update_id):
            return
        if isinstance(update.get("callback_query"), dict):
            self._handle_callback(update_id, update["callback_query"])
        elif isinstance(update.get("message"), dict):
            self._handle_message(update_id, update["message"])
        self.store.set_metadata("telegram_offset", update_id + 1)

    def _health(self, error: str = "") -> None:
        payload = {
            "schema": "trading-management-bot-health-v2",
            "generated_at": time.time(),
            "mutations_enabled": self.settings.mutations_enabled,
            "model_approval_enabled": self.settings.model_approval_enabled,
            "admin_configured": self.settings.admin_user_id > 0,
            "last_error": error,
        }
        temporary = self.settings.health_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, self.settings.health_path)

    def _sync_command_menu(self) -> None:
        admin_id = self.settings.admin_user_id
        self.telegram.set_commands(BOT_COMMANDS)
        admin_commands = list(BOT_COMMANDS)
        if self.miniapp:
            admin_commands.append({"command": "stocks", "description": "打开美股交易台"})
        self.telegram.set_commands(admin_commands, chat_id=admin_id)
        self.telegram.set_commands_menu(admin_id)

    def run(self) -> None:
        if self.miniapp:
            self.miniapp.start()
        if self.store.metadata("telegram_initialized") != "true":
            self.telegram.delete_webhook(drop_pending_updates=True)
            self.store.set_metadata("telegram_initialized", "true")
        try:
            self._sync_command_menu()
        except TelegramError as exc:
            logger.warning("Telegram command menu sync failed: %s", exc)
        offset = int(self.store.metadata("telegram_offset", "0") or 0)
        self._health()
        while self.running:
            try:
                for update in self.telegram.get_updates(offset, timeout=25):
                    self.handle_update(update)
                    offset = max(offset, int(update.get("update_id", -1)) + 1)
                    self.store.set_metadata("telegram_offset", offset)
                self._notify_new_model_candidates()
                self._notify_stock_schedules()
                self._notify_rolling()
                self._health()
            except TelegramError as exc:
                logger.warning("Telegram polling transient failure: %s", exc)
                self._health(str(exc))
                time.sleep(3)
            except Exception as exc:
                logger.exception("management loop failed")
                self._health(f"{type(exc).__name__}: {_safe_text(exc)}")
                time.sleep(3)


def main() -> int:
    bot = TradingManagementBot(Settings.from_env())
    signal.signal(signal.SIGTERM, bot.stop)
    signal.signal(signal.SIGINT, bot.stop)
    try:
        bot.run()
    finally:
        if bot.miniapp:
            bot.miniapp.close()
        bot.store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
