from __future__ import annotations

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from stocks_runtime.settings import dedicated_database_url, validate_paper_startup_policy

validate_paper_startup_policy()

os.environ["DATABASE_URL"] = dedicated_database_url(
    os.environ["DATABASE_URL"], os.getenv("BINANCE_STOCKS_DATABASE_NAME", "hummingbot_stocks")
)

from config import settings as api_settings  # noqa: E402
from database import AsyncDatabaseManager  # noqa: E402
from hummingbot.client.config.config_crypt import ETHKeyFileSecretManger  # noqa: E402
from hummingbot.strategy_v2.executors.binance_stocks_order_executor import (  # noqa: E402
    BinanceStocksOrderExecutor,
)
from hummingbot.strategy_v2.executors.binance_stocks_position_executor import (  # noqa: E402
    BinanceStocksPositionExecutor,
)
from hummingbot.strategy_v2.executors.order_executor.data_types import OrderExecutorConfig  # noqa: E402
from hummingbot.strategy_v2.executors.position_executor.data_types import PositionExecutorConfig  # noqa: E402
from hummingbot.strategy_v2.models.base import RunnableStatus  # noqa: E402

from stocks_runtime.binance_client import BinanceStocksReadClient  # noqa: E402
from stocks_runtime.adoption import LiveAdoptions, reconcile_adoptions  # noqa: E402
from stocks_runtime.live_account import LiveStocksAccount  # noqa: E402
from stocks_runtime.account_costs import WalletPositionCosts, account_quote_symbol  # noqa: E402
from stocks_runtime.live_buy_catalog import LIVE_BUY_ADDITIONS, eligible_live_buy_additions  # noqa: E402
from stocks_runtime.reconciliation import HistoryReconciler  # noqa: E402
from stocks_runtime.auth import auth_user, require_reconciliation_read_only, require_session_live_confirmation  # noqa: E402
from stocks_runtime.async_orders import AsyncStocksOrderScheduler  # noqa: E402
from stocks_runtime.session_orders import SessionOrders  # noqa: E402
from stocks_runtime.session_rounds import SessionRounds, router as session_round_router  # noqa: E402
from stocks_runtime.ledger import LedgerLimits, PostgresManagedLedger  # noqa: E402
from stocks_runtime.market_calendar import (  # noqa: E402
    persisted_market_state_is_current,
    phases_conflict,
    xnys_market_state,
)
from stocks_runtime.executor_config import normalize_executor_config  # noqa: E402
from stocks_runtime.policy import StocksExecutorPolicy  # noqa: E402
from stocks_runtime.paper_broker import PostgresPaperBroker  # noqa: E402
from stocks_runtime.paper_broker import reconcile_checkpoint_terminal_orders  # noqa: E402
from stocks_runtime.paper_exchange import BinanceStocksPaperExchange  # noqa: E402
from stocks_runtime.router import router as stocks_router  # noqa: E402
from stocks_runtime.settings import StocksRuntimeSettings  # noqa: E402
from stocks_runtime.whitelist_market_data import refresh_whitelist_quotes  # noqa: E402
from routers import executors as executors_router  # noqa: E402
from services.accounts_service import AccountsService  # noqa: E402
from services.executor_service import ExecutorService  # noqa: E402
from services.market_data_service import MarketDataService  # noqa: E402
from services.trading_service import TradingService  # noqa: E402
from services.unified_connector_service import UnifiedConnectorService  # noqa: E402
from utils.security import BackendAPISecurity  # noqa: E402


logger = logging.getLogger(__name__)


def _start_whitelist_order_book_tracker(connector) -> None:
    """Start the Stocks BBO tracker without waiting for an Executor request.

    Hummingbot API intentionally starts ordinary connector order books lazily.
    The Stocks asynchronous scheduler, however, must see a ready connector
    before it is allowed to create that first Executor. Starting the already
    whitelist-scoped tracker here breaks that dependency cycle while retaining
    the connector's normal REST snapshot and WebSocket lifecycle.
    """
    tracker = getattr(connector, "order_book_tracker", None)
    trading_pairs = list(getattr(connector, "trading_pairs", []) or [])
    if tracker is None or not trading_pairs or tracker.ready:
        return
    init_task = getattr(tracker, "_init_order_books_task", None)
    stream_task = getattr(tracker, "_order_book_stream_listener_task", None)
    tracker_running = any(task is not None and not task.done() for task in (init_task, stream_task))
    if not tracker_running:
        tracker.start()
        logger.info("Started whitelist-only Binance Stocks BBO tracker for %s", trading_pairs)


def _start_restored_executor(executor) -> None:
    """Resume a checkpoint through RunnableBase.start without losing its phase."""
    resume_status = executor.status
    executor._status = RunnableStatus.NOT_STARTED
    executor.start()
    # start() schedules the loop for the next event-loop turn, so restoring a
    # risk exit phase here cannot race a RUNNING control iteration.
    if resume_status == RunnableStatus.SHUTTING_DOWN:
        executor._status = RunnableStatus.SHUTTING_DOWN


def _items(payload: Any) -> list[Dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("symbols", "data", "items", "rows"):
            if isinstance(payload.get(key), list):
                return [item for item in payload[key] if isinstance(item, dict)]
    return []


def _direct_symbols(market_info: Any) -> set[str]:
    result = set()
    for item in _items(market_info):
        symbol = str(item.get("symbol", "")).upper()
        status = str(item.get("status", item.get("tradingStatus", "TRADING"))).upper()
        if symbol and item.get("tokenized") is not True and status not in {"DELISTED", "INACTIVE", "UNAVAILABLE"}:
            result.add(symbol)
    return result


def _ensure_master_account_scaffold() -> None:
    """Create only non-secret API config files in the isolated credential volume."""
    # ExchangePyBase's failure path persists the global client config. The API
    # image does not ship Hummingbot Client's conf directory, so create only the
    # parent directory here; config_helpers remains responsible for the file.
    from hummingbot.client.config.config_helpers import CLIENT_CONFIG_PATH

    CLIENT_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    root = Path("/hummingbot-api/bots/credentials/master_account")
    connectors = root / "connectors"
    connectors.mkdir(parents=True, exist_ok=True)
    defaults = {
        "conf_client.yml": "global_token:\n  global_token_name: USDC\n",
        "conf_fee_overrides.yml": "{}\n",
        "hummingbot_logs.yml": "{}\n",
    }
    for name, content in defaults.items():
        path = root / name
        if not path.exists():
            path.write_text(content, encoding="utf-8")


def _trading_date(market_info: Any) -> str | None:
    if isinstance(market_info, dict):
        value = market_info.get("tradingDate", market_info.get("trading_date"))
        if value:
            return str(value)
    for item in _items(market_info):
        value = item.get("tradingDate", item.get("trading_date"))
        if value:
            return str(value)
    return None


async def _refresh_runtime(app, stop: asyncio.Event) -> None:
    client = app.state.stocks_read_client
    ledger = app.state.stocks_ledger
    policy = app.state.stocks_policy
    while not stop.is_set():
        try:
            held_symbols = set()
            if app.state.stocks_settings.mode == "PAPER":
                await app.state.stocks_paper_broker.reconcile_managed_fills()
                await _synchronize_position_inventory(app)
                account = await app.state.stocks_paper_broker.account()
                total = Decimal(account["equity"])
                available = Decimal(account["available_cash"])
                ledger.set_quote_balances(total, available)
                await app.state.stocks_paper_broker.snapshot_equity_if_due()
            else:
                try:
                    snapshot = await app.state.stocks_live_account.refresh()
                    held_symbols.update(account_quote_symbol(row["symbol"]) for row in snapshot["items"] if row["total"])
                except Exception as exc:
                    logger.warning("Stocks funding wallet refresh failed (%s)", type(exc).__name__)
                held_symbols.update(await ledger.managed_positions())
            await _synchronize_market_state(app)
            symbols = _direct_symbols(app.state.stocks_market_info)
            refresh = await refresh_whitelist_quotes(
                client=client,
                ledger=ledger,
                available_symbols=symbols,
                connector=getattr(app.state, "stocks_connector", None),
                market_data_service=app.state.market_data_service,
                held_symbols=held_symbols,
            )
            prices = refresh.prices
            app.state.stocks_price_symbols = list(refresh.symbols)
            app.state.stocks_price_errors = dict(refresh.errors)
            connector = getattr(app.state, "stocks_connector", None)
            if client.api_key and app.state.stocks_settings.mode != "PAPER":
                try:
                    await app.state.stocks_live_account.record_equity(connector)
                except Exception as exc:
                    logger.warning("Stocks equity snapshot failed (%s)", type(exc).__name__)
            if connector is not None and app.state.stocks_settings.mode != "PAPER":
                await connector._update_balances()
            trading_date = (
                connector.market_state_metadata.get("trading_date") if connector is not None else None
            ) or _trading_date(app.state.stocks_market_info)
            policy.update_market(symbols, prices, trading_date)
            if client.api_key and app.state.stocks_settings.mode != "PAPER":
                await _detect_external_activity(app)
                if not app.state.stocks_reconcile_only:
                    await _synchronize_position_inventory(app)
                    if app.state.stocks_history.ready:
                        await reconcile_adoptions(app)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("Stocks reconciliation refresh failed (%s)", type(exc).__name__)
        try:
            await asyncio.wait_for(stop.wait(), timeout=5)
        except asyncio.TimeoutError:
            pass


async def _synchronize_position_inventory(app, executor_id: str | None = None) -> None:
    """Bind active PositionExecutor exit quantities to their owned ledger lots."""
    service = app.state.executor_service
    for current_id, executor in list(service._active_executors.items()):
        if executor_id is not None and current_id != executor_id:
            continue
        synchronize = getattr(executor, "synchronize_managed_remaining", None)
        if synchronize is None:
            continue
        metadata = service._executor_metadata.get(current_id, {})
        config = metadata.get("config", {})
        pair = str(config.get("trading_pair", ""))
        symbol = pair.rsplit("-", 1)[0].upper()
        if not symbol:
            continue
        remaining = await app.state.stocks_ledger.managed_total(current_id, symbol)
        synchronize(remaining)


async def _synchronize_market_state(app, *, bootstrap: bool = False) -> None:
    connector = getattr(app.state, "stocks_connector", None)
    if connector is None:
        return
    local = xnys_market_state()
    now_ts = local.observed_at.timestamp()
    metadata = connector.market_state_metadata
    if bootstrap:
        stored = await app.state.stocks_ledger.load_market_state()
        if stored and persisted_market_state_is_current(
            trading_date=stored.get("market_trading_date"),
            valid_until=stored.get("market_valid_until"),
            local=local,
        ):
            connector.restore_market_state(
                stored["market_phase"], source=stored["market_phase_source"],
                event_timestamp=stored["market_event_at"].timestamp() if stored.get("market_event_at") else now_ts,
                valid_until=stored["market_valid_until"].timestamp(),
                trading_date=stored.get("market_trading_date"),
                conflict=bool(stored.get("market_state_conflict")),
            )
            metadata = connector.market_state_metadata
        else:
            connector.restore_market_state(
                local.phase, source=local.source, event_timestamp=now_ts,
                valid_until=local.valid_until.timestamp(), trading_date=local.trading_date,
            )
            metadata = connector.market_state_metadata
    elif (
        metadata["source"] == "BINANCE" and metadata.get("trading_date")
        and str(metadata["trading_date"]) != local.trading_date
    ):
        # A transition-only Binance calendar event from the previous session
        # cannot remain authoritative after the New York trading date rolls.
        connector.restore_market_state(
            local.phase, source=local.source, event_timestamp=now_ts,
            valid_until=local.valid_until.timestamp(), trading_date=local.trading_date,
        )
        metadata = connector.market_state_metadata
    elif metadata["source"] == "BINANCE" and metadata["event_timestamp"] > getattr(
        app.state, "stocks_last_market_event_timestamp", 0
    ):
        conflict = phases_conflict(metadata["phase"], local.phase)
        connector.restore_market_state(
            metadata["phase"], source="BINANCE", event_timestamp=metadata["event_timestamp"],
            valid_until=local.valid_until.timestamp(),
            trading_date=metadata.get("trading_date") or local.trading_date, conflict=conflict,
        )
        metadata = connector.market_state_metadata
    elif metadata["valid_until"] <= now_ts:
        connector.restore_market_state(
            local.phase, source=local.source, event_timestamp=now_ts,
            valid_until=local.valid_until.timestamp(), trading_date=local.trading_date,
        )
        metadata = connector.market_state_metadata
    app.state.stocks_last_market_event_timestamp = metadata["event_timestamp"]
    event_at = datetime.fromtimestamp(metadata["event_timestamp"] or now_ts, tz=timezone.utc)
    valid_until = datetime.fromtimestamp(metadata["valid_until"] or local.valid_until.timestamp(), tz=timezone.utc)
    await app.state.stocks_ledger.save_market_state(
        phase=metadata["phase"], source=metadata["source"], event_at=event_at,
        valid_until=valid_until, trading_date=metadata.get("trading_date") or local.trading_date,
        conflict=bool(metadata["conflict"]),
    )
    broker = getattr(app.state, "stocks_paper_broker", None)
    if broker is not None:
        broker.update_market_state(
            metadata["phase"], getattr(connector, "_trading_status", {}),
            getattr(connector, "_tradability", {}), metadata.get("trading_date") or local.trading_date,
        )


async def _detect_external_activity(app) -> None:
    """Reconcile the signed account history and protect existing managed exposure."""
    new_external_activity = await app.state.stocks_history.refresh(app.state.stocks_read_client)
    if not new_external_activity or app.state.stocks_reconcile_only:
        return
    for executor_id, executor in list(app.state.executor_service._active_executors.items()):
        metadata = app.state.executor_service._executor_metadata.get(executor_id, {})
        if metadata.get("account_name") != "stocks_managed":
            continue
        if hasattr(executor, "freeze_entry_due_external_activity"):
            executor.freeze_entry_due_external_activity()
        elif str(metadata.get("config", {}).get("side", "")).upper() == "BUY":
            await app.state.executor_service.stop_executor(executor_id, keep_position=True)


def _install_executor_policy(app) -> None:
    service = app.state.executor_service
    service.EXECUTOR_REGISTRY = {
        "order_executor": (BinanceStocksOrderExecutor, OrderExecutorConfig),
        "position_executor": (BinanceStocksPositionExecutor, PositionExecutorConfig),
    }
    original_create = service.create_executor
    original_complete = service._handle_executor_completion

    async def guarded_create(executor_config, account_name=None, controller_id=None):
        executor_config = normalize_executor_config(executor_config)
        pair = str(executor_config.get("trading_pair", ""))
        symbol = pair.rsplit("-", 1)[0].upper()
        if symbol in app.state.stocks_policy.symbols:
            try:
                quote = await app.state.stocks_read_client.quote(symbol)
                bid = Decimal(str(quote.get("bidPrice", quote.get("bid", "0"))))
                ask = Decimal(str(quote.get("askPrice", quote.get("ask", "0"))))
                executable = ask if ask > 0 else bid
                if executable > 0:
                    app.state.stocks_policy.prices[symbol] = executable
                    connector = getattr(app.state, "stocks_connector", None)
                    if app.state.stocks_settings.mode == "PAPER" and connector is not None:
                        connector.process_quote_event(quote)
            except Exception:
                # Credential-free Paper validates explicit LIMIT prices. It
                # cannot pretend to have a fresh BBO for MARKET requests.
                if app.state.stocks_settings.mode != "PAPER":
                    raise
        preview = await app.state.stocks_policy.validate_and_reserve(
            executor_config, account_name or "stocks_managed", controller_id
        )
        executor_id = str(executor_config["id"])
        if not preview["would_submit"]:
            await app.state.stocks_ledger.release_intent(executor_id, f"{app.state.stocks_settings.mode}_VALIDATED")
            return {
                "executor_id": executor_id,
                "executor_type": executor_config["type"],
                "connector_name": "binance_stocks",
                "trading_pair": executor_config["trading_pair"],
                "controller_id": controller_id or "stocks-runtime",
                "status": f"{app.state.stocks_settings.mode}_VALIDATED_NO_ORDER",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        if app.state.stocks_settings.mode == "LIVE" and not app.state.stocks_settings.disclaimer_confirmed:
            await app.state.stocks_ledger.release_intent(executor_id, "BLOCKED_DISCLAIMER")
            raise HTTPException(status_code=409, detail="Binance Stocks disclaimer is not confirmed")
        try:
            return await original_create(executor_config, "stocks_managed", controller_id or "stocks-runtime")
        except Exception:
            await app.state.stocks_ledger.release_intent(executor_id, "CREATE_FAILED")
            raise

    async def guarded_complete(executor_id: str):
        executor = service._active_executors.get(executor_id)
        close_type = getattr(getattr(executor, "close_type", None), "name", "COMPLETED")
        broker = getattr(app.state, "stocks_paper_broker", None)
        adoptions = getattr(app.state, "stocks_adoptions", None)
        if broker is not None and executor is not None:
            metadata = service._executor_metadata.get(executor_id, {})
            state = executor.paper_checkpoint_state() if hasattr(executor, "paper_checkpoint_state") else {}
            await broker.save_checkpoint(
                executor_id,
                metadata.get("config", {}),
                metadata,
                state,
                "TERMINATED",
            )
        if adoptions is not None and executor is not None:
            await adoptions.checkpoint_executor(executor_id, executor)
        await original_complete(executor_id)
        await app.state.stocks_ledger.release_intent(executor_id, close_type or "COMPLETED")
        if adoptions is not None:
            await adoptions.finish_if_adopted(executor_id, close_type or "COMPLETED")

    service.create_executor = guarded_create
    service._handle_executor_completion = guarded_complete
    # The scheduler calls this only after its durable reservation has been
    # atomically claimed.  Calling guarded_create here would reserve twice.
    app.state.stocks_raw_create = original_create


async def _checkpoint_paper_executors(app, stop: asyncio.Event) -> None:
    broker = app.state.stocks_paper_broker
    service = app.state.executor_service
    while not stop.is_set():
        for executor_id, executor in list(service._active_executors.items()):
            try:
                metadata = service._executor_metadata.get(executor_id, {})
                state = executor.paper_checkpoint_state() if hasattr(executor, "paper_checkpoint_state") else {}
                await broker.save_checkpoint(
                    executor_id,
                    metadata.get("config", {}),
                    metadata,
                    state,
                    executor.status.name,
                )
            except Exception as exc:
                logger.error("Paper executor checkpoint failed for %s: %s", executor_id, exc, exc_info=True)
                await broker.mark_recovery_required(f"checkpoint_failed:{executor_id}:{exc}")
        try:
            await asyncio.wait_for(stop.wait(), timeout=1)
        except asyncio.TimeoutError:
            pass


async def _restore_paper_executors(app) -> int:
    """Restore active executor objects after the connector has restored its orders."""
    from utils.executor_log_capture import current_executor_id

    service = app.state.executor_service
    broker = app.state.stocks_paper_broker
    restored = 0
    failed = 0
    checkpoints = await broker.active_checkpoints()
    for checkpoint in checkpoints:
        executor_id = str(checkpoint["executor_id"])
        if executor_id in service._active_executors:
            continue
        try:
            config = dict(checkpoint["config"])
            metadata = dict(checkpoint["metadata"])
            state = dict(checkpoint["state"])
            checkpoint_order_ids = {
                str(state[field])
                for field in ("open_order_id", "close_order_id", "take_profit_order_id")
                if state.get(field)
            }
            checkpoint_orders = {
                order_id: await broker.order(order_id)
                for order_id in checkpoint_order_ids
            }
            state = reconcile_checkpoint_terminal_orders(state, checkpoint_orders)
            interface = service._get_trading_interface(metadata.get("account_name", "stocks_managed"))
            executor_class, _config_class, typed_config = service._validate_executor_config(
                config, default_timestamp=interface.current_timestamp
            )
            await service._prepare_market(
                metadata.get("account_name", "stocks_managed"),
                config.get("connector_name"),
                config.get("trading_pair"),
            )
            executor = executor_class(
                strategy=interface,
                config=typed_config,
                update_interval=service.update_interval,
                max_retries=service.max_retries,
            )
            if hasattr(executor, "restore_paper_checkpoint"):
                executor.restore_paper_checkpoint(state)
            if hasattr(executor, "synchronize_managed_remaining"):
                pair = str(config.get("trading_pair", ""))
                symbol = pair.rsplit("-", 1)[0].upper()
                remaining = await app.state.stocks_ledger.managed_total(executor_id, symbol)
                executor.synchronize_managed_remaining(remaining)
            created_at = metadata.get("created_at")
            if isinstance(created_at, str):
                metadata["created_at"] = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            service._active_executors[executor_id] = executor
            service._executor_metadata[executor_id] = metadata
            token = current_executor_id.set(executor_id)
            _start_restored_executor(executor)
            current_executor_id.reset(token)
            restored += 1
        except Exception as exc:
            failed += 1
            logger.error("Paper executor recovery failed for %s: %s", executor_id, exc, exc_info=True)
            await broker.mark_recovery_required(f"executor_recovery_failed:{executor_id}:{exc}")
            for order in await broker.orders(open_only=True):
                if str(order.get("executor_id")) == executor_id:
                    await broker.cancel_order(str(order["client_order_id"]), "CANCELED")
    if checkpoints and failed == 0:
        await broker.clear_executor_recovery_error()
    return restored


@asynccontextmanager
async def stocks_lifespan(runtime_app):
    settings = StocksRuntimeSettings.from_env()
    runtime_app.state.stocks_reconcile_only = settings.reconcile_only
    if settings.scenario_mode:
        from hummingbot.connector.exchange.binance_stocks import binance_stocks_constants as stocks_constants
        stocks_constants.REST_URL = settings.rest_url
        stocks_constants.WS_URL = settings.ws_url
    _ensure_master_account_scaffold()
    secrets_manager = ETHKeyFileSecretManger(password=api_settings.security.config_password)
    if BackendAPISecurity.new_password_required():
        BackendAPISecurity.store_password_verification(secrets_manager)
    if not BackendAPISecurity.login_account("master_account", secrets_manager):
        raise RuntimeError("CONFIG_PASSWORD does not match the isolated Stocks credential volume")
    db_manager = AsyncDatabaseManager(settings.database_url)
    await db_manager.create_tables()
    connector_service = UnifiedConnectorService(secrets_manager=secrets_manager, db_manager=db_manager)
    market_data_service = MarketDataService(connector_service=connector_service, quote_token="USDC")
    connector_service.set_rate_provider(market_data_service)
    trading_service = TradingService(connector_service=connector_service, market_data_service=market_data_service)
    accounts_service = AccountsService(
        db_manager=db_manager,
        connector_service=connector_service,
        market_data_service=market_data_service,
        trading_service=trading_service,
    )
    executor_service = ExecutorService(
        trading_service=trading_service,
        db_manager=db_manager,
        default_account=settings.account_name,
        update_interval=1.0,
        max_retries=3,
    )
    runtime_app.state.db_manager = db_manager
    runtime_app.state.connector_service = connector_service
    runtime_app.state.market_data_service = market_data_service
    runtime_app.state.trading_service = trading_service
    runtime_app.state.accounts_service = accounts_service
    runtime_app.state.executor_service = executor_service
    ledger = client = broker = connector = None
    stop = asyncio.Event()
    tasks = []
    try:
        limits = LedgerLimits(
            max_order_notional=settings.max_order_notional,
            max_managed_exposure=settings.max_managed_exposure,
            daily_loss_limit=settings.daily_loss_limit,
            max_symbol_exposure=settings.max_symbol_exposure,
        )
        paper_mode = settings.mode == "PAPER"
        ledger = PostgresManagedLedger(
            settings.database_url,
            limits,
            settings.order_prefix,
            schema="binance_stocks_paper" if paper_mode else "binance_stocks",
            leader_lock_id=0x48425350415045 if paper_mode else 0x4842534C495645,
        )
        await ledger.initialize()
        await ledger.set_live_authorized(False)
        if paper_mode:
            broker = PostgresPaperBroker(
                ledger,
                initial_usdc=settings.paper_initial_usdc,
                latency_ms=settings.paper_fill_latency_ms,
                market_timeout_seconds=settings.paper_market_timeout_seconds,
                quote_max_age_seconds=settings.paper_quote_max_age_seconds,
                equity_snapshot_seconds=settings.paper_equity_snapshot_seconds,
            )
            await broker.initialize()
            await broker.reconcile_managed_fills()
        credentials = settings.read_credentials()
        client = BinanceStocksReadClient(
            settings.rest_url,
            str(credentials.get("binance_stocks_api_key", "")),
            str(credentials.get("binance_stocks_api_secret", "")),
        )
        await client.start()
        if credentials:
            market_info = await client.exchange_info()
        else:
            paper_symbols = [
                symbol.strip().upper()
                for symbol in os.getenv("BINANCE_STOCKS_PAPER_SYMBOLS", "AAPL,TSLA,SPY,QQQ").split(",")
                if symbol.strip()
            ]
            market_info = {
                "mode": "PAPER_STATIC_CATALOG",
                "symbols": [
                    {"symbol": symbol, "status": "PAPER_ONLY", "fractionalTrading": True}
                    for symbol in paper_symbols
                ],
            }
        runtime_app.state.stocks_settings = settings
        runtime_app.state.stocks_ledger = ledger
        runtime_app.state.stocks_paper_broker = broker
        runtime_app.state.stocks_read_client = client
        runtime_app.state.stocks_market_info = market_info
        runtime_app.state.stocks_activation_ms = int(time.time() * 1000)
        runtime_app.state.stocks_price_symbols = []
        runtime_app.state.stocks_price_errors = {}
        runtime_app.state.stocks_policy = StocksExecutorPolicy(
            ledger, settings.mode, settings.live_authorized and not settings.reconcile_only,
        )
        if not paper_mode:
            live_account = LiveStocksAccount(ledger, client)
            await live_account.initialize()
            runtime_app.state.stocks_live_account = live_account
            runtime_app.state.stocks_adoptions = LiveAdoptions(ledger)
            runtime_app.state.stocks_history = await HistoryReconciler.initialize(
                ledger, activation_ms=runtime_app.state.stocks_activation_ms,
            )
            runtime_app.state.stocks_account_costs = WalletPositionCosts(
                live_account, runtime_app.state.stocks_history, _items(market_info),
            )
            runtime_app.state.stocks_policy.live_account = live_account
            runtime_app.state.stocks_policy.history = runtime_app.state.stocks_history
        direct_symbols = _direct_symbols(market_info)
        default_whitelist = {
            symbol.strip().upper()
            for symbol in os.getenv("BINANCE_STOCKS_DEFAULT_WHITELIST", "AAPL,TSLA,SPY,QQQ").split(",")
            if symbol.strip().upper() in direct_symbols
        }
        if settings.mode == "LIVE":
            default_whitelist.difference_update(LIVE_BUY_ADDITIONS)
            default_whitelist.update(
                eligible_live_buy_additions(_items(market_info), now_ms=time.time_ns() // 1_000_000)
            )
        whitelist_pairs = [f"{symbol}-USDC" for symbol in sorted(default_whitelist)]
        if credentials:
            from hummingbot.connector.exchange.binance_stocks.binance_stocks_exchange import BinanceStocksExchange
            from hummingbot.connector.exchange.binance_stocks.binance_stocks_position_provider import (
                ManagedLedgerEquityPositionProvider,
            )

            original_factory = connector_service._create_trading_connector

            def stocks_connector_factory(account_name, connector_name):
                if account_name == settings.account_name and connector_name == "binance_stocks":
                    options = dict(
                        **credentials,
                        # A non-empty, operator-controlled list is required for
                        # ExchangePyBase to start the public market-state stream.
                        # This subscribes calendar plus only the whitelist's
                        # Quote/status/tradability channels, never all tickers.
                        trading_pairs=whitelist_pairs,
                        position_provider=ManagedLedgerEquityPositionProvider(
                            ledger, source="paper_ledger" if paper_mode else "managed_ledger_non_authoritative",
                        ),
                    )
                    if paper_mode:
                        return BinanceStocksPaperExchange(paper_broker=broker, **options)
                    return BinanceStocksExchange(**options)
                return original_factory(account_name, connector_name)

            connector_service._create_trading_connector = stocks_connector_factory

        if credentials:
            accounts = runtime_app.state.accounts_service
            if settings.account_name not in accounts.list_accounts():
                accounts.add_account(settings.account_name)
            await accounts.add_credentials(settings.account_name, "binance_stocks", credentials)
            connector = await accounts.get_connector_instance(settings.account_name, "binance_stocks")
            if not paper_mode:
                account_authorized = False
                if settings.mode == "LIVE" and settings.live_authorized and settings.disclaimer_confirmed:
                    permissions = await client.api_restrictions()
                    account_authorized = (
                        permissions.get("enableReading") is True
                        and permissions.get("enableSpotAndMarginTrading") is True
                        and permissions.get("ipRestrict") is True
                        and permissions.get("enableWithdrawals") is False
                    )
                    if not account_authorized:
                        logger.warning("Binance Stocks LIVE credential permissions do not pass verification")
                economic_authorized = account_authorized and not settings.reconcile_only
                connector.set_account_authorized(account_authorized)
                connector.set_economic_authorized(economic_authorized)
                connector.set_new_risk_gate(runtime_app.state.stocks_policy.new_risk_ready)
                runtime_app.state.stocks_economic_authorized = economic_authorized
                await ledger.set_live_authorized(economic_authorized)
        runtime_app.state.stocks_connector = connector
        if connector is not None:
            _start_whitelist_order_book_tracker(connector)
        runtime_app.state.stocks_last_market_event_timestamp = 0.0
        await _synchronize_market_state(runtime_app, bootstrap=True)
        await ledger.ensure_whitelist(default_whitelist)
        runtime_app.state.stocks_policy.update_market(direct_symbols, {}, _trading_date(market_info))
        _install_executor_policy(runtime_app)
        runtime_app.state.stocks_async_scheduler = AsyncStocksOrderScheduler(runtime_app)
        if not paper_mode:
            session_orders = runtime_app.state.stocks_session_orders = SessionOrders(runtime_app)
            await session_orders.initialize()
            rounds = runtime_app.state.stocks_session_rounds = SessionRounds(ledger, session_orders)
            await rounds.initialize()
            if settings.mode == "LIVE" and connector is not None:
                connector.set_session_limit_guard(session_orders.final_guard)
        # The upstream service assumes every connector has a bulk ticker endpoint. Binance
        # Stocks only exposes one-symbol Quote, so its generic collector would inspect all
        # ~8k symbols and emit a warning every 30 seconds. _refresh_runtime instead refreshes
        # only the operator whitelist and pushes those mids into this rate provider.
        if paper_mode:
            await _restore_paper_executors(runtime_app)
        # Live recovery uses the Stocks ledger and exchange order identities.
        # Generic startup recovery may cancel or recreate unverified orders.
        if not settings.reconcile_only:
            executor_service.start()
        tasks.append(asyncio.create_task(_refresh_runtime(runtime_app, stop)))
        if not paper_mode and client.api_key:
            tasks.append(asyncio.create_task(runtime_app.state.stocks_account_costs.run(stop)))
        if not settings.reconcile_only:
            tasks.append(asyncio.create_task(runtime_app.state.stocks_async_scheduler.run(stop)))
        if settings.mode == "LIVE":
            tasks.append(asyncio.create_task(session_orders.run(stop)))
            tasks.append(asyncio.create_task(rounds.run(stop)))
        if paper_mode:
            tasks.append(asyncio.create_task(_checkpoint_paper_executors(runtime_app, stop)))
        from stocks_runtime.database_capacity import run as maintain_database
        tasks.append(asyncio.create_task(maintain_database(runtime_app, stop)))
        try:
            yield
        finally:
            stop.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        await executor_service.stop()
        market_data_service.stop()
        await connector_service.stop_all()
        if client is not None:
            await client.close()
        if ledger is not None:
            await ledger.close()
        await db_manager.close()


app = FastAPI(
    title="Binance Stocks Executor Runtime",
    version="1.0.0",
    lifespan=stocks_lifespan,
    redirect_slashes=False,
)
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.include_router(executors_router.router, dependencies=[Depends(auth_user)])
app.include_router(stocks_router)
app.include_router(session_round_router)
app.middleware("http")(require_session_live_confirmation)


@app.middleware("http")
async def restrict_runtime_surface(request: Request, call_next):
    path = request.url.path
    allowed = path.startswith("/stocks/") or path in {"/docs", "/openapi.json", "/redoc"}
    allowed = allowed or path.startswith("/executors") or path == "/"
    if not allowed:
        return JSONResponse(status_code=403, content={"detail": "endpoint disabled in Stocks runtime"})
    if path.startswith("/executors/positions"):
        return JSONResponse(status_code=403, content={"detail": "position hold bypass endpoints are disabled"})
    if path.startswith("/executors/") and request.method not in {"GET"}:
        if not (path == "/executors/" and request.method == "POST") and not (
            path == "/executors/search" and request.method == "POST"
        ):
            return JSONResponse(
                status_code=403,
                content={"detail": "use the ownership-checked /stocks/executors cancel/close endpoints"},
            )
    if request.method == "POST":
        economic = path in {
            "/executors/", "/stocks/executors", "/stocks/order-executors",
            "/stocks/position-executors", "/stocks/adoptions",
        } or (
            path.startswith("/stocks/executors/")
            and path.rsplit("/", 1)[-1] in {"cancel", "close", "reduce"}
        )
        mode = request.app.state.stocks_settings.mode
        expected = request.headers.get("X-Stock-Expected-Mode")
        if economic and expected and expected != mode:
            return JSONResponse(status_code=409, content={"detail": "交易模式已变化，请重新预检"})
        if economic and mode == "LIVE" and (
            not getattr(request.app.state, "stocks_economic_authorized", False) or expected != "LIVE"
        ):
            return JSONResponse(status_code=409, content={"detail": "实盘权限未通过验证或缺少实盘确认"})
        if path.startswith("/stocks/scheduled-executors/") and path.endswith("/cancel") and expected and expected != mode:
            return JSONResponse(status_code=409, content={"detail": "交易模式已变化，请重新预检"})
    return await call_next(request)


# Run before the individual route/mode checks so callers see the maintenance reason.
app.middleware("http")(require_reconciliation_read_only)
