import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from stocks_runtime.auth import require_reconciliation_read_only
from stocks_runtime.settings import StocksRuntimeSettings


@pytest.mark.parametrize("method,path,allowed", [
    ("GET", "/stocks/session-orders/original", True),
    ("POST", "/stocks/session-orders/preview", True),
    ("POST", "/stocks/session-orders", False),
    ("POST", "/stocks/session-orders/original/cancel", False),
    ("POST", "/stocks/session-rounds/original/close", False),
    ("POST", "/stocks/scheduled-executors/original/refresh", False),
    ("POST", "/stocks/scheduled-executors/original/cancel", False),
    ("POST", "/executors/", False),
    ("DELETE", "/stocks/whitelist/ANT", False),
])
def test_reconciliation_maintenance_blocks_mutations(method, path, allowed):
    app = FastAPI()
    app.state.stocks_reconcile_only = True
    app.middleware("http")(require_reconciliation_read_only)
    called = []

    @app.api_route("/{path:path}", methods=[method])
    async def endpoint(path: str):
        called.append(path)
        return {"ok": True}

    with TestClient(app) as client:
        assert client.request(method, path).status_code == (200 if allowed else 409)
        assert bool(called) == allowed
        app.state.stocks_reconcile_only = False
        assert client.request(method, path).status_code == 200


def test_reconciliation_maintenance_requires_a_valid_live_setting(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/isolated_stocks")
    monkeypatch.setenv("STOCKS_API_USERNAME", "isolated-stocks")
    monkeypatch.setenv("STOCKS_API_PASSWORD", "test-only")
    monkeypatch.setenv("BINANCE_STOCKS_RUNTIME_MODE", "LIVE")
    monkeypatch.setenv("BINANCE_STOCKS_LIVE_AUTHORIZED", "true")
    monkeypatch.setenv("BINANCE_STOCKS_RECONCILE_ONLY", "true")
    assert StocksRuntimeSettings.from_env().reconcile_only
    monkeypatch.setenv("BINANCE_STOCKS_RECONCILE_ONLY", "typo")
    with pytest.raises(ValueError, match="BINANCE_STOCKS_RECONCILE_ONLY"):
        StocksRuntimeSettings.from_env()
    monkeypatch.setenv("BINANCE_STOCKS_RECONCILE_ONLY", "false")
    assert not StocksRuntimeSettings.from_env().reconcile_only
