from __future__ import annotations

import os
import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials


security = HTTPBasic()

_READ_ONLY_POSTS = frozenset({
    "/executors/search",
    "/stocks/adoptions/preview",
    "/stocks/executors/preview",
    "/stocks/order-executors/preview",
    "/stocks/position-executors/preview",
    "/stocks/session-orders/preview",
    "/stocks/session-rounds/preview",
})


async def require_reconciliation_read_only(request: Request, call_next):
    if (
        getattr(request.app.state, "stocks_reconcile_only", False)
        and request.method not in {"GET", "HEAD", "OPTIONS"}
        and not (request.method == "POST" and request.url.path in _READ_ONLY_POSTS)
    ):
        return JSONResponse(status_code=409, content={"detail": "成交账本维护中，暂不提交或撤销委托"})
    return await call_next(request)


async def require_session_live_confirmation(request: Request, call_next):
    """Apply the live-mode confirmation before any ordinary or strategy mutation."""
    parts = request.url.path.strip("/").split("/")
    session = len(parts) >= 2 and parts[0] == "stocks" and parts[1] in {"session-orders", "session-rounds"}
    if session:
        if request.app.state.stocks_settings.mode == "PAPER":
            return JSONResponse(status_code=409, content={"detail":"24 小时首报价意向适用于 LIVE 和 SHADOW"})
        mutation = len(parts) == 2 or (len(parts) == 4 and parts[3] in {"cancel", "stop", "resume", "close"})
        if request.method == "POST" and mutation and (
            request.app.state.stocks_settings.mode != "LIVE"
            or request.headers.getlist("X-Stock-Expected-Mode") != ["LIVE"]
            or not getattr(request.app.state, "stocks_economic_authorized", False)
        ):
            return JSONResponse(status_code=409, content={"detail": "实盘权限未通过验证或缺少实盘确认"})
    return await call_next(request)


def auth_user(credentials: Annotated[HTTPBasicCredentials, Depends(security)]) -> str:
    username = os.getenv("STOCKS_API_USERNAME", "")
    password = os.getenv("STOCKS_API_PASSWORD", "")
    if not username or not password:
        raise HTTPException(status_code=503, detail="dedicated Stocks API authentication is not configured")
    valid = secrets.compare_digest(credentials.username.encode(), username.encode())
    valid = valid and secrets.compare_digest(credentials.password.encode(), password.encode())
    if not valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username
