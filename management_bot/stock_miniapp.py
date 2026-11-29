"""Same-origin HTTP surface behind the operator's HTTPS reverse proxy."""

import base64
import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit

from management_bot.clients import ServiceError, StocksClient
from management_bot.stock_desk import ACTIONS, IDENTIFIER, SYMBOL, order_input, preset_order


ORDER_PAGE_SIZE = 20
ORDER_FEED_KEY = re.compile(r"[a-z]+:[A-Za-z0-9_.-]{1,128}\Z")


def _order_feed_cursor(token, view, round_id):
    if not token:
        return None, None
    try:
        if len(token) > 2048:
            raise ValueError
        saved = json.loads(base64.b64decode(token, altchars=b"-_", validate=True))
        if not isinstance(saved, list) or len(saved) != 4 or saved[:2] != [view, round_id]:
            raise ValueError
        runtime, draft = saved[2:]
        if runtime is not None and (not isinstance(runtime, str) or not 0 < len(runtime) <= 1024):
            raise ValueError
        if draft is not None and (
            not isinstance(draft, list) or len(draft) != 2 or type(draft[0]) is not int
            or not isinstance(draft[1], str) or not ORDER_FEED_KEY.fullmatch(draft[1])
        ):
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError("订单分页无效，请刷新后重新查询") from None
    return runtime, tuple(draft) if draft else None


def _receipt_reference(receipt):
    payload = receipt["payload"]
    if receipt["action"] == "reduce":
        return "reduce-" + receipt["id"]
    return payload.get("target") or payload.get("id")


def verified_admin_fields(raw, token, admin_id, now):
    pairs = parse_qsl(raw, keep_blank_values=True, strict_parsing=True, max_num_fields=32)
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise PermissionError("Telegram 登录无效")
    signature = fields.pop("hash", "")
    check = "\n".join(f"{k}={v}" for k, v in sorted(fields.items()))
    secret = hmac.digest(b"WebAppData", token.encode(), "sha256")
    if not hmac.compare_digest(hmac.new(secret, check.encode(), hashlib.sha256).hexdigest(), signature):
        raise PermissionError("Telegram 身份签名无效")
    if not -10 <= now - int(fields.get("auth_date", "0")) <= 300:
        raise PermissionError("Telegram 登录已过期，请从私聊重新打开")
    user = json.loads(fields.get("user", "{}"))
    if user.get("id") != admin_id:
        raise PermissionError("仅管理员可访问")
    return fields


def verified_admin(raw, token, admin_id, now):
    verified_admin_fields(raw, token, admin_id, now)
    return admin_id


class MiniApp:
    def __init__(self, settings, desk, client_factory=None):
        self.settings = settings
        self.desk = desk
        url = urlsplit(settings.stocks_miniapp_public_url)
        if (
            url.scheme != "https"
            or not url.netloc
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise ValueError("Mini App 需要有效的 HTTPS 地址")
        self.origin = f"https://{url.netloc}"
        self.prefix = url.path.rstrip("/")
        self.client_factory = client_factory or (
            lambda: StocksClient(
                settings.stocks_api_url, settings.stocks_api_username, settings.stocks_api_password
            )
        )
        self.token = settings.read_token()
        self.server = None
        with closing(desk.connect()) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS stock_web_sessions "
                "(digest TEXT PRIMARY KEY, purpose TEXT NOT NULL, owner INTEGER NOT NULL, expires REAL NOT NULL)"
            )

    def issue(self, owner, purpose, ttl):
        raw = secrets.token_urlsafe(32)
        with closing(self.desk.connect()) as db:
            db.execute("DELETE FROM stock_web_sessions WHERE expires<=?", (time.time(),))
            db.execute(
                "INSERT INTO stock_web_sessions VALUES(?,?,?,?)",
                (hashlib.sha256(raw.encode()).hexdigest(), purpose, owner, time.time() + ttl),
            )
        return raw

    def launch(self, owner):
        return (
            self.settings.stocks_miniapp_public_url
            + "/?"
            + urlencode({"launch": self.issue(owner, "launch", 300)})
        )

    def menu_session(self, raw):
        owner = self.settings.admin_user_id
        now = time.time()
        fields = verified_admin_fields(raw, self.token, owner, now)
        query_id = fields.get("query_id", "")
        if not query_id.strip():
            raise PermissionError("请从管理 Bot 私聊菜单重新打开交易台")
        if fields.get("chat_type", "private") not in {"private", "sender"}:
            raise PermissionError("交易台只允许从私聊打开")
        if "chat" in fields:
            chat = json.loads(fields["chat"])
            if not isinstance(chat, dict) or chat.get("type") != "private" or chat.get("id") != owner:
                raise PermissionError("交易台只允许从管理员私聊打开")
        claim = hashlib.sha256(b"telegram-menu-query\0" + query_id.encode()).hexdigest()
        session = secrets.token_urlsafe(32)
        digest = hashlib.sha256(session.encode()).hexdigest()
        expires = now + 900
        with closing(self.desk.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM stock_web_sessions WHERE expires<=?", (now,))
            claimed = db.execute(
                "INSERT INTO stock_web_sessions VALUES(?,?,?,?) ON CONFLICT(digest) DO NOTHING",
                (claim, "menu_query", owner, expires),
            ).rowcount
            if claimed != 1:
                raise PermissionError("本次菜单登录已使用，请关闭后从私聊菜单重新打开")
            db.execute("INSERT INTO stock_web_sessions VALUES(?,?,?,?)", (digest, "session", owner, expires))
        return session

    def consume(self, raw, purpose):
        digest = hashlib.sha256(raw.encode()).hexdigest()
        with closing(self.desk.connect()) as db:
            if purpose == "launch":
                sql = "DELETE FROM stock_web_sessions WHERE digest=? AND purpose=? AND expires>? RETURNING owner"
            else:
                sql = "SELECT owner FROM stock_web_sessions WHERE digest=? AND purpose=? AND expires>?"
            row = db.execute(sql, (digest, purpose, time.time())).fetchone()
        if not row or row["owner"] != self.settings.admin_user_id:
            raise PermissionError("会话已过期，请从管理 Bot 私聊重新打开")
        return row["owner"]

    def _read_order_feed(self, client, owner, query):
        view = query.get("view", ["all"])[0]
        round_id = query.get("round_id", [None])[0]
        if view not in {"all", "pending", "filled"} or (
            round_id and (len(round_id) < 8 or not IDENTIFIER.fullmatch(round_id))
        ):
            raise ValueError("订单筛选无效")
        runtime_cursor, draft_cursor = _order_feed_cursor(query.get("cursor", [None])[0], view, round_id)
        receipts = self.desk.order_feed_receipts(owner, view=view) if not round_id and view != "filled" else []
        references = {_receipt_reference(receipt) for receipt in receipts}
        params = {"view": view}
        if runtime_cursor:
            params["cursor"] = runtime_cursor
        if round_id:
            params["round_id"] = round_id
        ids = sorted(ref for ref in references if isinstance(ref, str) and IDENTIFIER.fullmatch(ref))
        if ids:
            params["intent_ids"] = ",".join(ids)
        result = client.desk_read("order-feed", **params)
        matched = set(result.get("matched_intent_ids", []))
        entries = [((row["sort_at_ms"], row["key"]), False, row) for row in result["items"]]
        for receipt in receipts:
            if receipt["mode"] != result["runtime_mode"]:
                continue
            if receipt["state"] != "READY" and _receipt_reference(receipt) in matched:
                continue
            point = (int(receipt["created"] * 1000), "draft:" + receipt["id"])
            if draft_cursor is not None and point >= draft_cursor:
                continue
            if receipt["state"] in {"QUEUED", "ACCEPTED", "PARTIAL"}:
                receipt["state"] = "UNKNOWN"
            entries.append((point, True, {**receipt, "order_feed_at_ms": point[0], "order_feed_key": point[1]}))
        entries.sort(key=lambda entry: entry[0], reverse=True)
        items, drafts = [], []
        for point, is_draft, row in entries[:ORDER_PAGE_SIZE]:
            if is_draft:
                drafts.append(row)
                draft_cursor = point
            else:
                items.append(row)
                runtime_cursor = row["cursor"]
        next_cursor = None
        if len(entries) > ORDER_PAGE_SIZE or result.get("next_cursor"):
            state = [view, round_id, runtime_cursor, draft_cursor]
            next_cursor = base64.urlsafe_b64encode(json.dumps(state, separators=(",", ":")).encode()).decode()
        return {
            "items": items, "drafts": drafts, "next_cursor": next_cursor,
            "runtime_mode": result["runtime_mode"], "warnings": result.get("warnings", []),
        }

    def read(self, client, owner, route, query):
        if route == "status":
            health = client.health()
            return {
                **health,
                "telegram_live_enabled": self.settings.stocks_live_trading_enabled,
            }
        if route == "intents":
            return self.desk.recent(owner)
        if route.startswith("intents/"):
            return self.desk.reconcile(client, owner, route.split("/", 1)[1])
        if route == "order-feed":
            return self._read_order_feed(client, owner, query)
        if route.startswith("order-feed/"):
            key = route.split("/", 1)[1]
            if not ORDER_FEED_KEY.fullmatch(key):
                raise ValueError("订单编号无效")
            return client.order_feed_detail(key)
        if route in {"positions", "managed", "whitelist", "limits", "executors", "scheduled"}:
            return getattr(
                client,
                {
                    "positions": "account_positions",
                    "managed": "positions",
                    "whitelist": "whitelist",
                    "limits": "limits",
                    "executors": "executors",
                    "scheduled": "scheduled",
                }[route],
            )()
        if route == "performance":
            return client.performance(query.get("window", ["24h"])[0])
        if route == "portfolio":
            return client.desk_read(route, window=query.get("window", ["24h"])[0])
        if route == "rounds":
            value = client.desk_read("session-rounds", **{
                key: query[key][0] for key in ("state", "cursor", "limit") if query.get(key)
            })
            return {**value, "items": value.get("items", value.get("rows", []))}
        if route.startswith("rounds/"):
            return client.session_rule("session_round", "get", route.split("/", 1)[1])
        if route == "session-orders":
            return client.desk_read(route)
        if route == "round-preview":
            fields = {key: values[0] for key, values in query.items() if values}
            terms = order_input(client, "session_round", fields)
            terms["id"] = secrets.token_urlsafe(12)
            return client.session_rule("session_round", "preview", terms)
        symbol = str(query.get("symbol", [""])[0]).upper()
        if symbol and not SYMBOL.fullmatch(symbol):
            raise ValueError("股票代码无效")
        if route in {"open", "orders", "trades"}:
            return client.history(route, symbol)
        if route == "quote" and symbol:
            return {"quote": client.quote(symbol), "market": client.market_status(symbol)}
        if route == "ticket" and symbol:
            return client.desk_read(route, symbol=symbol, **{
                key: query[key][0] for key in ("session", "kind", "side", "offset") if query.get(key)
            })
        raise LookupError()

    def __call__(self, environ, respond):
        headers = [
            ("Cache-Control", "no-store"),
            ("X-Content-Type-Options", "nosniff"),
            ("Referrer-Policy", "no-referrer"),
            (
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self' https://telegram.org; "
                "connect-src 'self'; style-src 'self'; img-src 'self' data:; "
                "frame-src https://www.tradingview-widget.com/embed-widget/technical-analysis/; "
                "object-src 'none'; base-uri 'none'; form-action 'none'",
            ),
        ]
        method, path = environ["REQUEST_METHOD"], environ["PATH_INFO"]
        status, content_type = "200 OK", "application/json; charset=utf-8"
        try:
            if method == "GET" and self.prefix and path == self.prefix:
                respond("308 Permanent Redirect", headers + [("Location", self.prefix + "/")])
                return [b""]
            if self.prefix and path != self.prefix and not path.startswith(self.prefix + "/"):
                raise LookupError()
            path = path[len(self.prefix) :].lstrip("/")
            if method == "GET" and path in {
                "", "index.html", "desk.js", "desk.css", "stock-desk-icon.png",
            }:
                name = path or "index.html"
                body = (Path(__file__).with_name("stock_web") / name).read_bytes()
                content_type = {"html": "text/html", "js": "application/javascript", "css": "text/css", "png": "image/png"}[
                    name.rsplit(".", 1)[1]
                ]
                if name != "stock-desk-icon.png":
                    content_type += "; charset=utf-8"
                respond(status, headers + [("Content-Type", content_type)])
                return [body]
            if not path.startswith("api/"):
                raise LookupError()
            route = path[4:]
            data = {}
            if method == "POST":
                if environ.get("HTTP_ORIGIN") != self.origin:
                    raise PermissionError("请求来源无效")
                length = int(environ.get("CONTENT_LENGTH") or 0)
                if (
                    not 0 < length <= 16384
                    or environ.get("CONTENT_TYPE", "").split(";")[0] != "application/json"
                ):
                    raise ValueError("请求格式无效")
                data = json.loads(environ["wsgi.input"].read(length))
                if not isinstance(data, dict):
                    raise ValueError("请求格式无效")
            if route == "login" and method == "POST" and "entry" in data:
                if data["entry"] != "menu" or set(data) != {"entry", "initData"}:
                    raise PermissionError("菜单入口无效，请从管理员私聊重新打开")
                value = {"session": self.menu_session(data["initData"])}
            elif route == "login" and method == "POST":
                owner = verified_admin(
                    data.get("initData", ""), self.token, self.settings.admin_user_id, time.time()
                )
                self.consume(data.get("launch", ""), "launch")
                value = {"session": self.issue(owner, "session", 900)}
            else:
                scheme, _, raw = environ.get("HTTP_AUTHORIZATION", "").partition(" ")
                if scheme != "Bearer":
                    raise PermissionError("请从 Telegram 私聊登录")
                owner = self.consume(raw, "session")
                client = self.client_factory()
                try:
                    if method == "GET":
                        value = self.read(client, owner, route, parse_qs(environ.get("QUERY_STRING", "")))
                    elif method == "POST" and route == "preview":
                        action = data.get("action")
                        if (action not in ACTIONS and action != "desk_order") or data.get("mode") not in {"LIVE", "SHADOW"}:
                            raise ValueError("请刷新后重新选择操作")
                        presentation = None
                        if action == "desk_order":
                            action, payload, ticket, option = preset_order(client, data)
                            presentation = {"ticket": {k: v for k, v in ticket.items() if k != "options"}, "option": option}
                        else:
                            payload = order_input(client, action, data)
                        value = self.desk.prepare(client, owner, action, payload, mode=data["mode"], presentation=presentation)
                    elif method == "POST" and route == "confirm" and set(data) == {"id"}:
                        value = self.desk.confirm(client, self.settings, owner, data["id"])
                    else:
                        raise LookupError()
                finally:
                    if isinstance(client, StocksClient):
                        client.session.close()
        except PermissionError as exc:
            status, value = "403 Forbidden", {"error": str(exc)}
        except LookupError:
            status, value = "404 Not Found", {"error": "资料不存在"}
        except (TypeError, ValueError, AttributeError) as exc:
            status, value = "400 Bad Request", {"error": str(exc)[:240]}
        except ServiceError as exc:
            status, value = "503 Service Unavailable", {"error": str(exc)[:300]}
        except Exception:
            status, value = "500 Internal Server Error", {"error": "服务暂不可用，请按原编号核对"}
        respond(status, headers + [("Content-Type", content_type)])
        return [json.dumps(value, ensure_ascii=False, allow_nan=False).encode()]

    def start(self):
        from waitress import create_server

        self.server = create_server(
            self,
            host=self.settings.stocks_miniapp_bind,
            port=self.settings.stocks_miniapp_port,
            max_request_body_size=16384,
            threads=4,
            expose_tracebacks=False,
        )
        threading.Thread(target=self.server.run, name="stock-miniapp", daemon=True).start()

    def close(self):
        if self.server:
            self.server.close()
