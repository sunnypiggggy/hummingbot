from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal


class SessionPreDispatchBlocked(RuntimeError):
    """This particular registered order was blocked before it could reach transport."""

    def __init__(self, client_order_id: str, reason: str):
        super().__init__(reason)
        self.client_order_id = client_order_id
        self.reason = reason


@dataclass
class SessionLimitDispatch:
    executor_id: str
    client_order_id: str
    market: dict
    side: str
    quantity: Decimal
    price: Decimal
    signing_passed: bool = False


# asyncio copies the submitting executor context to the connector's order task.
# The live ledger persists the role and checkpoint before sending the order.
position_order_context = ContextVar("binance_stocks_position_order", default=None)

# An explicitly approved 24H intent is bound to exactly one stable order ID.
# Normal Executor orders cannot opt in through kwargs or the connector config.
session_limit_context = ContextVar("binance_stocks_session_limit", default=None)
