from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal, getcontext
from enum import Enum
from typing import Optional

from core.models.tokens import PoolState

getcontext().prec = 28


class Side(Enum):
    """
    Trade direction.

    - SELL_T0_FOR_T1: Sell token0 for token1 (input is token0, output is token1).
    - SELL_T1_FOR_T0: Sell token1 for token0 (input is token1, output is token0).

    Always interpret `amount_in` in the RAW units of the sold token (token0 or token1).
    """
    SELL_T0_FOR_T1 = "t0_to_t1"
    SELL_T1_FOR_T0 = "t1_to_t0"


@dataclass(frozen=True)
class QuoteResult:
    """
    Pure quote (read-only). No state mutation.
    The `amount_out` is expressed in RAW units of the bought token.
    """
    amount_out: Decimal


@dataclass(frozen=True)
class ApplyResult:
    """
    Executed trade result. Returns the updated pool state plus realized output.
    The `amount_out` is expressed in RAW units of the bought token.
    """
    new_state: PoolState
    amount_out: Decimal


class InvariantModel(ABC):
    """
    Abstract interface for AMM invariant models (CPMM, StableSwap, V3 approximations, etc.).

    Responsibilities:
      - quote_out(amount_in, state, side): theoretical output without mutating state.
      - apply_trade(amount_in, state, side): executes a trade and returns updated state + output.
      - marginal_price_t1_per_t0(state): marginal price (token1 per token0) at current state.
      - fee_rate: LP fee rate as a Decimal fraction (e.g., 0.003 for 30 bps).

    Conventions:
      - All amounts are RAW units (not humanized), consistent with on-chain reserves.
      - Concrete models must define how/where fee is applied (input-side, both-sides, etc.).
      - Rounding behavior (floor/ceil) is model-specific; implement it in subclasses if needed.
    """

    # ---------------- required API ----------------

    @property
    @abstractmethod
    def fee_rate(self) -> Decimal:
        """
        LP fee as a Decimal fraction (e.g., 0.003). NOT bps.
        """
        ...

    @abstractmethod
    def quote_out(self, amount_in: Decimal, state: PoolState, side: Side) -> QuoteResult:
        """
        Compute theoretical output for a given input and direction WITHOUT changing the state.

        :param amount_in: Input amount in RAW units of the sold token (must be > 0).
        :param state:     Current pool reserves.
        :param side:      Trade direction (SELL_T0_FOR_T1 or SELL_T1_FOR_T0).
        :return:          QuoteResult(amount_out) in RAW units of the bought token.
        :raises ValueError: If state or amount is invalid (e.g., zero/negative reserves).
        """
        ...

    @abstractmethod
    def apply_trade(self, amount_in: Decimal, state: PoolState, side: Side) -> ApplyResult:
        """
        Execute a trade and return the updated state plus realized output.

        :param amount_in: Input amount in RAW units of the sold token (must be > 0).
        :param state:     Current pool reserves.
        :param side:      Trade direction.
        :return:          ApplyResult(new_state, amount_out).
        :raises ValueError: If state or amount is invalid (e.g., zero/negative reserves).
        """
        ...

    @abstractmethod
    def marginal_price_t1_per_t0(self, state: PoolState) -> Decimal:
        """
        Marginal price (token1 per token0) at the current state.

        Typical uses:
          - Converting costs denominated in token0 into token1 (e.g., 2b in Algorithm 1).
          - Serving as a mid-price reference for slippage calculations.

        :param state: Current pool reserves.
        :return:      Decimal price = d(token1)/d(token0).
        """
        ...

    # ---------------- convenience methods ----------------

    def min_acceptable_out(
        self,
        amount_in: Decimal,
        state: PoolState,
        side: Side,
        slippage: Decimal,
    ) -> Decimal:
        """
        Compute minimum acceptable output (minOut) under a user slippage tolerance.

        Definition:
          minOut = (1 - s) * quote_out_without_attack

        Notes:
          - `slippage` is clamped into [0, 1].
          - The quote is a clean/theoretical value; concrete execution may round down.

        :param amount_in: Input amount in RAW units.
        :param state:     Current pool state.
        :param side:      Trade direction.
        :param slippage:  User slippage tolerance (Decimal fraction).
        :return:          Minimum acceptable output in RAW units.
        """
        self._validate_amount(amount_in)
        self._validate_state(state)
        s = self._clamp_fraction(slippage)
        quote = self.quote_out(amount_in, state, side).amount_out
        return (Decimal("1") - s) * quote

    # ---------------- validation / utils ----------------

    @staticmethod
    def _validate_state(state: PoolState) -> None:
        """
        Basic sanity check on reserves. Rejects zero/negative reserves as invalid
        for pricing, unless your concrete model explicitly supports it.
        """
        if state.r0 <= 0 or state.r1 <= 0:
            raise ValueError(f"invalid pool state: r0={state.r0}, r1={state.r1}")

    @staticmethod
    def _validate_amount(amount_in: Decimal) -> None:
        """
        Ensure input amount is strictly positive.
        """
        if amount_in <= 0:
            raise ValueError(f"amount_in must be positive: {amount_in}")

    @staticmethod
    def _clamp_fraction(x: Decimal) -> Decimal:
        """
        Clamp a Decimal fraction into [0, 1]. Accepts out-of-range inputs.
        """
        if x < 0:
            return Decimal("0")
        if x > 1:
            return Decimal("1")
        return x
