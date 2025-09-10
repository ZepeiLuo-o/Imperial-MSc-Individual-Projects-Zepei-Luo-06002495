from __future__ import annotations
from decimal import Decimal, getcontext

from core.invariants.base import InvariantModel, Side, QuoteResult, ApplyResult
from core.models.tokens import PoolState

# Keep numeric precision aligned across the project.
getcontext().prec = 28


class CPMM(InvariantModel):
    """
    Constant-Product Market Maker (Uniswap V2-style).

    Invariant (conceptual): k = x * y
    Fee model            : Input-side fee (classic v2)
      effective_in = (1 - f) * dx   where f is the LP fee fraction (e.g., 0.003)

    Formulas:
      SELL_T0_FOR_T1:
        dy = y * effective_in / (x + effective_in)
      SELL_T1_FOR_T0 (symmetric):
        dx_out = x * effective_in / (y + effective_in)

    Notes:
      - All amounts are RAW units (not humanized).
      - State transitions:
          * SELL_T0_FOR_T1: x' = x + dx,  y' = y - dy
          * SELL_T1_FOR_T0: x' = x - dx', y' = y + dy_in
        where dx' (output in token0) and dy' (output in token1) are the realized outputs.
      - With input-side fees, x*y is non-decreasing after trades (fees make k grow).
    """

    def __init__(self, fee_rate: Decimal):
        """
        :param fee_rate: Decimal fraction in [0, 1), e.g., Decimal('0.003') for 30 bps.
        """
        if fee_rate < 0 or fee_rate >= 1:
            raise ValueError(f"fee_rate must be in [0,1): {fee_rate}")
        self._fee_rate = fee_rate
        self._kappa = Decimal("1") - fee_rate  # 1 - f

    # ------------ InvariantModel interface ------------

    @property
    def fee_rate(self) -> Decimal:
        """LP fee as a Decimal fraction (not bps)."""
        return self._fee_rate

    def quote_out(self, amount_in: Decimal, state: PoolState, side: Side) -> QuoteResult:
        """
        Theoretical output for a given input and direction, without mutating state.

        SELL_T0_FOR_T1:
          eff_in = (1 - f) * dx
          dy     = y * eff_in / (x + eff_in)

        SELL_T1_FOR_T0:
          eff_in = (1 - f) * dy_in
          dx_out = x * eff_in / (y + eff_in)

        :param amount_in: Input (RAW units of the sold token). Must be > 0.
        :param state:     Current reserves (x=r0, y=r1).
        :param side:      Trade direction.
        :return:          QuoteResult(amount_out) in RAW units of the bought token.
        """
        self._validate_state(state)
        self._validate_amount(amount_in)

        x, y = state.r0, state.r1
        kappa = self._kappa

        if side == Side.SELL_T0_FOR_T1:
            eff_in = kappa * amount_in
            denom = x + eff_in
            # denom > 0 under normal conditions; safety guard for degenerate inputs
            if denom <= 0:
                return QuoteResult(amount_out=Decimal("0"))
            dy = y * eff_in / denom
            return QuoteResult(amount_out=dy)

        elif side == Side.SELL_T1_FOR_T0:
            eff_in = kappa * amount_in
            denom = y + eff_in
            if denom <= 0:
                return QuoteResult(amount_out=Decimal("0"))
            dx_out = x * eff_in / denom
            return QuoteResult(amount_out=dx_out)

        else:
            raise ValueError(f"unknown side: {side}")

    def apply_trade(self, amount_in: Decimal, state: PoolState, side: Side) -> ApplyResult:
        """
        Execute a trade and return updated state + realized output, using the same
        pricing as `quote_out`.

        State transitions:
          - SELL_T0_FOR_T1: x' = x + dx,  y' = y - dy
          - SELL_T1_FOR_T0: x' = x - dx', y' = y + dy_in

        :param amount_in: Input (RAW units of sold token). Must be > 0.
        :param state:     Current reserves.
        :param side:      Trade direction.
        :return:          ApplyResult(new_state, amount_out).
        :raises ArithmeticError: If result would produce non-positive reserves.
        """
        self._validate_state(state)
        self._validate_amount(amount_in)

        q = self.quote_out(amount_in, state, side)
        out_amt = q.amount_out

        if out_amt <= 0:
            # No change; explicit 0 output keeps caller logic simple.
            return ApplyResult(new_state=state, amount_out=Decimal("0"))

        if side == Side.SELL_T0_FOR_T1:
            new_state = PoolState(r0=state.r0 + amount_in, r1=state.r1 - out_amt)
        else:  # SELL_T1_FOR_T0
            new_state = PoolState(r0=state.r0 - out_amt, r1=state.r1 + amount_in)

        # Guard against negative/zero reserves due to extreme inputs or numeric edge cases.
        if new_state.r0 <= 0 or new_state.r1 <= 0:
            raise ArithmeticError(f"apply_trade leads to non-positive reserve: {new_state}")

        return ApplyResult(new_state=new_state, amount_out=out_amt)

    def marginal_price_t1_per_t0(self, state: PoolState) -> Decimal:
        """
        Marginal price (token1 per token0). For CPMM:
          - Without fee, dY/dX @ dx->0 is y/x.
          - With input-side fee, the instantaneous slope includes (1 - f).
        Engineering convention:
          - Use y/x for value conversion and mid-price contexts. It is intuitive and
            matches common practice; fee impact is typically handled separately.

        :return: Decimal price = y/x; returns 0 if x == 0 (though validated upstream).
        """
        self._validate_state(state)
        if state.r0 == 0:
            return Decimal("0")
        return state.r1 / state.r0

    # ------------ optional utilities (diagnostics/calibration) ------------

    def invariant_k(self, state: PoolState) -> Decimal:
        """
        Return k = x * y. For CPMM with fees, k is non-decreasing across trades.
        Useful for diagnostics and plots, not for strict equality checks.
        """
        self._validate_state(state)
        return state.r0 * state.r1

    def solve_input_for_target_out(self, target_out: Decimal, state: PoolState, side: Side) -> Decimal:
        """
        Invert the quote: given a desired output (RAW), solve the required input (RAW).

        Analytic derivation (SELL_T0_FOR_T1):
          dy = y * kappa*dx / (x + kappa*dx)
          => dx = (dy * x) / (kappa * (y - dy))

        Symmetric for SELL_T1_FOR_T0:
          dx_out = x * kappa*dy_in / (y + kappa*dy_in)
          => dy_in = (dx_out * y) / (kappa * (x - dx_out))

        Caveats:
          - This ignores rounding-to-integer-wei; use bisection if you need
            exact on-chain behavior with integer constraints.
          - Guard against draining reserves (target_out must be < corresponding reserve).

        :raises ValueError: If target_out is non-positive or too large to be feasible.
        """
        self._validate_state(state)
        if target_out <= 0:
            raise ValueError(f"target_out must be positive: {target_out}")

        x, y = state.r0, state.r1
        kappa = self._kappa

        if side == Side.SELL_T0_FOR_T1:
            if target_out >= y:
                raise ValueError("target_out too large for CPMM (would drain token1 reserve)")
            denom = kappa * (y - target_out)
            return target_out * x / denom

        elif side == Side.SELL_T1_FOR_T0:
            if target_out >= x:
                raise ValueError("target_out too large for CPMM (would drain token0 reserve)")
            denom = kappa * (x - target_out)
            return target_out * y / denom

        else:
            raise ValueError(f"unknown side: {side}")
