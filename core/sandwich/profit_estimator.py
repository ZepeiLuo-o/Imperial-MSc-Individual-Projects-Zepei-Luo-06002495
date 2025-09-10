from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal, getcontext
from typing import Optional

from core.invariants.base import InvariantModel, Side
from core.models.tokens import PoolState

getcontext().prec = 28


@dataclass(frozen=True)
class ProfitResult:
    """
    Result of searching for the optimal sandwich profit.

    All amounts are denominated in the *victim's input-side token* (Token_in).

    Fields:
      - net_profit        : Attacker net profit (Token_in units).
                            Defined as: tokens_back_from_A2 - a_in - 2b_T0
      - a_opt             : Attacker's optimal front-run input (Token_in units).
      - victim_succeeds   : Whether victim still succeeds (>= minOut) at a_opt.
      - attacked_victim_out: Victim's actual output under the attack (Token_out units).
      - a_max_success     : Maximum attacker input that still allows victim success.
    """
    net_profit: Decimal
    a_opt: Decimal
    victim_succeeds: bool
    attacked_victim_out: Decimal
    a_max_success: Decimal


class SandwichProfitEstimator:
    """
    Sandwich profit estimator, generic across AMM models.

    Workflow:
      1. Given AMM model, pool state, victim input, slippage tolerance,
         and attacker's fixed costs (2b).
      2. Search for attacker front-run size a ∈ [0, a_max_success] that maximizes profit.
      3. Return best profit, attacker size, and victim outcome.
    """

    def __init__(self, amm: InvariantModel):
        self.amm = amm

    # ---------- public entrypoint ----------

    def best_front_run_size(
        self,
        state: PoolState,
        victim_amount_in: Decimal,
        side: Side,
        slippage_user: Decimal,
        two_b_in_token_in: Decimal,   # Attacker's fixed cost, in victim input token units
        coarse_steps: int = 400,
        refine_steps: int = 60,
        eps_profit_nonpos: Decimal = Decimal("0")
    ) -> ProfitResult:
        """
        Search over [0, a_max_success] for the attacker input a that maximizes net profit.

        Notes:
          - Only considers attacks where victim still succeeds (>= minOut).
          - If a_max_success ≈ 0 or max profit ≤ 0, we treat as "not exploitable".
          - two_b_in_token_in must be expressed in victim input token units.

        Strategy:
          1) Compute baseline victim quote and minOut.
          2) Find a_max_success via exponential expansion + binary search.
          3) Coarse grid search over [0, a_max].
          4) Local refinement via ternary search around the best point.
          5) Re-simulate optimal a to record victim outcome.

        :returns: ProfitResult with profit, optimal attacker input, and victim outcome.
        """
        # ---- step 0: basic guard ----
        if victim_amount_in <= 0:
            return ProfitResult(
                net_profit=Decimal("0"),
                a_opt=Decimal("0"),
                victim_succeeds=False,
                attacked_victim_out=Decimal("0"),
                a_max_success=Decimal("0"),
            )

        # ---- step 1: baseline victim output and minOut ----
        q0 = self.amm.quote_out(victim_amount_in, state, side).amount_out
        if q0 <= 0:
            return ProfitResult(
                net_profit=Decimal("0"),
                a_opt=Decimal("0"),
                victim_succeeds=False,
                attacked_victim_out=Decimal("0"),
                a_max_success=Decimal("0"),
            )
        min_out = (Decimal("1") - self._clip01(slippage_user)) * q0

        # ---- step 2: find max attacker input that keeps victim >= minOut ----
        a_max = self._upper_bound_attacker_size(state, victim_amount_in, side, min_out)

        if a_max <= Decimal("1e-18"):
            # essentially no exploitable range
            return ProfitResult(
                net_profit=Decimal("0"),
                a_opt=Decimal("0"),
                victim_succeeds=True,
                attacked_victim_out=q0,
                a_max_success=a_max,
            )

        # ---- step 3: coarse grid scan ----
        best_a, best_profit, best_v_out = Decimal("0"), Decimal("-1e50"), q0

        step = a_max / Decimal(max(2, coarse_steps))
        cur = Decimal("0")

        def profit_of(a_in: Decimal) -> Decimal:
            if a_in <= 0:
                return Decimal("0")
            return self._simulate_profit_once(
                state, victim_amount_in, side, min_out, a_in, two_b_in_token_in
            )

        for _ in range(coarse_steps + 1):
            p = profit_of(cur)
            if p > best_profit:
                best_profit, best_a = p, cur
            cur += step
            if cur > a_max:
                cur = a_max

        # ---- step 4: ternary refinement around coarse best ----
        left = max(Decimal("0"), best_a - step)
        right = min(a_max, best_a + step)
        for _ in range(refine_steps):
            if right - left < Decimal("1e-18"):
                break
            m1 = left + (right - left) / 3
            m2 = right - (right - left) / 3
            p1 = profit_of(m1)
            p2 = profit_of(m2)
            if p1 > p2:
                right = m2
                if p1 > best_profit:
                    best_profit, best_a = p1, m1
            else:
                left = m1
                if p2 > best_profit:
                    best_profit, best_a = p2, m2

        # ---- step 5: re-simulate best_a to record victim outcome ----
        victim_succ, attacked_out = self._victim_succeeds_and_out(
            state, victim_amount_in, side, min_out, best_a
        )

        # ---- step 6: treat tiny positive profits as zero (stability) ----
        if best_profit > 0 and best_profit <= eps_profit_nonpos:
            best_profit = Decimal("0")

        return ProfitResult(
            net_profit=best_profit,
            a_opt=best_a,
            victim_succeeds=victim_succ,
            attacked_victim_out=attacked_out if victim_succ else Decimal("0"),
            a_max_success=a_max,
        )

    # ---------- internal helpers ----------

    def _upper_bound_attacker_size(
        self,
        state: PoolState,
        victim_amount_in: Decimal,
        side: Side,
        min_out: Decimal
    ) -> Decimal:
        """
        Find the largest attacker input such that victim still succeeds (>= minOut).

        Method: exponential expansion + binary search.
        - Expand hi until victim fails or reserve scale is reached.
        - Then binary search between lo/hi.
        """
        lo = Decimal("0")
        hi = victim_amount_in  # initial guess ~ victim size

        # exponential expansion
        for _ in range(64):
            succ, _ = self._victim_succeeds_and_out(state, victim_amount_in, side, min_out, hi)
            if not succ:
                break
            hi *= 2
            if hi > max(state.r0, state.r1):
                break

        # binary search
        for _ in range(100):
            if hi - lo < Decimal("1e-18"):
                break
            mid = (lo + hi) / 2
            succ, _ = self._victim_succeeds_and_out(state, victim_amount_in, side, min_out, mid)
            if succ:
                lo = mid
            else:
                hi = mid
        return lo

    def _victim_succeeds_and_out(
        self,
        state: PoolState,
        victim_amount_in: Decimal,
        side: Side,
        min_out: Decimal,
        a_in: Decimal
    ) -> tuple[bool, Decimal]:
        """
        Simulate one sandwich prefix: attacker A1 then victim.
        If a_in <= 0, skip A1 and quote the victim directly on the original state.
        Return:
          - victim success (>= minOut)
          - victim actual output (Token_out units)
        """
        if a_in <= 0:
            y0 = self.amm.quote_out(victim_amount_in, state, side).amount_out
            return(y0 >= min_out, y0)

        res_a1 = self.amm.apply_trade(a_in, state, side)
        state1, _y_a = res_a1.new_state, res_a1.amount_out

        res_v = self.amm.apply_trade(victim_amount_in, state1, side)
        _, y_v = res_v.new_state, res_v.amount_out

        return (y_v >= min_out, y_v)

    def _simulate_profit_once(
        self,
        state: PoolState,
        victim_amount_in: Decimal,
        side: Side,
        min_out: Decimal,
        a_in: Decimal,
        two_b_in_token_in: Decimal
    ) -> Decimal:
        """
        Simulate one complete sandwich: A1 → Victim → A2.

        Net profit (Token_in units) =
            amount_back_from_A2 - a_in - two_b_in_token_in

        Returns -1e30 if victim would fail (exclude infeasible attacks).

        If a_in <= 0, return 0 (no attack, no 2b cost), and *do not* call apply_trade(0).
        """
        if a_in <= 0:
            return Decimal("0")

        # A1
        res_a1 = self.amm.apply_trade(a_in, state, side)
        state1, y_a = res_a1.new_state, res_a1.amount_out

        # Victim
        res_v = self.amm.apply_trade(victim_amount_in, state1, side)
        state2, y_v = res_v.new_state, res_v.amount_out

        if y_v < min_out:
            return Decimal("-1e30")  # infeasible attack

        # A2: dump y_a back in opposite direction
        side_back = Side.SELL_T1_FOR_T0 if side == Side.SELL_T0_FOR_T1 else Side.SELL_T0_FOR_T1
        res_a2 = self.amm.apply_trade(y_a, state2, side_back)
        x_back = res_a2.amount_out  # back into Token_in

        net = x_back - a_in - two_b_in_token_in
        return net

    @staticmethod
    def _clip01(s: Decimal) -> Decimal:
        """Clamp a fraction into [0,1]."""
        if s <= 0:
            return Decimal("0")
        if s >= 1:
            return Decimal("1")
        return s
