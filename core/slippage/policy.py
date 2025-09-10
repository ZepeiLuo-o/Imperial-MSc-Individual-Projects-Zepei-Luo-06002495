from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal, getcontext
from typing import Optional

from core.slippage.history_fit import InterBlockSlippageModel

getcontext().prec = 28


@dataclass
class SlippagePolicy:
    """
    Turn historical inter-block stats and cost trade-offs into three slippage levels:
      - s_a : Attacker-cost bound (upper bound that makes optimal sandwich unprofitable)
      - s_r : Rejection/risk bound (balances re-submit cost vs. price concession)
      - s*  : Final user slippage after combining s_a and s_r and applying a hard cap

    Parameters
    ----------
    alpha_pool : Decimal
        Safety margin multiplier for s_a (pool-specific). Typical:
          * volatile/non-stable pairs ~ 1.0
          * stablecoin pools < 1.0 (stricter)
    gamma : Decimal
        Volatility amplifier used to scale s_r by (1 + gamma * beta), where
        beta = std of absolute inter-block returns from `InterBlockSlippageModel`.
    s_cap : Optional[Decimal]
        Hard cap for the final slippage s*; prevents degenerate “accept any price”.
    l, m : Decimal
        Failure-cost weights. Defaults l=0.25, m=0.125.
        They capture (i) partial gas spent on reverted tx and (ii) max base-fee jump.
    """
    alpha_pool: Decimal = Decimal("1.0")
    gamma: Decimal = Decimal("0.0")
    s_cap: Optional[Decimal] = Decimal("0.20")   # Hard cap for s*
    # Failure-cost weights (paper commonly uses l=0.25, m=0.125)
    l: Decimal = Decimal("0.25")
    m: Decimal = Decimal("0.125")

    # ---------- s_a / s_r / s* ----------

    def compute_sa(self, two_b_y: Decimal, expected_out_y: Decimal) -> Decimal:
        """
        Compute attacker-cost bound s_a.

        Definition
        ----------
        s_a = alpha_pool * (2b_Y / δy)

        where:
          - 2b_Y : fixed attacker two-leg cost (gas/base-fee, etc.) *denominated in output token Y*
          - δy   : victim's expected output without attack (same units as 2b_Y)
          - alpha_pool : pool-specific safety margin

        Returns
        -------
        Decimal in [0,1] after clamping.
        """
        if expected_out_y <= 0:
            # If we cannot form a meaningful expected output, fall back to a safe upper bound.
            return Decimal("1")
        s = self.alpha_pool * (two_b_y / expected_out_y)
        return self._clip01(s)


    def compute_sr(
        self,
        hist: InterBlockSlippageModel,
        expected_out_y: Decimal,
        two_b_y: Decimal,
        ternary_steps: int = 60,
        tail_cost_mode: str = "excess" # used in this work
    ) -> Decimal:
        """
        Compute the rejection/risk bound s_r by solving (approximately) the fixed point
        of the equation s ≈ RiskCost(s) over s ∈ [0, 1], then inflate by volatility:
            s_r := s_fixed_point * (1 + gamma * beta).

        RiskCost(s)
        -----------
        RiskCost(s) = [ p(s) / (1 - p(s)) ] * [ ((l + m) * b_Y) / δy + e_fail(s) ]

          where:
            - p(s)          : empirical failure probability P(r > s) from history_fit
            - (l + m) * b_Y : expected re-submit cost in output token Y
                               (paper's constants: l=0.25, m=0.125; b_Y already in Y)
            - δy            : expected victim output in Y (baseline, no attack)
            - e_fail(s)     : tail cost term under failure, selectable via `tail_cost_mode`:

                tail_cost_mode == "total":
                    e_fail(s) = E[r | r > s]
                    (paper-consistent; recommended if you want to reproduce Algorithm 1)

                tail_cost_mode != "total":
                    e_fail(s) = E[r - s | r > s]
                    (a more aggressive/optimistic variant that only counts the excess over s;
                     this usually yields a smaller RiskCost and thus a smaller s_r)

        Search Strategy
        ---------------
        We minimize |RiskCost(s) - s| with a ternary search over [0, 1], which is a practical
        way to approximate the fixed point s ≈ RiskCost(s) when the objective is sufficiently
        well-behaved in that interval.

        Volatility Amplification
        ------------------------
        After the fixed point is found, s is scaled by (1 + gamma * beta), where
        beta = hist.std_beta() captures recent inter-block absolute return volatility.

        Returns
        -------
        Decimal in [0, 1] after clamping.
        """
        if expected_out_y <= 0:
            return Decimal("0")
        
        b_y = two_b_y / Decimal("2")

        # Cost function used inside the fixed-point objective |RiskCost(s) - s|.
        def risk_cost(s: Decimal) -> Decimal:
            p = hist.p_fail(s)
            if p >= Decimal("1"):
                # Degenerate corner case: always-fail ⇒ cost tends to infinity.
                return Decimal("Infinity")

            # Tail-cost selection:
            # - "total" uses E[r | r > s] (paper-aligned).
            # - otherwise uses E[r - s | r > s] (excess-only, more aggressive).
            if tail_cost_mode == "total":
                e = hist.total_slippage_given_fail(s)
            else:
                e = hist.excess_given_fail(s)

            # The p/(1-p) term is crucial (common bug is to use p alone).
            frac = p / (Decimal("1") - p) if p < Decimal("1") else Decimal("Infinity")
            base = ((self.l + self.m) * b_y) / expected_out_y + e
            return frac * base

        # Ternary search on |RiskCost(s) - s| over [0, 1].
        low = Decimal("0")
        high = Decimal("1")
        best_s = high
        best_val = Decimal("Infinity")

        for _ in range(ternary_steps):
            if high - low < Decimal("1e-18"):
                break
            m1 = low + (high - low) / 3
            m2 = high - (high - low) / 3
            c1 = risk_cost(m1)
            c2 = risk_cost(m2)
            # Correct target: minimize |cost - s|, *not* cost itself.
            d1 = abs(c1 - m1) if c1 != Decimal("Infinity") else Decimal("Infinity")
            d2 = abs(c2 - m2) if c2 != Decimal("Infinity") else Decimal("Infinity")
            if d1 <= d2:
                high = m2
                if d1 < best_val:
                    best_val = d1
                    best_s = m1
            else:
                low = m1
                if d2 < best_val:
                    best_val = d2
                    best_s = m2

        # Volatility bump: s_r = s_fixed_point * (1 + gamma * beta)
        beta = hist.std_beta()
        s_r = best_s * (Decimal("1") + self.gamma * beta)
        return self._clip01(s_r)


    def combine(self, s_a: Decimal, s_r: Decimal, epsilon: Decimal = Decimal("1e-9")) -> Decimal:
        """
        Combine s_a and s_r into a final user slippage s* with an optional hard cap.

        Policy
        ------
        if s_a > s_r:
            s* = min(s_a - ε, s_cap)    # pick just below s_a to keep attacker unprofitable
        else:
            s* = min(s_r,     s_cap)    # otherwise follow risk bound

        - ε is a tiny offset to avoid sitting exactly on s_a.
        - Finally clamp to [0,1], and apply s_cap if configured.
        """
        if s_a > s_r:
            s_star = s_a - epsilon if s_a > epsilon else s_a
        else:
            s_star = s_r
        if self.s_cap is not None and s_star > self.s_cap:
            s_star = self.s_cap
        return self._clip01(s_star)

    # ---------- helpers ----------

    @staticmethod
    def _clip01(s: Decimal) -> Decimal:
        """Clamp a Decimal fraction into [0,1]."""
        if s <= 0:
            return Decimal("0")
        if s >= 1:
            return Decimal("1")
        return s
