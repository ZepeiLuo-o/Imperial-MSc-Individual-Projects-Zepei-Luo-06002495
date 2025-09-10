# backend_pro/core/splitting/executor.py
from __future__ import annotations
from dataclasses import dataclass, field
from decimal import Decimal, getcontext
from typing import List, Optional

from core.invariants.base import InvariantModel, Side
from core.models.tokens import PoolState
from core.slippage.history_fit import InterBlockSlippageModel
from core.slippage.policy import SlippagePolicy
from core.splitting.chunk_search import find_max_safe_chunk

# Keep numeric precision aligned with AMM math elsewhere.
getcontext().prec = 28


@dataclass
class ExecutionChunk:
    """
    One executed sub-trade (chunk) in the dynamic splitting process.

    Fields
    ------
    amount_in : Decimal
        Input amount for this chunk (RAW units of the sold token).
    amount_out : Decimal
        Realized output amount for this chunk (RAW units of the bought token).
    state_after : PoolState
        Pool state immediately after this chunk has been applied.
    """
    amount_in: Decimal
    amount_out: Decimal
    state_after: PoolState


@dataclass
class ExecutionReport:
    """
    Final report for a dynamically split execution.

    Fields
    ------
    success : bool
        True if the entire input was consumed (remaining_in <= tol).
    chunks : List[ExecutionChunk]
        Chronological list of executed chunks and resulting states.
    total_victim_gas_in_token_in : Decimal
        Sum of the victim's own gas cost across all chunks, denominated
        in the victim input token (per-call constant added each chunk).
    total_victim_gas_in_token_out_equiv : Decimal
        Above gas total converted to output-token units using the initial
        mid price (token1 per token0). 
    remaining_in : Decimal
        Unconsumed amount (RAW units of the sold token) at the end.
    final_state : Optional[PoolState]
        Pool state after the last executed chunk (or initial state if none ran).
    notes : Optional[str]
        Free-form note; used to indicate early stop or forced finish caveats.
    """
    success: bool
    chunks: List[ExecutionChunk] = field(default_factory=list)
    total_victim_gas_in_token_in: Decimal = Decimal("0")
    total_victim_gas_in_token_out_equiv: Decimal = Decimal("0")
    remaining_in: Decimal = Decimal("0")
    final_state: Optional[PoolState] = None
    notes: Optional[str] = None


class DynamicSplitter:
    """
    Dynamic, adaptive splitting executor.

    Loop (greedy per-block-style):
      1) On the current pool state, compute a *maximally safe* chunk size using
         (s_a, s_r, s*) from `SlippagePolicy` and the guard (optimal sandwich search).
      2) Execute that chunk, update the pool state, subtract from remaining input.
      3) Repeat until remaining ≤ tol, or until the chunk cap is reached.

    Notes
    -----
    - Safety here means "optimal sandwich profit ≤ 0 AND victim succeeds" under the
      given policy and current state (no-attack expected output used for s_a/s_r).
    - The method can optionally finish by sending the *entire rest* if the safe chunk
      collapses below `tol` (see `allow_finish_with_rest_if_negligible`), which trades
      away the strict "unexploitable" guarantee for completion.
    """

    def __init__(self, amm: InvariantModel, hist: InterBlockSlippageModel, policy: SlippagePolicy):
        """
        Parameters
        ----------
        amm : InvariantModel
            AMM pricing model (e.g., CPMM/StableSwap/V3-approx).
        hist : InterBlockSlippageModel
            Inter-block empirical model used for p_fail and tail-cost in s_r.
        policy : SlippagePolicy
            Translates costs/volatility into (s_a, s_r, s*) per candidate chunk.
        """
        self.amm = amm
        self.hist = hist
        self.policy = policy

    def run(
        self,
        init_state: PoolState,
        total_in: Decimal,
        side: Side,
        two_b_in_token_in: Decimal,               # Attacker two-leg cost (in victim input token units)
        victim_gas_per_swap_in_token_in: Decimal, # Victim's own per-swap gas (same units as total_in)
        tol: Decimal = Decimal("1e-6"),
        max_chunks: int = 20,
        allow_finish_with_rest_if_negligible: bool = True,
        coarse_steps: int = 300,
        refine_steps: int = 60
    ) -> ExecutionReport:
        """
        Execute a dynamically split trade until completion or limits.

        Algorithm
        ---------
        - While remaining > tol and chunk count < max_chunks:
            * Find the largest safe chunk size at the *current* state:
                c = find_max_safe_chunk(...)
              Safety is determined via the guard (optimal sandwich profit search)
              using s* from the provided policy.
            * If c ≤ tol:
                - If allow_finish_with_rest_if_negligible: send the remaining as one final chunk
                  (may be exploitable; used for simulations or forced completion).
                - Else: stop and return partial result.
            * Apply the trade for size c, update state and bookkeeping.

        Gas Accounting
        --------------
        - `victim_gas_per_swap_in_token_in` is added once per executed chunk in input-token units.
        - For comparison on the output side, we convert the total gas using the *initial* mid price.

        Returns
        -------
        ExecutionReport
            Contains per-chunk details, gas totals, residual amount, and final state.
        """
        state = init_state
        remaining = total_in
        chunks: List[ExecutionChunk] = []
        total_gas_in = Decimal("0")

        # Fixed conversion anchor for gas equivalence: initial marginal price (token1 per token0).
        initial_price_y_per_x = self.amm.marginal_price_t1_per_t0(init_state)

        for _ in range(max_chunks):
            if remaining <= tol:
                break

            # You could adapt `current_tol` over iterations (e.g., shrink it),
            # but a fixed tolerance is sufficient and simpler here.
            current_tol = tol

            # Compute the largest safe chunk for the *current* state and remaining budget.
            c = find_max_safe_chunk(
                amm=self.amm, state=state, side=side, remaining_in=remaining,
                hist=self.hist, policy=self.policy, two_b_in_token_in=two_b_in_token_in,
                tol=current_tol, coarse_steps=coarse_steps, refine_steps=refine_steps
            )

            if c <= current_tol:
                if allow_finish_with_rest_if_negligible:
                    # Engineering trade-off: send the rest as a single chunk.
                    # This may drop the "unexploitable" guarantee but completes the order.
                    c = remaining
                else:
                    # Stop splitting here and return the partial result so far.
                    break

            # Execute the chunk and update pool state and remaining budget.
            res = self.amm.apply_trade(c, state, side)
            state = res.new_state
            out_amt = res.amount_out

            chunks.append(ExecutionChunk(amount_in=c, amount_out=out_amt, state_after=state))
            total_gas_in += victim_gas_per_swap_in_token_in
            remaining -= c

        # Aggregate results.
        success = (remaining <= tol)
        total_gas_out_equiv = total_gas_in * initial_price_y_per_x if initial_price_y_per_x > 0 else Decimal("Infinity")
        report = ExecutionReport(
            success=success,
            chunks=chunks,
            total_victim_gas_in_token_in=total_gas_in,
            total_victim_gas_in_token_out_equiv=total_gas_out_equiv,
            remaining_in=remaining,
            final_state=state,
            notes=None if success else "stopped before finishing all input; last chunk may be unsafe if forced"
        )
        return report
