from __future__ import annotations
from decimal import Decimal, getcontext

from core.invariants.base import InvariantModel, Side
from core.models.tokens import PoolState
from core.sandwich.profit_estimator import SandwichProfitEstimator

# Keep consistent numeric precision
getcontext().prec = 28


def is_unexploitable(
    amm: InvariantModel,
    state: PoolState,
    victim_amount_in: Decimal,
    side: Side,
    slippage_user: Decimal,
    two_b_in_token_in: Decimal,
    coarse_steps: int = 400,
    refine_steps: int = 60,
    eps_profit_nonpos: Decimal = Decimal("0")
) -> tuple[bool, Decimal]:
    """
    Check whether a victim trade is unexploitable under the *optimal sandwich attack*.

    Args:
        amm                : Invariant model (e.g. CPMM, StableSwap, V3-approx).
        state              : Current pool state (reserves).
        victim_amount_in   : Victim input size (RAW units of sold token).
        side               : Trade direction (SELL_T0_FOR_T1 or SELL_T1_FOR_T0).
        slippage_user      : Victim's slippage tolerance (Decimal fraction).
        two_b_in_token_in  : Attacker's fixed cost, denominated in victim's input token.
        coarse_steps       : Number of coarse grid samples for profit search.
        refine_steps       : Number of ternary refinement iterations.
        eps_profit_nonpos  : Threshold below which tiny positive profit is treated as 0.

    Returns:
        (is_unexploitable, best_profit):
          - is_unexploitable: True if best net profit <= 0 AND victim succeeds.
          - best_profit     : Decimal, the net profit (Token_in units) of optimal attack.

    Interpretation:
        - If True: the trade is considered safe (attacker cannot profit).
        - If False: there exists a profitable sandwich (best_profit > 0).
    """
    estimator = SandwichProfitEstimator(amm)
    res = estimator.best_front_run_size(
        state=state,
        victim_amount_in=victim_amount_in,
        side=side,
        slippage_user=slippage_user,
        two_b_in_token_in=two_b_in_token_in,
        coarse_steps=coarse_steps,
        refine_steps=refine_steps,
        eps_profit_nonpos=eps_profit_nonpos
    )
    ok = (res.net_profit <= 0) and res.victim_succeeds
    return ok, res.net_profit
