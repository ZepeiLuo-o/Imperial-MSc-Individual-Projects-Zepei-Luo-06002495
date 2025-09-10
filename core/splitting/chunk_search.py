from __future__ import annotations
from decimal import Decimal, getcontext
from typing import Optional

from core.invariants.base import InvariantModel, Side
from core.models.tokens import PoolState
from core.sandwich.guard import is_unexploitable
from core.slippage.history_fit import InterBlockSlippageModel
from core.slippage.policy import SlippagePolicy

# Keep precision consistent with the rest of the project for AMM math.
getcontext().prec = 28


def find_max_safe_chunk(
    amm: InvariantModel,
    state: PoolState,
    side: Side,
    remaining_in: Decimal,
    hist: InterBlockSlippageModel,
    policy: SlippagePolicy,
    two_b_in_token_in: Decimal,        # Attacker two-leg fixed cost, in victim input token units
    tol: Decimal = Decimal("1e-6"),
    coarse_steps: int = 300,
    refine_steps: int = 60
) -> Decimal:
    """
    Binary-search the largest *safe* input chunk c in [0, remaining_in].

    Safety Criterion
    ----------------
    For a candidate c:
      1) Compute the clean (no-attack) expected output `q = δy`.
      2) Convert attacker fixed cost 2b from victim-input token into output token Y (two_b_y).
      3) Compute slippage bounds:
           - s_a = policy.compute_sa(two_b_y, q)
           - s_r = policy.compute_sr(hist, q, two_b_y)
           - s*  = policy.combine(s_a, s_r)
      4) Use the guard (optimal sandwich search) to decide feasibility:
           is_unexploitable(amm, state, c, side, s*, two_b_in_token_in) == True

    If the entire `remaining_in` is already safe, return it; otherwise binary search.
    The return value is rounded *down* to `tol` granularity to avoid accidental overflow.

    Args
    ----
    amm : InvariantModel
        AMM pricing model.
    state : PoolState
        Current pool reserves.
    side : Side
        Trade direction (SELL_T0_FOR_T1 or SELL_T1_FOR_T0).
    remaining_in : Decimal
        Upper bound for the chunk size (RAW units of the sold token).
    hist : InterBlockSlippageModel
        Historical inter-block model used for p_fail and tail cost.
    policy : SlippagePolicy
        Converts historical stats and costs into (s_a, s_r, s*).
    two_b_in_token_in : Decimal
        Attacker fixed cost 2b denominated in the *victim input* token.
    tol : Decimal
        Binary-search stopping tolerance and rounding granularity.
    coarse_steps, refine_steps : int
        Tuning knobs for the inner optimal-attack search used by the guard.

    Returns
    -------
    Decimal
        Max safe chunk size in RAW units (rounded down to `tol`).
    """
    if remaining_in <= 0:
        return Decimal("0")

    # Fast-path: if the whole remainder is safe, return it.
    if _is_chunk_safe(amm, state, side, remaining_in, hist, policy, two_b_in_token_in, coarse_steps, refine_steps):
        return remaining_in

    lo = Decimal("0")
    hi = remaining_in
    best = Decimal("0")

    # Binary search for the largest safe chunk.
    for _ in range(120):
        if hi - lo <= tol:
            break
        mid = (lo + hi) / 2
        if mid == lo or mid == hi:
            break
        ok = _is_chunk_safe(amm, state, side, mid, hist, policy, two_b_in_token_in, coarse_steps, refine_steps)
        if ok:
            best = mid
            lo = mid
        else:
            hi = mid

    # Return a conservative, rounded-down value to avoid overshooting admissible size.
    return _round_down(best, tol)


# ---------- internal: safety wrapper ----------

def _is_chunk_safe(
    amm: InvariantModel,
    state: PoolState,
    side: Side,
    amount_in: Decimal,
    hist: InterBlockSlippageModel,
    policy: SlippagePolicy,
    two_b_in_token_in: Decimal,
    coarse_steps: int,
    refine_steps: int
) -> bool:
    """
    Decide if a candidate chunk `amount_in` is unexploitable under optimal sandwiching,
    using the current state to compute s_a / s_r / s* and then calling the guard.

    Implementation notes
    --------------------
    - Expected output `q` is the clean (no-attack) quote and is used as δy in s_a/s_r.
    - two_b needs to be expressed in the *output* token (Y) for s_a/s_r:
        * SELL_T0_FOR_T1: two_b_y = two_b_in_token_in * price_y_per_x
        * SELL_T1_FOR_T0: two_b_y = two_b_in_token_in / price_y_per_x
      where price_y_per_x is the marginal price (token1 per token0).
    - The guard internally runs an optimal-attack search (A1→V→A2). If best profit ≤ 0 and
      victim still succeeds, the chunk is considered safe.
    """
    if amount_in <= 0:
        return True  # zero input is trivially safe

    # Baseline (no-attack) expected output δy for current chunk.
    q = amm.quote_out(amount_in, state, side).amount_out
    if q <= 0:
        return False

    # Convert attacker fixed cost 2b from input token to output token Y.
    price_y_per_x = amm.marginal_price_t1_per_t0(state)
    if side == Side.SELL_T0_FOR_T1:
        two_b_y = two_b_in_token_in * price_y_per_x
    else:
        # SELL_T1_FOR_T0: victim sells token1 and receives token0.
        # two_b_in_token_in is in token1; convert to output token0 via 1/price.
        two_b_y = two_b_in_token_in / price_y_per_x if price_y_per_x > 0 else Decimal("Infinity")

    # Compute slippage bounds and final slippage.
    s_a = policy.compute_sa(two_b_y=two_b_y, expected_out_y=q)
    s_r = policy.compute_sr(hist=hist, expected_out_y=q, two_b_y=two_b_y)
    s_star = policy.combine(s_a, s_r)

    # Final guard check (optimal sandwich profit ≤ 0 AND victim succeeds).
    ok, _ = is_unexploitable(
        amm=amm, state=state, victim_amount_in=amount_in, side=side,
        slippage_user=s_star, two_b_in_token_in=two_b_in_token_in,
        coarse_steps=coarse_steps, refine_steps=refine_steps
    )
    return ok


def _round_down(x: Decimal, tol: Decimal) -> Decimal:
    """
    Round `x` *down* to the granularity of `tol`.

    Examples
    --------
    - tol = 1e-6 ⇒ keep up to 6 decimal places.
    - We avoid Decimal.quantize here to prevent InvalidOperation in environments
      with strict contexts; a string-based truncation is used as a conservative fallback.
    """
    if x <= 0:
        return Decimal("0")
    if tol <= 0:
        return x
    s = format(x, "f")
    if "." not in s:
        return x
    tol_str = format(tol, "f")
    decimals = tol_str.split(".")[1] if "." in tol_str else ""
    k = len(decimals)
    parts = s.split(".")
    if k == 0:
        # Truncate everything after the decimal point.
        return Decimal(parts[0])
    frac = parts[1]
    if len(frac) <= k:
        return x
    frac_new = frac[:k]
    return Decimal(parts[0] + "." + frac_new)
