from __future__ import annotations
from decimal import Decimal, getcontext
from typing import Dict, Any, List
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.common import AnalysisContext, resolve_cost_profile

import os, sys
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)
from core.sandwich.profit_estimator import SandwichProfitEstimator

getcontext().prec = 28

def _is_safe_chunk(
    c: Decimal,
    context: AnalysisContext,
    est: SandwichProfitEstimator,
    tail_cost_mode: str = "total"
) -> tuple[bool, Decimal]:
    """
    Determine if chunk c is "safe": optimal sandwich net profit ≤ 0 and victim succeeds.
    Returns (is_safe, best_profit); best_profit is in Token_in raw.
    """
    amm, hist, policy = context.amm, context.hist, context.policy
    state0, side = context.state0, context.side
    cost = resolve_cost_profile(context)

    if c <= 0:
        return True, Decimal("0")

    exp_out = amm.quote_out(c, state0, side).amount_out
    if exp_out <= 0:
        return False, Decimal("-1e30")

    two_b_y = cost.two_b_in_raw * cost.price_out_per_in
    s_a = policy.compute_sa(two_b_y=two_b_y, expected_out_y=exp_out)
    s_r = policy.compute_sr(hist=hist, expected_out_y=exp_out, two_b_y=two_b_y,
                            ternary_steps=60, tail_cost_mode=tail_cost_mode)
    s_star = policy.combine(s_a, s_r)

    res = est.best_front_run_size(
        state=state0, victim_amount_in=c, side=side,
        slippage_user=s_star, two_b_in_token_in=cost.two_b_in_raw
    )
    return (res.victim_succeeds and res.net_profit <= 0), res.net_profit

def _find_max_safe_chunk_by_bisect(
    remaining: Decimal,
    context: AnalysisContext,
    tail_cost_mode: str = "total"
) -> Decimal:
    """
    Binary search the maximum safe chunk c_safe within [0, remaining].
    Safety definition: optimal sandwich net profit ≤ 0 and victim succeeds.
    """
    est = SandwichProfitEstimator(context.amm)
    lo, hi = Decimal("0"), remaining
    # If upper bound is safe, return directly
    ok_hi, _ = _is_safe_chunk(hi, context, est, tail_cost_mode=tail_cost_mode)
    if ok_hi:
        return hi

    # Minimum granularity (relative 1/10000 of remaining or 1e-18)
    tol = max(Decimal("1e-18"), remaining / Decimal("10000"))

    # If even very small chunk is not safe, return 0
    ok_lo, _ = _is_safe_chunk(tol, context, est, tail_cost_mode=tail_cost_mode)
    if not ok_lo:
        return Decimal("0")

    for _ in range(100):
        if hi - lo <= tol:
            break
        mid = (lo + hi) / 2
        ok_mid, _ = _is_safe_chunk(mid, context, est, tail_cost_mode=tail_cost_mode)
        if ok_mid:
            lo = mid
        else:
            hi = mid
    return lo

def run(
    context: AnalysisContext,
    focus_sizes_human: List[Decimal] | None = None,
    tail_cost_mode: str = "total"
) -> List[str]:
    """
    Figure F: Attacker optimal profit Π(c) vs candidate chunk size c
    For several "focus sizes" (default 1k/10k/100k), scan c ∈ [c_min, Δ], compute:
      - s*(c) (combined from s_a/s_r)
      - Π(c) (optimal sandwich profit, Token_in raw)
      - c_safe (maximum safe chunk, binary search)
    """
    if focus_sizes_human is None:
        focus_sizes_human = [Decimal("1000"), Decimal("10000"), Decimal("100000")]

    amm, policy = context.amm, context.policy
    state0, side = context.state0, context.side
    est = SandwichProfitEstimator(amm)

    out_paths: List[str] = []

    for dh in focus_sizes_human:
        # Find corresponding raw Δ; if not in list, convert directly
        try:
            idx = context.deltas_human.index(dh)
            dr = context.deltas_raw[idx]
        except ValueError:
            t_in_dec = context.token0_decimals if side.name == "SELL_T0_FOR_T1" else context.token1_decimals
            dr = (dh * (Decimal(10) ** t_in_dec)).quantize(Decimal('1'))

        # c grid (linear, avoid 0)
        steps = 60
        c_min = max(Decimal("1e-6"), dr / Decimal("1000"))
        c_grid = [c_min + (dr - c_min) * Decimal(i) / Decimal(steps) for i in range(steps + 1)]

        rows: List[Dict[str, Any]] = []
        for c in c_grid:
            # Compute Π(c)
            ok, profit = _is_safe_chunk(c, context, est, tail_cost_mode=tail_cost_mode)
            rows.append(dict(
                chunk_in_raw=str(c),
                profit_in=str(profit),      # Token_in raw
                is_safe=int(ok)
            ))

        # Binary search for maximum safe chunk
        c_safe = _find_max_safe_chunk_by_bisect(dr, context, tail_cost_mode=tail_cost_mode)

        df = pd.DataFrame(rows)
        csv_path = str(context.out_dir / f"db_figF_profit_vs_chunk_{str(dh)}.csv")
        df.to_csv(csv_path, index=False)
        out_paths.append(csv_path)

        # Plot
        xs = [float(Decimal(x)) for x in df["chunk_in_raw"]]
        ys = [float(Decimal(v)) for v in df["profit_in"]]
        plt.figure()
        plt.plot(xs, ys, marker='.', linewidth=1, label='Π(c)')
        plt.axhline(0.0, linestyle='--', linewidth=1, color='gray')
        plt.axvline(float(c_safe), linestyle='--', linewidth=1, color='red', label=f"c_safe≈{c_safe}")
        plt.xlabel("Chunk size c (Token_in raw)")
        plt.ylabel("Max attacker profit Π(c) (Token_in raw)")
        plt.title(f"Figure F: Profit vs Chunk (Δ={dh} human, {context.pair_name}, {context.side.name})")
        plt.legend(); plt.tight_layout()
        plt.savefig(context.out_dir / f"db_figF_profit_vs_chunk_{str(dh)}.png", dpi=150); plt.close()

    return out_paths
