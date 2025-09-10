from __future__ import annotations
from decimal import Decimal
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

def run(context: AnalysisContext, s_uni: Decimal, tail_cost_mode: str = "total") -> str:
    amm, hist, policy = context.amm, context.hist, context.policy
    state0, side = context.state0, context.side
    est = SandwichProfitEstimator(amm)
    cost = resolve_cost_profile(context)

    rows: List[Dict[str, Any]] = []
    for dh, dr in zip(context.deltas_human, context.deltas_raw):
        exp_out = amm.quote_out(dr, state0, side).amount_out
        two_b_y = cost.two_b_in_raw * cost.price_out_per_in

        s_a = policy.compute_sa(two_b_y=two_b_y, expected_out_y=exp_out)
        s_r = policy.compute_sr(hist=hist, expected_out_y=exp_out, two_b_y=two_b_y,
                                ternary_steps=60, tail_cost_mode=tail_cost_mode)
        ratio = (s_a / s_r) if s_r > 0 else Decimal("Infinity")
        s_alg1 = s_a if ratio >= 1 else s_r

        res_uni  = est.best_front_run_size(state=state0, victim_amount_in=dr, side=side,
                                           slippage_user=s_uni,  two_b_in_token_in=cost.two_b_in_raw)
        res_alg1 = est.best_front_run_size(state=state0, victim_amount_in=dr, side=side,
                                           slippage_user=s_alg1, two_b_in_token_in=cost.two_b_in_raw)

        rows.append(dict(
            delta_human=str(dh),
            profit_uni_in=str(res_uni.net_profit),
            profit_alg1_in=str(res_alg1.net_profit),
        ))

    df = pd.DataFrame(rows)
    csv_path = str(context.out_dir / "db_figB_attacker_profit.csv")
    df.to_csv(csv_path, index=False)

    xs = [float(Decimal(x)) for x in df["delta_human"]]
    plt.figure()
    plt.plot(xs, [float(Decimal(v)) for v in df["profit_uni_in"]], marker='o', label='Uniswap 0.5% one-shot')
    plt.plot(xs, [float(Decimal(v)) for v in df["profit_alg1_in"]], marker='s', label='Algorithm 1 one-shot')
    plt.axhline(0.0, linestyle='--', linewidth=1)
    plt.xlabel("Trade size (human)"); plt.ylabel("Max attacker profit (Token_in raw)")
    plt.title(f"Figure B: Attacker profit ({context.pair_name}, {context.side.name})")
    plt.legend(); plt.tight_layout()
    plt.savefig(context.out_dir / "db_figB_attacker_profit.png", dpi=150); plt.close()

    return csv_path
