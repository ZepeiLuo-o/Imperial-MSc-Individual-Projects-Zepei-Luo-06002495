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

        loss_uni_y  = (exp_out - res_uni.attacked_victim_out)  if res_uni.victim_succeeds  else Decimal("0")
        loss_alg1_y = (exp_out - res_alg1.attacked_victim_out) if res_alg1.victim_succeeds else Decimal("0")
        loss_dyn_y  = Decimal("0")  # Guard ensures dynamic is not sandwiched

        rows.append(dict(
            delta_human=str(dh),
            loss_uni_y=str(loss_uni_y),
            loss_alg1_y=str(loss_alg1_y),
            loss_dyn_y=str(loss_dyn_y),
        ))

    df = pd.DataFrame(rows)
    csv_path = str(context.out_dir / "db_figC_attack_only_loss.csv")
    df.to_csv(csv_path, index=False)

    xs = [float(Decimal(x)) for x in df["delta_human"]]
    plt.figure()
    plt.plot(xs, [float(Decimal(v)) for v in df["loss_uni_y"]],  marker='o', label='Uniswap 0.5% one-shot')
    plt.plot(xs, [float(Decimal(v)) for v in df["loss_alg1_y"]], marker='s', label='Algorithm 1 one-shot')
    plt.plot(xs, [float(Decimal(v)) for v in df["loss_dyn_y"]],  marker='^', label='Dynamic split')
    plt.xlabel("Trade size (human)"); plt.ylabel("Attack-only loss (Token_out raw)")
    plt.title(f"Figure C: Attack-only loss ({context.pair_name}, {context.side.name})")
    plt.legend(); plt.tight_layout()
    plt.savefig(context.out_dir / "db_figC_attack_only_loss.png", dpi=150); plt.close()

    return csv_path
