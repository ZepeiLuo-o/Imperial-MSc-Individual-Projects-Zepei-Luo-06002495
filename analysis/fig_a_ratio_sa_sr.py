from __future__ import annotations
from decimal import Decimal
from typing import Dict, Any, List
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.common import AnalysisContext, resolve_cost_profile

def run(context: AnalysisContext, tail_cost_mode: str = "total", smoothing: bool = False) -> str:
    amm = context.amm
    hist = context.hist
    policy = context.policy
    state0 = context.state0
    side = context.side

    cost = resolve_cost_profile(context)  # << New: direction-sensitive cost profile
    rows: List[Dict[str, Any]] = []

    for dh, dr in zip(context.deltas_human, context.deltas_raw):
        exp_out = amm.quote_out(dr, state0, side).amount_out
        two_b_y = cost.two_b_in_raw * cost.price_out_per_in  # 2b converted to output side
        s_a = policy.compute_sa(two_b_y=two_b_y, expected_out_y=exp_out)
        s_r = policy.compute_sr(hist=hist, expected_out_y=exp_out, two_b_y=two_b_y,
                                ternary_steps=60, tail_cost_mode=tail_cost_mode)
        ratio = (s_a / s_r) if s_r > 0 else Decimal("Infinity")
        rows.append(dict(delta_human=str(dh), s_a=str(s_a), s_r=str(s_r), ratio_sa_sr=str(ratio)))

    df = pd.DataFrame(rows)
    csv_path = str(context.out_dir / "db_figA_ratio_sa_sr.csv")
    df.to_csv(csv_path, index=False)

    xs = [float(Decimal(x)) for x in df["delta_human"]]
    plt.figure()
    plt.plot(xs, [float(Decimal(v)) for v in df["ratio_sa_sr"]], marker='o', label='one-shot tau_UB / tau_LB')
    plt.axhline(1.0, linestyle='--', linewidth=1)
    plt.xlabel("Trade size (human)"); plt.ylabel("tau_UB / tau_LB")
    plt.title(f"Figure A: tau_UB / tau_LB ({context.pair_name}, {context.side.name})")
    plt.legend(); plt.tight_layout()
    plt.savefig(context.out_dir / "db_figA_ratio_sa_sr.png", dpi=150); plt.close()

    return csv_path
