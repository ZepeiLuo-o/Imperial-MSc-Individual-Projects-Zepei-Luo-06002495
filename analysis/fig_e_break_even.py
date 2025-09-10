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
from core.splitting.executor import DynamicSplitter
from core.invariants.base import Side

getcontext().prec = 28

def _pow10(n: int) -> Decimal:
    return Decimal(10) ** int(n)

def _unit_info(context: AnalysisContext, price_out_per_in: Decimal):
    if context.side == Side.SELL_T0_FOR_T1:
        out_dec, out_sym = context.token1_decimals, context.token1_symbol
        in_dec,  in_sym  = context.token0_decimals, context.token0_symbol
    else:
        out_dec, out_sym = context.token0_decimals, context.token0_symbol
        in_dec,  in_sym  = context.token1_decimals, context.token1_symbol
    price_in_per_out = (Decimal("1") / price_out_per_in) if price_out_per_in > 0 else Decimal("Infinity")
    return out_dec, out_sym, in_dec, in_sym, price_in_per_out

def _raw_out_to_human_out(raw_out: Decimal, out_dec: int) -> Decimal:
    return raw_out / _pow10(out_dec)

def _raw_out_to_human_in_equiv(raw_out: Decimal, in_dec: int, price_out_per_in: Decimal) -> Decimal:
    raw_in = raw_out / price_out_per_in if price_out_per_in > 0 else Decimal("Infinity")
    return raw_in / _pow10(in_dec)

def run(context: AnalysisContext, s_uni: Decimal, tail_cost_mode: str = "total") -> str:
    """
    Figure E: Break-even Δ = (one-shot total cost) - (dynamic total cost)
    - CSV: Δ and its components (one-shot/dynamic) output in raw/out-human/in-equiv-human
    - PNG: main plot (out-human) + auxiliary plot (in-equiv-human) + chunk curve
    """
    amm, hist, policy = context.amm, context.hist, context.policy
    state0, side = context.state0, context.side

    cost = resolve_cost_profile(context)
    out_dec, out_sym, in_dec, in_sym, price_in_per_out = _unit_info(context, cost.price_out_per_in)
    est = SandwichProfitEstimator(amm)
    splitter = DynamicSplitter(amm=amm, hist=hist, policy=policy)

    rows: List[Dict[str, Any]] = []
    for dh, dr in zip(context.deltas_human, context.deltas_raw):
        exp_out = amm.quote_out(dr, state0, side).amount_out
        two_b_y = cost.two_b_in_raw * cost.price_out_per_in

        s_a = policy.compute_sa(two_b_y=two_b_y, expected_out_y=exp_out)
        s_r = policy.compute_sr(hist=hist, expected_out_y=exp_out, two_b_y=two_b_y,
                                ternary_steps=60, tail_cost_mode=tail_cost_mode)
        ratio = (s_a / s_r) if s_r > 0 else Decimal("Infinity")
        s_alg1 = s_a if ratio >= 1 else s_r

        # One-shot: Algorithm-1
        res_alg1 = est.best_front_run_size(
            state=state0, victim_amount_in=dr, side=side,
            slippage_user=s_alg1, two_b_in_token_in=cost.two_b_in_raw
        )
        loss_alg1_out_raw = (exp_out - res_alg1.attacked_victim_out) if res_alg1.victim_succeeds else Decimal("0")
        total_one_shot_out_raw = loss_alg1_out_raw  # no extra gas

        # Dynamic: non-exploitable, only extra gas
        report = splitter.run(
            init_state=state0, total_in=dr, side=side,
            two_b_in_token_in=cost.two_b_in_raw,
            victim_gas_per_swap_in_token_in=cost.gas_in_raw,
            tol=Decimal("1e-6"), max_chunks=20,
            allow_finish_with_rest_if_negligible=False
        )
        extra_gas_out_raw_dyn = (len(report.chunks) - 1) * cost.gas_in_raw * cost.price_out_per_in
        if extra_gas_out_raw_dyn < 0:
            extra_gas_out_raw_dyn = Decimal("0")
        total_dynamic_out_raw = extra_gas_out_raw_dyn

        delta_out_raw = total_one_shot_out_raw - total_dynamic_out_raw

        rows.append(dict(
            delta_human=str(dh),
            dyn_chunks=len(report.chunks),

            # raw
            total_one_shot_out_raw=str(total_one_shot_out_raw),
            total_dynamic_out_raw=str(total_dynamic_out_raw),
            delta_out_raw=str(delta_out_raw),

            # out-human
            total_one_shot_out_human=str(_raw_out_to_human_out(total_one_shot_out_raw, out_dec)),
            total_dynamic_out_human=str(_raw_out_to_human_out(total_dynamic_out_raw, out_dec)),
            delta_out_human=str(_raw_out_to_human_out(delta_out_raw, out_dec)),

            # in-equiv-human
            total_one_shot_in_equiv=str(_raw_out_to_human_in_equiv(total_one_shot_out_raw, in_dec, cost.price_out_per_in)),
            total_dynamic_in_equiv=str(_raw_out_to_human_in_equiv(total_dynamic_out_raw, in_dec, cost.price_out_per_in)),
            delta_in_equiv=str(_raw_out_to_human_in_equiv(delta_out_raw, in_dec, cost.price_out_per_in)),
        ))

    df = pd.DataFrame(rows)
    csv_path = str(context.out_dir / "db_figE_break_even.csv")
    df.to_csv(csv_path, index=False)

    xs = [float(Decimal(x)) for x in df["delta_human"]]

    # Main plot: Δ (Token_out human)
    plt.figure()
    plt.plot(xs, [float(Decimal(v)) for v in df["delta_out_human"]], marker='o', label='Δ = one-shot - dynamic')
    plt.axhline(0.0, linestyle='--', linewidth=1, label='Zero line')
    plt.xlabel("Trade size (human)")
    plt.ylabel(f"Cost advantage Δ (Token_out, {out_sym})")
    plt.title(f"Figure E: Break-Even vs Dynamic ({context.pair_name}, {context.side.name})")
    plt.legend(); plt.tight_layout()
    plt.savefig(context.out_dir / "db_figE_break_even_out_human.png", dpi=150); plt.close()

    # Auxiliary plot: Δ (Token_in equivalent human)
    plt.figure()
    plt.plot(xs, [float(Decimal(v)) for v in df["delta_in_equiv"]], marker='o', label='Δ = one-shot - dynamic')
    plt.axhline(0.0, linestyle='--', linewidth=1, label='Zero line')
    plt.xlabel("Trade size (human)")
    plt.ylabel(f"Cost advantage Δ (Token_in equiv, {in_sym})")
    plt.title(f"Figure E-aux: Break-Even (in-equivalent) ({context.pair_name}, {context.side.name})")
    plt.legend(); plt.tight_layout()
    plt.savefig(context.out_dir / "db_figE_break_even_in_equiv.png", dpi=150); plt.close()

    # Chunk curve (auxiliary)
    plt.figure()
    plt.plot(xs, [int(v) for v in df["dyn_chunks"]], marker='^', label='#chunks (dynamic)')
    plt.xlabel("Trade size (human)"); plt.ylabel("#chunks")
    plt.title(f"Figure E-aux2: Chunks vs Size ({context.pair_name}, {context.side.name})")
    plt.legend(); plt.tight_layout()
    plt.savefig(context.out_dir / "db_figE_chunks.png", dpi=150); plt.close()

    return csv_path
