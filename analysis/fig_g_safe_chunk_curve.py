from __future__ import annotations
from decimal import Decimal
from typing import Dict, Any, List
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.common import AnalysisContext
from analysis.fig_f_profit_vs_chunk import _find_max_safe_chunk_by_bisect

def run(context: AnalysisContext, tail_cost_mode: str = "total") -> str:
    """
    Figure G: Safe chunk curve c_safe(remaining)
    remaining ∈ {the raw values corresponding to your scale list}, each point found via binary search for c_safe.
    """
    rows: List[Dict[str, Any]] = []
    for rem in context.deltas_raw:
        c_safe = _find_max_safe_chunk_by_bisect(rem, context, tail_cost_mode=tail_cost_mode)
        rows.append(dict(
            remaining_in_raw=str(rem),
            c_safe_raw=str(c_safe)
        ))

    df = pd.DataFrame(rows)
    csv_path = str(context.out_dir / "db_figG_safe_chunk_curve.csv")
    df.to_csv(csv_path, index=False)

    xs = [float(Decimal(x)) for x in df["remaining_in_raw"]]
    ys = [float(Decimal(v)) for v in df["c_safe_raw"]]
    plt.figure()
    plt.plot(xs, ys, marker='o')
    plt.xlabel("Remaining input (Token_in raw)")
    plt.ylabel("Max safe chunk c_safe (Token_in raw)")
    plt.title(f"Figure G: c_safe vs Remaining ({context.pair_name}, {context.side.name})")
    plt.tight_layout()
    plt.savefig(context.out_dir / "db_figG_safe_chunk_curve.png", dpi=150); plt.close()

    return csv_path
