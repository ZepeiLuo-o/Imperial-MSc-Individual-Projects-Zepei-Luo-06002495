from __future__ import annotations
from decimal import Decimal
from pathlib import Path
import pandas as pd

import os, sys
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)
from analysis.common import build_context
from analysis.fig_a_ratio_sa_sr import run as run_fig_a
from analysis.fig_b_attacker_profit import run as run_fig_b
from analysis.fig_c_attack_only_loss import run as run_fig_c
from analysis.fig_d_total_cost import run as run_fig_d
from analysis.fig_e_break_even import run as run_fig_e
from analysis.fig_f_profit_vs_chunk import run as run_fig_f
from analysis.fig_g_safe_chunk_curve import run as run_fig_g
from core.config import load_config, PROJECT_ROOT

def main():
    cfg = load_config()
    context = build_context()

    # A-D
    csv_a = run_fig_a(context, tail_cost_mode="total", smoothing=False)
    csv_b = run_fig_b(context, s_uni=cfg.defaults.s_uni, tail_cost_mode="total")
    csv_c = run_fig_c(context, s_uni=cfg.defaults.s_uni, tail_cost_mode="total")
    csv_d = run_fig_d(context, s_uni=cfg.defaults.s_uni, tail_cost_mode="total")

    # E/F/G
    csv_e = run_fig_e(context, s_uni=cfg.defaults.s_uni, tail_cost_mode="total")
    _csv_fs = run_fig_f(context, focus_sizes_human=None, tail_cost_mode="total")
    csv_g = run_fig_g(context)

    # Merge main table (A/B/C/D)
    df_a = pd.read_csv(csv_a)
    df_b = pd.read_csv(csv_b)
    df_c = pd.read_csv(csv_c)
    df_d = pd.read_csv(csv_d)
    df = df_a.merge(df_b, on="delta_human", how="left") \
             .merge(df_c, on="delta_human", how="left") \
             .merge(df_d, on="delta_human", how="left")

    out = PROJECT_ROOT / "analysis_outputs" / "db_backtest_summary.csv"
    df.to_csv(out, index=False)
    print(f"[OK] Summary saved: {out}")
    print("[OK] Extra outputs: Figures E/F/G generated (their own CSV + PNG)")

if __name__ == "__main__":
    main()
