"""
Plot: Heatmap of slippage (s) × relative trade size (ε=Δx/x0) vs. robot's maximum profit

- Direction-sensitive: supports SELL_T0_FOR_T1 / SELL_T1_FOR_T0
- Fee denomination configurable: ATTACKER_2B_DENOM / VICTIM_GAS_PER_SWAP_DENOM ∈ {TOKEN_IN, TOKEN_OUT, TOKEN0, TOKEN1}
- Cost values come from .env (two-leg cost 2b and per-trade gas), internally converted to "input-side raw units",
  then folded into "output/input price" for s_a and reporting (no manual handling needed)

Axes and colorbar
-----------------
x-axis: ε = Δx/x0  (input-side relative size, log scale)
y-axis: s = slippage tolerance (log scale)
colorbar: attacker's max net profit (in human units of input-side token [X]; ≤0 replaced with small positive value for LogNorm)

Dependencies
------------
- Can be imported via generate_profit_surface(...), or run directly
- Depends on your existing modules: core.config / core.data.registry / core.data.db_repository /
  core.invariants.factory / core.invariants.base / core.models.tokens /
  core.slippage.history_fit / core.sandwich.profit_estimator / core.utils.units
"""

from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal, getcontext, ROUND_DOWN
from pathlib import Path
from typing import Dict, Any, List, Tuple
import os,sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)
# ---- project modules ----
from core.config import load_config, PROJECT_ROOT
from core.data.registry import PairRegistry
from core.data.db_repository import DBRepository
from core.invariants.factory import make_invariant_model
from core.invariants.base import Side
from core.models.tokens import PoolState
from core.slippage.history_fit import InterBlockSlippageModel
from core.sandwich.profit_estimator import SandwichProfitEstimator
from core.utils.units import to_raw, from_raw

getcontext().prec = 28


# ========= Internal: build runtime context =========

@dataclass(frozen=True)
class RuntimeCtx:
    pair_name: str
    side: Side
    out_dir: Path
    amm: Any
    state0: PoolState
    hist: InterBlockSlippageModel
    # Initial marginal price (raw1/raw0)
    price_y_per_x0: Decimal
    # token decimals/symbol
    token0_decimals: int
    token1_decimals: int
    token0_symbol: str
    token1_symbol: str


def _read_side_from_env(default: Side) -> Side:
    s = os.getenv("TRADE_SIDE")
    if not s:
        return default
    s = s.strip().upper()
    try:
        return Side[s]
    except KeyError:
        raise ValueError(f"TRADE_SIDE invalid: {s}. Allowed: SELL_T0_FOR_T1 / SELL_T1_FOR_T0")


def build_runtime_ctx() -> RuntimeCtx:
    """Load config and DB, construct AMM / initial pool state / historical distribution."""
    cfg = load_config()

    # Pair config and AMM
    pairs_path = PROJECT_ROOT / "configs" / "pairs.yaml"
    reg = PairRegistry.from_yaml(str(pairs_path))
    pair_cfg = reg.get_by_name(cfg.pair_name)
    amm = make_invariant_model(pair_cfg)

    # Trade direction (can be overridden by .env)
    side = _read_side_from_env(Side.SELL_T0_FOR_T1)

    # DB → historical price distribution
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    engine = create_engine(cfg.db.url)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    repo = DBRepository(session=session, sync_topic=cfg.topics.sync_topic_univ2)

    sync_rows = repo.fetch_sync_rows_v2(pair_cfg.address, limit_records=cfg.defaults.history_window)
    if not sync_rows:
        raise RuntimeError(f"No Sync events read: {pair_cfg.name}")
    eob_rows = repo.end_of_block_states(sync_rows)
    prices = repo.end_of_block_prices(eob_rows)
    hist = InterBlockSlippageModel.from_prices(prices)

    # Latest reserves → initial state
    latest = repo.fetch_latest_reserves_v2(pair_cfg.address)
    if not latest:
        raise RuntimeError("Unable to get latest reserves")
    r0, r1 = latest
    state0 = PoolState(r0=r0, r1=r1)
    price_y_per_x0 = amm.marginal_price_t1_per_t0(state0)

    out_dir = PROJECT_ROOT / "analysis_outputs" / cfg.pair_name
    out_dir.mkdir(parents=True, exist_ok=True)

    return RuntimeCtx(
        pair_name=cfg.pair_name,
        side=side,
        out_dir=out_dir,
        amm=amm,
        state0=state0,
        hist=hist,
        price_y_per_x0=price_y_per_x0,
        token0_decimals=int(pair_cfg.token0.decimals),
        token1_decimals=int(pair_cfg.token1.decimals),
        token0_symbol=str(pair_cfg.token0.symbol),
        token1_symbol=str(pair_cfg.token1.symbol),
    )


# ========= Internal: cost denomination parsing (direction-sensitive) =========

@dataclass(frozen=True)
class CostProfile:
    two_b_in_raw: Decimal          # Two-leg cost (input-side raw)
    gas_in_raw: Decimal            # Victim per-trade gas (input-side raw)
    price_out_per_in: Decimal      # Output/Input price (raw_out/raw_in) direction-sensitive


def _idx_of_denom(denom: str, side: Side) -> int:
    d = denom.strip().upper()
    if d in ("TOKEN_IN", "IN", "INPUT"):
        return 0 if side == Side.SELL_T0_FOR_T1 else 1
    if d in ("TOKEN_OUT", "OUT", "OUTPUT"):
        return 1 if side == Side.SELL_T0_FOR_T1 else 0
    if d == "TOKEN0":
        return 0
    if d == "TOKEN1":
        return 1
    raise ValueError(f"Unknown denomination: {denom}")


def _raw_convert(amount_raw: Decimal, from_idx: int, to_idx: int, price_y_per_x0: Decimal) -> Decimal:
    """token_i raw → token_j raw; uses pool marginal price (raw1/raw0)."""
    if from_idx == to_idx:
        return amount_raw
    if from_idx == 0 and to_idx == 1:
        return amount_raw * price_y_per_x0
    if from_idx == 1 and to_idx == 0:
        return amount_raw / price_y_per_x0 if price_y_per_x0 > 0 else Decimal("Infinity")
    raise RuntimeError("Impossible branch")


def resolve_cost_profile(ctx: RuntimeCtx) -> CostProfile:
    """
    Read 2b/gas denomination and values from .env, convert them into "input-side raw units",
    and return direction-sensitive output/input price.
    """
    # Direction-sensitive output/input price
    if ctx.side == Side.SELL_T0_FOR_T1:
        price_out_per_in = ctx.price_y_per_x0  # raw1/raw0
        in_idx = 0
    else:
        price_out_per_in = (Decimal("1") / ctx.price_y_per_x0) if ctx.price_y_per_x0 > 0 else Decimal("Infinity")
        in_idx = 1

    # Read .env
    denom_b = os.getenv("ATTACKER_2B_DENOM", "TOKEN_IN")
    val_b   = Decimal(os.getenv("ATTACKER_2B_IN", "8"))  # e.g. USDC case: 8 USDC = two-leg total
    denom_g = os.getenv("VICTIM_GAS_PER_SWAP_DENOM", "TOKEN_IN")
    val_g   = Decimal(os.getenv("VICTIM_GAS_PER_SWAP_IN", "2"))

    # Token decimals
    dec0, dec1 = ctx.token0_decimals, ctx.token1_decimals

    def to_raw_for_idx(amount_human: Decimal, token_idx: int) -> Decimal:
        dec = dec0 if token_idx == 0 else dec1
        return to_raw(amount_human, dec)

    # 2b: convert from its denom to raw, then to input-side raw
    idx_b = _idx_of_denom(denom_b, ctx.side)
    two_b_raw_in_denom = to_raw_for_idx(val_b, idx_b)
    two_b_in_raw = _raw_convert(two_b_raw_in_denom, idx_b, in_idx, ctx.price_y_per_x0)

    # gas: same logic
    idx_g = _idx_of_denom(denom_g, ctx.side)
    gas_raw_in_denom = to_raw_for_idx(val_g, idx_g)
    gas_in_raw = _raw_convert(gas_raw_in_denom, idx_g, in_idx, ctx.price_y_per_x0)

    return CostProfile(
        two_b_in_raw=two_b_in_raw,
        gas_in_raw=gas_in_raw,
        price_out_per_in=price_out_per_in
    )


# ========= Core: generate heatmap =========

def generate_profit_surface(
    # Build context: if not passed, will auto-read from .env/settings/pairs.yaml/DB
    ctx: RuntimeCtx | None = None,
    # Grid range (log-spaced)
    xfrac_min: float = 1e-3,    # ε_min = Δx/x0
    xfrac_max: float = 1e-1,    # ε_max
    n_x: int = 100,
    s_min: float = 1e-6,        # s_min (slippage)
    s_max: float = 1e-2,        # s_max
    n_s: int = 120,
    # Search precision (trade-off between plot density and runtime)
    coarse_steps: int = 200,
    refine_steps: int = 60,
    # Colorbar unit: True=human units [X]; False=raw
    profit_in_human: bool = True,
    # Placeholder for non-positive profit (for LogNorm)
    vmin_pos: float = 1e-6,
) -> Dict[str, str]:
    """
    Returns: {"csv": <path>, "png": <path>}
    """
    if ctx is None:
        ctx = build_runtime_ctx()

    amm = ctx.amm
    state0 = ctx.state0
    side = ctx.side
    est = SandwichProfitEstimator(amm)
    cost = resolve_cost_profile(ctx)

    # Input-side reserves x0 (raw)
    x0_in = state0.r0 if side == Side.SELL_T0_FOR_T1 else state0.r1
    if x0_in <= 0:
        raise RuntimeError("Initial reserve is 0, cannot plot")

    # Input-side decimals (for raw→human)
    t_in_decimals = ctx.token0_decimals if side == Side.SELL_T0_FOR_T1 else ctx.token1_decimals

    # Log-spaced grid
    x_fracs = np.logspace(np.log10(xfrac_min), np.log10(xfrac_max), n_x)
    s_vals  = np.logspace(np.log10(s_min),    np.log10(s_max),    n_s)

    Z = np.zeros((n_s, n_x), dtype=float)
    rows_csv: List[Dict[str, Any]] = []

    for i_s, s_float in enumerate(s_vals):
        s_dec = Decimal(str(s_float))
        for j_x, frac in enumerate(x_fracs):
            v_in_raw = (Decimal(str(frac)) * x0_in).quantize(Decimal("1"), rounding=ROUND_DOWN)
            if v_in_raw <= 0:
                Z[i_s, j_x] = vmin_pos
                rows_csv.append({"s": s_float, "x_frac": frac, "profit_in": 0.0})
                continue

            res = est.best_front_run_size(
                state=state0,
                victim_amount_in=v_in_raw,
                side=side,
                slippage_user=s_dec,
                two_b_in_token_in=cost.two_b_in_raw,
                coarse_steps=coarse_steps,
                refine_steps=refine_steps
            )
            p_raw = res.net_profit  # in "input-side token raw"

            if p_raw <= 0:
                z = vmin_pos
                p_out = 0.0
            else:
                p_out = float(from_raw(p_raw, t_in_decimals)) if profit_in_human else float(p_raw)
                z = max(p_out, vmin_pos)

            Z[i_s, j_x] = z
            rows_csv.append({"s": s_float, "x_frac": frac, "profit_in": p_out})

    # Save CSV
    csv_path = ctx.out_dir / "db_figH_profit_surface.csv"
    pd.DataFrame(rows_csv).to_csv(csv_path, index=False)

    # Plot (log-log axes + log colorbar)
    X, Y = np.meshgrid(x_fracs, s_vals)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    im = ax.pcolormesh(X, Y, Z, norm=LogNorm(vmin=vmin_pos, vmax=max(Z.max(), vmin_pos)), shading="auto")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"transaction size  $\varepsilon=\Delta x/x_0$")
    ax.set_ylabel(r"slippage  $s$")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("profit [X]" if profit_in_human else "profit [X_raw]")

    # Optional: contour (e.g., profit=1 X)
    try:
        level = 1.0 if profit_in_human else float(Decimal(10) ** t_in_decimals)
        cs = ax.contour(X, Y, Z, levels=[level], linewidths=0.8, colors="white")
        ax.clabel(cs, fmt="profit=1", inline=True, fontsize=8)
    except Exception:
        pass

    fig.tight_layout()
    png_path = ctx.out_dir / "db_figH_profit_surface.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    return {"csv": str(csv_path), "png": str(png_path)}


# ========= Direct execution: read .env / settings.toml, output plot =========
if __name__ == "__main__":
    ctx = build_runtime_ctx()
    out = generate_profit_surface(ctx)
    print("[OK] CSV:", out["csv"])
    print("[OK] PNG:", out["png"])
