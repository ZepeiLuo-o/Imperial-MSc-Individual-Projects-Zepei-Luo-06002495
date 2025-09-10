from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal, getcontext
from pathlib import Path
from typing import List, Dict, Any, Tuple
import os, sys

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)
from core.config import load_config, PROJECT_ROOT
from core.data.registry import PairRegistry
from core.data.db_repository import DBRepository
from core.invariants.factory import make_invariant_model
from core.invariants.base import Side
from core.models.tokens import PoolState
from core.slippage.history_fit import InterBlockSlippageModel
from core.slippage.policy import SlippagePolicy
from core.utils.units import to_raw

getcontext().prec = 28

@dataclass(frozen=True)
class AnalysisContext:
    pair_name: str
    side: Side
    amm: any
    hist: InterBlockSlippageModel
    policy: SlippagePolicy
    state0: PoolState
    price_y_per_x0: Decimal
    # token metadata
    token0_decimals: int
    token1_decimals: int
    token0_symbol: str
    token1_symbol: str
    # scale (human/raw)
    deltas_human: List[Decimal]
    deltas_raw: List[Decimal]
    # output directory (archived by pool)
    out_dir: Path

@dataclass(frozen=True)
class CostProfile:
    """
    Cost profile (all expressed in "input side raw units"; then folded to the output side using price_out_per_in).
    """
    two_b_in_raw: Decimal
    gas_in_raw: Decimal
    price_out_per_in: Decimal  # raw_out / raw_in (direction-sensitive)

def _read_side_from_env(default: Side) -> Side:
    s = os.getenv("TRADE_SIDE")
    if not s:
        return default
    s = s.strip().upper()
    try:
        return Side[s]
    except KeyError:
        raise ValueError(f"TRADE_SIDE invalid: {s}. Allowed: SELL_T0_FOR_T1 / SELL_T1_FOR_T0")

def build_context(
    deltas_human: List[Decimal] | None = None,
    side_default: Side = Side.SELL_T0_FOR_T1
) -> AnalysisContext:
    cfg = load_config()

    # 1) Pair/AMM
    pairs_path = PROJECT_ROOT / "configs" / "pairs.yaml"
    reg = PairRegistry.from_yaml(str(pairs_path))
    pair_cfg = reg.get_by_name(cfg.pair_name)
    amm = make_invariant_model(pair_cfg)

    # 2) Trade direction (can be overridden by .env)
    side = _read_side_from_env(side_default)

    # 3) DB session
    engine = create_engine(cfg.db.url)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()

    # 4) History → InterBlockSlippageModel
    repo = DBRepository(session=session, sync_topic=cfg.topics.sync_topic_univ2)
    sync_rows = repo.fetch_sync_rows_v2(pair_cfg.address, limit_records=cfg.defaults.history_window)
    if not sync_rows:
        raise RuntimeError(f"No Sync events read: {pair_cfg.name}")
    eob_rows = repo.end_of_block_states(sync_rows)
    prices = repo.end_of_block_prices(eob_rows)
    hist = InterBlockSlippageModel.from_prices(prices)

    # 5) Latest reserves
    latest = repo.fetch_latest_reserves_v2(pair_cfg.address)
    if not latest:
        raise RuntimeError("Unable to get latest reserves")
    r0, r1 = latest
    state0 = PoolState(r0=r0, r1=r1)
    price_y_per_x0 = amm.marginal_price_t1_per_t0(state0)  # raw1/raw0

    # 6) Metadata
    t0d = int(pair_cfg.token0.decimals)
    t1d = int(pair_cfg.token1.decimals)
    t0s = str(pair_cfg.token0.symbol)
    t1s = str(pair_cfg.token1.symbol)

    # 7) Scale and units
    if deltas_human is None:
        deltas_human = [Decimal("1000"), Decimal("5000"), Decimal("10000"),
                        Decimal("50000"), Decimal("100000"), Decimal("200000"), Decimal("500000")]
    # Decide "input side decimals" based on direction
    t_in_dec = t0d if side == Side.SELL_T0_FOR_T1 else t1d
    deltas_raw = [to_raw(x, t_in_dec) for x in deltas_human]

    # 8) Strategy
    policy = SlippagePolicy(alpha_pool=pair_cfg.alpha_pool, gamma=pair_cfg.gamma, s_cap=pair_cfg.s_max_cap)

    out_dir = PROJECT_ROOT / "analysis_outputs" / cfg.pair_name
    out_dir.mkdir(parents=True, exist_ok=True)

    return AnalysisContext(
        pair_name=cfg.pair_name,
        side=side,
        amm=amm,
        hist=hist,
        policy=policy,
        state0=state0,
        price_y_per_x0=price_y_per_x0,
        token0_decimals=t0d,
        token1_decimals=t1d,
        token0_symbol=t0s,
        token1_symbol=t1s,
        deltas_human=deltas_human,
        deltas_raw=deltas_raw,
        out_dir=out_dir,
    )

def resolve_cost_profile(ctx: AnalysisContext) -> CostProfile:
    """
    Read 2b/gas pricing units from .env, convert them to "input side raw units", and provide "output/input price".
    Allowed pricing units: TOKEN_IN / TOKEN_OUT / TOKEN0 / TOKEN1 (case-insensitive)
    """
    # Direction-sensitive "output/input price"
    if ctx.side == Side.SELL_T0_FOR_T1:
        price_out_per_in = ctx.price_y_per_x0           # raw1/raw0
        in_is_0, out_is_1 = True, True
    else:
        price_out_per_in = (Decimal("1") / ctx.price_y_per_x0) if ctx.price_y_per_x0 > 0 else Decimal("Infinity")
        in_is_0, out_is_1 = False, False

    denom_b = os.getenv("ATTACKER_2B_DENOM", "TOKEN_IN").strip().upper()
    amount_b = Decimal(os.getenv("ATTACKER_2B_IN", "8"))
    denom_g = os.getenv("VICTIM_GAS_PER_SWAP_DENOM", "TOKEN_IN").strip().upper()
    amount_g = Decimal(os.getenv("VICTIM_GAS_PER_SWAP_IN", "2"))

    def _idx_of(denom: str) -> int:
        if denom in ("TOKEN_IN", "IN", "INPUT"):
            return 0 if ctx.side == Side.SELL_T0_FOR_T1 else 1
        if denom in ("TOKEN_OUT", "OUT", "OUTPUT"):
            return 1 if ctx.side == Side.SELL_T0_FOR_T1 else 0
        if denom == "TOKEN0":
            return 0
        if denom == "TOKEN1":
            return 1
        raise ValueError(f"Unknown pricing unit: {denom}")

    def _dec_of_idx(i: int) -> int:
        return ctx.token0_decimals if i == 0 else ctx.token1_decimals

    def _raw_convert(amount_raw: Decimal, from_idx: int, to_idx: int) -> Decimal:
        # Use raw ratio: raw1/raw0 = price_y_per_x0
        if from_idx == to_idx:
            return amount_raw
        if from_idx == 0 and to_idx == 1:
            # token0 -> token1
            return amount_raw * ctx.price_y_per_x0
        if from_idx == 1 and to_idx == 0:
            # token1 -> token0
            return amount_raw / ctx.price_y_per_x0 if ctx.price_y_per_x0 > 0 else Decimal("Infinity")
        raise RuntimeError("Impossible branch")

    # 2b: convert "denom_b human units" → denom_b raw → input side raw
    idx_b = _idx_of(denom_b)
    two_b_raw_in_denom = to_raw(amount_b, _dec_of_idx(idx_b))
    two_b_in_raw = _raw_convert(two_b_raw_in_denom, idx_b, _idx_of("TOKEN_IN"))

    # gas: same logic
    idx_g = _idx_of(denom_g)
    gas_raw_in_denom = to_raw(amount_g, _dec_of_idx(idx_g))
    gas_in_raw = _raw_convert(gas_raw_in_denom, idx_g, _idx_of("TOKEN_IN"))

    return CostProfile(
        two_b_in_raw=two_b_in_raw,
        gas_in_raw=gas_in_raw,
        price_out_per_in=price_out_per_in
    )
