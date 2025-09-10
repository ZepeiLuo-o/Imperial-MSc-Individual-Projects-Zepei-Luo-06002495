from __future__ import annotations
from decimal import Decimal
from typing import Literal

from core.invariants.base import InvariantModel
from core.invariants.cpmm import CPMM
from core.models.tokens import PairConfig

def make_invariant_model(cfg: PairConfig) -> InvariantModel:
    """
    Return the corresponding AMM model based on PairConfig.invariant.
    - cpmm: Constant product (Uniswap V2)
    - stableswap: Stablecoin curve (placeholder, to be implemented later)
    - v3_approx: V3 concentrated liquidity approximation (placeholder, to be implemented later)
    """
    inv = cfg.invariant.lower()
    if inv == "cpmm":
        return CPMM(fee_rate=cfg.fee_rate)
    elif inv == "stableswap":
        # TODO: return Stableswap(...) (to be implemented later)
        raise NotImplementedError("stableswap invariant is not implemented yet")
    elif inv == "v3_approx":
        # TODO: return V3Approx(...) (to be implemented later)
        raise NotImplementedError("v3_approx invariant is not implemented yet")
    else:
        raise ValueError(f"unknown invariant: {cfg.invariant}")
