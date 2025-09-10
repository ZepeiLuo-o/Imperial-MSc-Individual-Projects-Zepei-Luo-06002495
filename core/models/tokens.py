from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal, getcontext
from typing import Optional

getcontext().prec = 28

@dataclass(frozen=True)
class TokenMeta:
    """
    Metadata for a single ERC-20 token.

    Fields:
      - symbol   : Human-friendly name.
      - decimals : On-chain decimal precision; drives raw <-> human conversions.
      - address  : Optional contract address; can be omitted for tests or non-EVM chains.
    """
    symbol: str
    decimals: int
    address: Optional[str] = None

    def __post_init__(self):
        if not self.symbol:
            raise ValueError("symbol must be non-empty")
        if self.decimals < 0 or self.decimals > 36:
            raise ValueError(f"invalid decimals: {self.decimals}")


@dataclass(frozen=True)
class PairConfig:
    """
    Static pair configuration (typically loaded from pairs.yaml).

    Fields:
      - name       : Human-readable pool identifier.
      - chain_id   : EVM chain id where this pool lives (e.g., 1 for Ethereum).
      - dex        : Adapter key (e.g., 'uniswap_v2', 'curve').
      - invariant  : Pricing invariant ('cpmm', 'stableswap', etc.).
      - address    : Pool contract address.
      - token0/1   : Constituent token metadata.
      - fee_rate   : LP fee as a Decimal fraction (e.g., 0.003 for 30 bps).
      - alpha_pool : Safety margin applied to s_a (attack-cost bound).
      - gamma      : Volatility amplifier applied to s_r (rejection-cost bound).
      - s_max_cap  : Optional hard cap for final slippage s* (Decimal fraction).
    """
    name: str
    chain_id: int
    dex: str
    invariant: str
    address: str
    token0: TokenMeta
    token1: TokenMeta
    fee_rate: Decimal
    alpha_pool: Decimal
    gamma: Decimal
    s_max_cap: Optional[Decimal] = None

    def __post_init__(self):
        if not self.name:
            raise ValueError("name must be non-empty")
        if self.chain_id <= 0:
            raise ValueError(f"invalid chain_id: {self.chain_id}")
        if not self.dex:
            raise ValueError("dex must be non-empty")
        if not self.invariant:
            raise ValueError("invariant must be non-empty")
        if not self.address:
            raise ValueError("address must be non-empty")

        # Fee must be in [0, 1); typical values: 0.003 (30 bps), 0.0004 (4 bps).
        if self.fee_rate < Decimal("0") or self.fee_rate >= Decimal("1"):
            raise ValueError(f"fee_rate out of range [0,1): {self.fee_rate}")

        # Strategy knobs: alpha_pool > 0, gamma >= 0.
        if self.alpha_pool <= Decimal("0"):
            raise ValueError(f"alpha_pool must be > 0, got {self.alpha_pool}")
        if self.gamma < Decimal("0"):
            raise ValueError(f"gamma must be >= 0, got {self.gamma}")

        # Optional slippage cap must be (0, 1] if provided.
        if self.s_max_cap is not None:
            if self.s_max_cap <= Decimal("0") or self.s_max_cap > Decimal("1"):
                raise ValueError(f"s_max_cap must be in (0,1], got {self.s_max_cap}")
            

@dataclass(frozen=True)
class PoolState:
    """
    Dynamic pool state (typically read from on-chain events).

    Fields:
      - r0, r1 : Current reserves for token0 and token1 respectively (raw units, not humanized).

    Methods:
      - price_t1_per_t0() : Returns the mid price (token1 per token0) as Decimal.
                            Returns 0 if r0 == 0 to avoid DivisionByZero upstream.
    """
    r0: Decimal
    r1: Decimal

    def __post_init__(self):
        if self.r0 < 0 or self.r1 < 0:
            raise ValueError(f"reserves must be non-negative, got r0={self.r0}, r1={self.r1}")

    def price_t1_per_t0(self) -> Decimal:
        # Guard against r0 == 0; callers may decide to special-case zero-liquidity scenarios.
        return self.r1 / self.r0 if self.r0 != 0 else Decimal("0")