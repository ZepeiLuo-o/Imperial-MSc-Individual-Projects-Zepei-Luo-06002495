from __future__ import annotations
from decimal import Decimal, getcontext

getcontext().prec = 28

def to_raw(amount_human, decimals: int) -> Decimal:
    """
    Convert human-readable units (e.g., 1.23 USDC) to raw (integer precision domain).
    Supports str/float/Decimal input; returns Decimal.
    """
    x = Decimal(str(amount_human))
    scale = Decimal(10) ** decimals
    return (x * scale).quantize(Decimal('1'))  # round to nearest integer; use ROUND_DOWN if truncation is needed

def from_raw(amount_raw, decimals: int) -> Decimal:
    """
    Convert raw → human, preserving high precision.
    """
    x = Decimal(str(amount_raw))
    scale = Decimal(10) ** decimals
    return x / scale
