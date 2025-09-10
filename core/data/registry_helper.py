from decimal import Decimal, getcontext

getcontext().prec = 28

def _bps_to_rate(bps: int) -> Decimal:
    """
    Convert basis points (bps) to a Decimal fraction.

    Example:
      30 bps -> Decimal('0.003')
      4  bps -> Decimal('0.0004')
    """
    if bps < 0 or bps > 100_000:
        raise ValueError(f"fee_rate_bps out of allowed range: {bps}")
    return Decimal(bps) / Decimal(10_000)


def _to_decimal(x) -> Decimal:
    """
    Normalize input into Decimal with string round-trip to avoid float artifacts.
    Accepts Decimal/int/str/float — prefer str in configs to be explicit.
    """
    return x if isinstance(x, Decimal) else Decimal(str(x))
