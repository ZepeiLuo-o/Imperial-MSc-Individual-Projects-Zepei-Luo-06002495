from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal, getcontext
from typing import Iterable, List

# Keep high precision consistent with the rest of the project.
getcontext().prec = 28


@dataclass
class InterBlockSlippageModel:
    """
    Fit a light-weight empirical model for *inter-block* price changes and use it to
    estimate slippage-related risk terms.

    Inputs
    ------
    You can build the model from:
      1) a sequence of prices p_t (Decimal/float) via `from_prices(...)`, or
      2) a sequence of absolute returns r_t = |p_t - p_{t-1}| / p_{t-1} via `from_returns(...)`.

    Stored Data
    -----------
    - r_series : List[Decimal]
        Absolute inter-block returns (non-negative).
    - _sorted  : List[Decimal]
        r_series sorted ascending; used for counting tails efficiently.
    - _n, _mean, _m2 :
        Welford's online statistics (count, mean, sum of squares of diffs) for variance/std.

    Provided Estimates
    ------------------
    - p_fail(s) :
        Empirical probability that next-block absolute return r exceeds a given slippage s:
          P(r > s). Uses optional Laplace/Beta smoothing to avoid 0 or 1 estimates.
    - total_slippage_given_fail(tau) :
        Conditional expectation E[r | r > tau].
    - excess_given_fail(s) :
        Conditional expectation of excess slippage above the user's tolerance:
          E[r - s | r > s].
    - std_beta() :
        Standard deviation of r (historical inter-block absolute returns).
    """

    # Raw absolute inter-block returns (non-negative Decimals).
    r_series: List[Decimal]
    # Cached / derived statistics
    _sorted: List[Decimal]
    _n: int
    _mean: Decimal
    _m2: Decimal  # sum of squares of deviations (for variance via Welford)

    # ------------------------------- constructors -------------------------------

    @classmethod
    def from_prices(cls, prices: Iterable[Decimal | float]) -> "InterBlockSlippageModel":
        """
        Build the model from a price sequence p_t by computing absolute returns:
          r_t = |p_t - p_{t-1}| / p_{t-1}  for t >= 1

        - Filters out non-positive prices.
        - Requires at least two valid prices to form one return observation.
        """
        it = [Decimal(str(x)) for x in prices]
        if len(it) < 2:
            raise ValueError("at least 2 prices are required to compute inter-block changes")
        r = []
        for i in range(1, len(it)):
            p0, p1 = it[i-1], it[i]
            if p0 <= 0 or p1 <= 0:
                continue
            r_i = (p1 - p0) / p0
            if r_i < 0:
                r_i = -r_i  # absolute return
            r.append(r_i)
        if not r:
            raise ValueError("no valid inter-block returns derived from prices")
        return cls._from_r(r)

    @classmethod
    def from_returns(cls, returns_abs: Iterable[Decimal | float]) -> "InterBlockSlippageModel":
        """
        Build the model directly from a sequence of absolute returns r_t (>= 0).
        The input is normalized to Decimal and negative values, if any, are flipped to positive.
        """
        r = [Decimal(str(x)) for x in returns_abs]
        if len(r) == 0:
            raise ValueError("returns_abs must be non-empty")
        return cls._from_r(r)

    @classmethod
    def _from_r(cls, r: List[Decimal]) -> "InterBlockSlippageModel":
        """
        Internal helper to finalize construction:
          - ensure non-negative returns,
          - prepare sorted copy for tail counting,
          - compute Welford statistics (mean/variance).
        """
        # Normalize: ensure all returns are non-negative (absolute values).
        r = [x if x >= 0 else -x for x in r]
        r_sorted = sorted(r)

        # Welford's online algorithm
        n = 0
        mean = Decimal("0")
        M2 = Decimal("0")
        for x in r:
            n += 1
            delta = x - mean
            mean += delta / Decimal(n)
            M2 += delta * (x - mean)

        return cls(r_series=r, _sorted=r_sorted, _n=n, _mean=mean, _m2=M2)

    # ------------------------------- estimators -------------------------------

    def p_fail(self, s: Decimal, smoothing: bool = False) -> Decimal:
        """
        Estimate failure probability p_fail(s) = P(r > s) empirically from r_series.

        Parameters
        ----------
        s : Decimal
            User's slippage tolerance. Commonly s ∈ [0, 1]; values > 1 are allowed
            but will typically produce 0 very quickly.
        smoothing : bool
            If True, apply Laplace/Beta smoothing: (k + 1) / (n + 2),
            where k is the number of samples with r > s and n is the sample size.
            This avoids returning exactly 0 or 1 on finite samples.

        Returns
        -------
        Decimal : Estimated probability P(r > s)
        """
        if self._n == 0:
            return Decimal("0")
        if s <= 0:
            # Count strictly positive moves for P(r > 0).
            k = sum(1 for x in self._sorted if x > 0)
        else:
            # Tail count: number of elements strictly greater than s.
            # Linear scan is sufficient for typical window sizes (O(n)).
            k = sum(1 for x in self._sorted if x > s)

        if smoothing:
            return (Decimal(k) + Decimal("1")) / (Decimal(self._n) + Decimal("2"))
        else:
            return Decimal(k) / Decimal(self._n)

    def total_slippage_given_fail(self, tau: Decimal) -> Decimal:
        """
        μ_total(τ) = E[R | R > τ], i.e., the average absolute return *conditional on failure*.

        Notes
        -----
        - If there is no tail (no observations > τ), returns 0.
        - This quantity is helpful when estimating the expected magnitude of price move
          given that a user's slippage tolerance τ was exceeded.
        """
        tail = [x for x in self.r_series if x > tau]
        if not tail:
            return Decimal("0")
        return sum(tail) / Decimal(len(tail))

    # not used in this work
    def excess_given_fail(self, s: Decimal) -> Decimal:
        """
        Conditional expected *excess* over the user's slippage s:

          E[r - s | r > s]

        Returns 0 if there are no observations exceeding s.
        """
        tail = [x - s for x in self.r_series if x > s]
        if not tail:
            return Decimal("0")
        # Average excess
        return sum(tail) / Decimal(len(tail))

    def std_beta(self) -> Decimal:
        """
        Standard deviation of absolute inter-block returns r.

        Returns
        -------
        Decimal
            sqrt(variance) if n >= 2, otherwise 0.
        """
        if self._n < 2:
            return Decimal("0")
        var = self._m2 / Decimal(self._n - 1)
        if var < 0:
            var = Decimal("0")

        return var ** Decimal("0.5")
