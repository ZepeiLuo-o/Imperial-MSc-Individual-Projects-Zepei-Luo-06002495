from __future__ import annotations
from typing import Dict, List
from dataclasses import dataclass
from decimal import Decimal, getcontext
import os
import yaml  

from core.models.tokens import TokenMeta, PairConfig
from core.data.registry_helper import _bps_to_rate, _to_decimal

getcontext().prec = 28

# --------- in-memory registry ---------
@dataclass
class PairRegistry:
    """
    In-memory registry of configured pools (pairs).

    Structure:
      - by_name   : Dict[str, PairConfig]      # lookup by human-readable name
      - by_address: Dict[str, PairConfig]      # lookup by pool address (lowercased)

    Responsibilities:
      - Load YAML config into strongly-typed dataclasses (TokenMeta, PairConfig).
      - Perform basic validation and unit conversions (bps -> Decimal rate).
      - Provide simple query interfaces (by name / by address).
    """
    by_name: Dict[str, PairConfig]
    by_address: Dict[str, PairConfig]

    @classmethod
    def from_yaml(cls, path: str) -> "PairRegistry":    # need from __future__ import annotations
        """
        Load pairs from a YAML file and build an indexed registry.

        Behavior:
          - Validates presence and types of the required top-level fields.
          - Normalizes addresses to lowercase (case-insensitive matching).
          - Converts fee_rate_bps -> fee_rate (Decimal fraction).
          - Applies default strategy parameters if missing:
              alpha_pool (default '1.0'), gamma (default '0.5'), s_max_cap (optional).
          - De-duplicates by both name and address; duplicates raise ValueError.

        Raises:
          - FileNotFoundError  : If `path` does not exist.
          - ValueError         : If YAML structure is invalid or entries are malformed.
          - KeyError           : If a required key is missing in a given pair item.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"pairs.yaml not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            try:
                data = yaml.safe_load(f)
            except yaml.YAMLError as e:
                raise ValueError(f"YAML parse error: {e}") from e

        pairs_raw = data.get("pairs", [])
        if not isinstance(pairs_raw, list) or len(pairs_raw) == 0:
            raise ValueError("No valid `pairs` list found in pairs.yaml")

        by_name: Dict[str, PairConfig] = {}
        by_addr: Dict[str, PairConfig] = {}

        for idx, p in enumerate(pairs_raw):
            try:
                # --- required fields ---
                name = str(p["name"])
                chain_id = int(p["chain_id"])
                dex = str(p["dex"])
                invariant = str(p["invariant"])
                address = str(p["address"]).lower()  # normalize to lowercase

                # --- token metas ---
                t0_raw = p["token0"]
                t1_raw = p["token1"]
                token0 = TokenMeta(
                    symbol=str(t0_raw["symbol"]),
                    decimals=int(t0_raw["decimals"]),
                    address=str(t0_raw["address"]) if "address" in t0_raw and t0_raw["address"] else None,
                )
                token1 = TokenMeta(
                    symbol=str(t1_raw["symbol"]),
                    decimals=int(t1_raw["decimals"]),
                    address=str(t1_raw["address"]) if "address" in t1_raw and t1_raw["address"] else None,
                )

                # --- fee: bps -> rate ---
                fee_rate_bps = int(p["fee_rate_bps"])
                fee_rate = _bps_to_rate(fee_rate_bps)

                # --- strategy knobs (defaults if omitted) ---
                alpha_pool = _to_decimal(p.get("alpha_pool", "1.0"))
                gamma = _to_decimal(p.get("gamma", "0.5"))
                s_max_cap = _to_decimal(p["s_max_cap"]) if "s_max_cap" in p and p["s_max_cap"] is not None else None

                # --- build typed config ---
                cfg = PairConfig(
                    name=name,
                    chain_id=chain_id,
                    dex=dex,
                    invariant=invariant,
                    address=address,
                    token0=token0,
                    token1=token1,
                    fee_rate=fee_rate,
                    alpha_pool=alpha_pool,
                    gamma=gamma,
                    s_max_cap=s_max_cap,
                )

                # --- index; reject duplicates explicitly ---
                if name in by_name:
                    raise ValueError(f"Duplicate pair `name`: {name}")
                if address in by_addr:
                    raise ValueError(f"Duplicate pair `address`: {address}")

                by_name[name] = cfg
                by_addr[address] = cfg

            except KeyError as e:
                # Surface which item failed and which field is missing.
                raise ValueError(f"pairs.yaml item #{idx} missing field: {e}") from e
            except (TypeError, ValueError) as e:
                # Attach context about which item failed to help debugging.
                raise ValueError(f"pairs.yaml item #{idx} invalid: {e}") from e

        return cls(by_name=by_name, by_address=by_addr)

    # --------- query interfaces ---------
    def get_by_name(self, name: str) -> PairConfig:
        """
        Fetch a pair by its human-readable name.

        Raises:
          - KeyError if not found.
        """
        if name not in self.by_name:
            raise KeyError(f"pair not found by name: {name}")
        return self.by_name[name]

    def get_by_address(self, address: str) -> PairConfig:
        """
        Fetch a pair by its pool contract address (case-insensitive).

        Raises:
          - KeyError if not found.
        """
        addr = address.lower()
        if addr not in self.by_address:
            raise KeyError(f"pair not found by address: {address}")
        return self.by_address[addr]

    def list_names(self) -> List[str]:
        """Return sorted list of all registered pair names."""
        return sorted(self.by_name.keys())

    # def debug_dump(self) -> List[dict]:
    #     """
    #     Lightweight view for logging/inspection without exposing dataclass internals.
    #     NOT for business logic; use typed objects (PairConfig) there.
    #     """
    #     out: List[dict] = []
    #     for n, c in self.by_name.items():
    #         out.append({
    #             "name": n,
    #             "address": c.address,
    #             "dex": c.dex,
    #             "invariant": c.invariant,
    #             "token0": f"{c.token0.symbol}/{c.token0.decimals}",
    #             "token1": f"{c.token1.symbol}/{c.token1.decimals}",
    #             "fee_rate": str(c.fee_rate),
    #             "alpha_pool": str(c.alpha_pool),
    #             "gamma": str(c.gamma),
    #             "s_max_cap": str(c.s_max_cap) if c.s_max_cap is not None else None,
    #         })
    #     return out