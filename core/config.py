# final_project/core/config.py
from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal, getcontext
from pathlib import Path
from typing import Optional, Dict, Any
import os

from dotenv import load_dotenv, find_dotenv
import tomli

getcontext().prec = 28

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# --------- data classes ---------

@dataclass(frozen=True)
class DBConfig:
    """Database connection config. `url` is a full DSN (e.g., postgresql://user:pwd@host:5432/db)."""
    url: str


@dataclass(frozen=True)
class Topics:
    """Event topics used by the data layer (lowercased hex)."""
    sync_topic_univ2: str


@dataclass(frozen=True)
class Defaults:
    """
    Application defaults (can be overridden via .env).

    Fields
    ------
    history_window : int
        Number of blocks to use for the historical inter-block model window.
    s_uni : Decimal
        Baseline slippage (e.g., for Uniswap UI comparison or fallback).
    attacker_2b_in : Decimal
        Attacker two-leg fixed cost in victim input token units.
    victim_gas_per_swap_in : Decimal
        Victim's own gas cost per swap, in victim input token units.
    max_chunks : int
        Cap on dynamic splitting chunks.
    tol : Decimal
        Tolerance for binary search & rounding granularity in splitting.
    coarse_steps : int
        Coarse grid steps for profit search (guard).
    refine_steps : int
        Ternary refinement iterations for profit search (guard).
    """
    history_window: int
    s_uni: Decimal
    attacker_2b_in: Decimal
    victim_gas_per_swap_in: Decimal
    max_chunks: int
    tol: Decimal
    coarse_steps: int
    refine_steps: int


@dataclass(frozen=True)
class AppConfig:
    """Aggregated application config."""
    db: DBConfig
    topics: Topics
    defaults: Defaults
    pair_name: str


# --------- loaders / helpers ---------

def _load_toml(path: Path) -> Dict[str, Any]:
    """Load a TOML file (binary mode for tomli) and return it as a dict."""
    with path.open("rb") as f:
        return tomli.load(f)


def _to_decimal(x: Any) -> Decimal:
    """
    Normalize to Decimal using string round-trip to avoid float artifacts.
    Accepts Decimal/int/float/str.
    """
    return x if isinstance(x, Decimal) else Decimal(str(x))


def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    """Read an environment variable, return `default` if missing."""
    v = os.getenv(key)
    return v if v is not None else default


def _compose_db_url_from_parts() -> Optional[str]:
    """
    Compose DATABASE_URL from individual DB_* env vars if DATABASE_URL is not provided.

    Expected parts:
      DB_USER, DB_PASSWORD, DB_HOST, DB_PORT, DB_NAME
    """
    parts = {k: _env(k) for k in ("DB_USER", "DB_PASSWORD", "DB_HOST", "DB_PORT", "DB_NAME")}
    if any(v is None for v in parts.values()):
        return None
    return (
        f"postgresql://{parts['DB_USER']}:{parts['DB_PASSWORD']}"
        f"@{parts['DB_HOST']}:{parts['DB_PORT']}/{parts['DB_NAME']}"
    )


def load_config() -> AppConfig:
    """
    Load the application configuration in the following order:

      1) Load `.env` if present (finds nearest via `find_dotenv(usecwd=True)`).
      2) Parse `configs/settings.toml` for structured defaults.
      3) Build `topics` from TOML (lowercased).
      4) Build `defaults` from TOML, allowing .env to override each field.
      5) Resolve `pair_name` from env (default: "USDC-WETH-UNI-V2").
      6) Resolve database URL:
           - Prefer `DATABASE_URL` from env.
           - Otherwise try composing from DB_* env parts.
           - Raise if neither is available.

    Returns
    -------
    AppConfig
        Immutable configuration object with all pieces resolved.
    """
    # 1) Load .env (if present).
    load_dotenv(find_dotenv(usecwd=True))

    # 2) Read settings.toml (required).
    settings_path = PROJECT_ROOT / "configs" / "settings.toml"
    if not settings_path.exists():
        raise FileNotFoundError(f"settings.toml not found at {settings_path}")
    t = _load_toml(settings_path)

    # 3) Topics (lowercased).
    topics = Topics(
        sync_topic_univ2=str(t["topics"]["sync_topic_univ2"]).lower()
    )

    # 4) Defaults with .env overrides.
    d = t["defaults"]
    defaults = Defaults(
        history_window=int(_env("HISTORY_WINDOW", str(d["history_window"]))),
        s_uni=_to_decimal(_env("S_UNI", str(d["s_uni"]))),
        attacker_2b_in=_to_decimal(_env("ATTACKER_2B_IN", str(d["attacker_2b_in"]))),
        victim_gas_per_swap_in=_to_decimal(_env("VICTIM_GAS_PER_SWAP_IN", str(d["victim_gas_per_swap_in"]))),
        max_chunks=int(_env("MAX_CHUNKS", str(d["max_chunks"]))),
        tol=_to_decimal(_env("TOL", str(d["tol"]))),
        coarse_steps=int(_env("COARSE_STEPS", str(d["coarse_steps"]))),
        refine_steps=int(_env("REFINE_STEPS", str(d["refine_steps"]))),
    )

    # 5) Pair name (defaults to a common pool if not set).
    pair_name = _env("PAIR_NAME", "USDC-WETH-UNI-V2")

    # 6) Database URL resolution.
    db_url = _env("DATABASE_URL")
    if not db_url:
        db_url = _compose_db_url_from_parts()
    if not db_url:
        raise RuntimeError(
            "DATABASE_URL is not set and could not be composed from DB_* env vars. "
            "Please configure it in your .env."
        )

    db = DBConfig(url=db_url)

    return AppConfig(db=db, topics=topics, defaults=defaults, pair_name=pair_name)
