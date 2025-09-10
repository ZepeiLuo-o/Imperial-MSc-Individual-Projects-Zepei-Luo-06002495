# final_project/core/data/db_repository.py
from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal, getcontext
from typing import List, Optional, Tuple, Type

from sqlalchemy.orm import Session

getcontext().prec = 28


@dataclass
class SyncRow:
    """
    One decoded Sync log entry from a Uniswap V2-style pool.

    Fields
    ------
    block_number : int
        Block number where the Sync event was emitted.
    log_index : int
        Log index inside the block (used to order logs within the block).
    reserve0 : Decimal
        Reserve of token0 after the Sync (RAW units).
    reserve1 : Decimal
        Reserve of token1 after the Sync (RAW units).
    """
    block_number: int
    log_index: int
    reserve0: Decimal
    reserve1: Decimal


class DBRepository:
    """
    Repository for fetching and decoding V2 pool Sync events from a database.

    Responsibilities
    ----------------
    - Query logs table (Log model) for a given pool address + topic0.
    - Decode Sync event `data` into (reserve0, reserve1).
    - Provide helper utilities:
        * fetch_sync_rows_v2: raw rows → SyncRow list (ascending order).
        * end_of_block_states: compress multiple Syncs in a block to the last one.
        * end_of_block_prices: derive price series from end-of-block reserves.
        * fetch_latest_reserves_v2: get the most recent reserves.

    Construction
    ------------
    DBRepository(session, sync_topic, log_model=None)

    - session   : SQLAlchemy Session bound to your DB.
    - sync_topic: topic0 of the Sync event (hex string, lowercased).
    - log_model : optional Log ORM class. If omitted, tries to import `database.database_models.Log`.
                  If auto-import fails, user must supply their own log model.
    """

    def __init__(self, session: Session, sync_topic: str, log_model: Optional[Type] = None):
        self.session = session
        self.sync_topic = sync_topic.lower()
        if log_model is None:
            try:
                import os, sys
                current_dir = os.path.dirname(os.path.abspath(__file__))
                project_root = os.path.dirname(os.path.dirname(current_dir))
                sys.path.append(project_root)
                from database.database_models import Log as _Log
                self.Log = _Log
            except Exception as e:
                raise ImportError(
                    "Cannot auto-import Log model. Please provide explicitly via "
                    "DBRepository(session, sync_topic, log_model=YourLogClass)."
                )
        else:
            self.Log = log_model

    def fetch_sync_rows_v2(self, pool_address: str, limit_records: int = 5000) -> List[SyncRow]:
        """
        Fetch up to `limit_records` Sync logs for a given pool, ordered ascending by (block_number, log_index).

        Args
        ----
        pool_address : str
            Pool contract address (case-insensitive).
        limit_records : int
            Max number of logs to fetch.

        Returns
        -------
        List[SyncRow]
            Decoded reserve snapshots from Sync events.
        """
        addr = pool_address.lower()
        q = (
            self.session.query(self.Log.block_number, self.Log.log_index, self.Log.data)
            .filter(self.Log.address == addr, self.Log.topic0 == self.sync_topic)
            .order_by(self.Log.block_number.desc(), self.Log.log_index.desc())
            .limit(limit_records)
        )
        rows = q.all()
        if not rows:
            return []
        rows = list(reversed(rows))  # reverse to ascending
        out: List[SyncRow] = []
        for bn, li, data_hex in rows:
            try:
                r0, r1 = self._decode_sync_data(data_hex)
                if r0 > 0 and r1 > 0:
                    out.append(SyncRow(int(bn), int(li), r0, r1))
            except Exception:
                # Skip malformed entries
                continue
        return out

    @staticmethod
    def _decode_sync_data(data_hex: str) -> Tuple[Decimal, Decimal]:
        """
        Decode Sync event `data` (ABI-encoded reserves) into (reserve0, reserve1).

        - Expects data_hex as 128+ hex chars (two 32-byte words).
        - Returns Decimals for reserve0 and reserve1.
        """
        s = data_hex.strip()
        if s.startswith(("0x", "0X")):
            s = s[2:]
        if len(s) < 128:
            raise ValueError(f"sync data length invalid: {len(s)}")
        w0, w1 = s[0:64], s[64:128]
        r0_int, r1_int = int(w0, 16), int(w1, 16)
        return Decimal(r0_int), Decimal(r1_int)

    def end_of_block_states(self, sync_rows: List[SyncRow]) -> List[SyncRow]:
        """
        From a list of SyncRows, return the *last* Sync per block (highest log_index).

        Useful for constructing one reserve snapshot per block.

        Args
        ----
        sync_rows : List[SyncRow]

        Returns
        -------
        List[SyncRow] sorted by block_number ascending.
        """
        by_block = {}
        for r in sync_rows:
            k = r.block_number
            if k not in by_block or r.log_index > by_block[k].log_index:
                by_block[k] = r
        return [by_block[k] for k in sorted(by_block.keys())]

    def end_of_block_prices(self, eob_rows: List[SyncRow]) -> List[Decimal]:
        """
        Compute price series from end-of-block reserves.

        Price = reserve1 / reserve0 (assuming token0→token1 CPMM).
        Entries with reserve0 <= 0 are skipped.
        """
        prices: List[Decimal] = []
        for r in eob_rows:
            if r.reserve0 > 0:
                prices.append(r.reserve1 / r.reserve0)
        return prices

    def fetch_latest_reserves_v2(self, pool_address: str) -> Optional[Tuple[Decimal, Decimal]]:
        """
        Fetch the most recent reserves for a pool.

        Args
        ----
        pool_address : str
            Pool contract address.

        Returns
        -------
        (reserve0, reserve1) as Decimals, or None if no valid entry.
        """
        addr = pool_address.lower()
        q = (
            self.session.query(self.Log.block_number, self.Log.log_index, self.Log.data)
            .filter(self.Log.address == addr, self.Log.topic0 == self.sync_topic)
            .order_by(self.Log.block_number.desc(), self.Log.log_index.desc())
            .limit(1)
        )
        row = q.first()
        if not row:
            return None
        _, _, data_hex = row
        r0, r1 = self._decode_sync_data(data_hex)
        if r0 <= 0 or r1 <= 0:
            return None
        return (r0, r1)
