# athena_backend/models.py
from sqlalchemy import (create_engine, Column, Integer, String, BigInteger,
                        Numeric, Boolean, TIMESTAMP, Text, Index)
from sqlalchemy.ext.declarative import declarative_base

Base = declarative_base()

class Block(Base):
    __tablename__ = 'blocks'
    block_number = Column(BigInteger, primary_key=True)
    block_hash = Column(String, unique=True, index=True)
    parent_hash = Column(String, index=True)
    author = Column(String, index=True)
    state_root = Column(String)
    transactions_root = Column(String)
    receipts_root = Column(String)
    gas_used = Column(Integer)
    gas_limit = Column(Integer)
    timestamp = Column(TIMESTAMP, index=True)
    difficulty = Column(Numeric)
    total_difficulty_f64 = Column(Numeric)
    size = Column(Integer)
    base_fee_per_gas = Column(BigInteger)

class Transaction(Base):
    __tablename__ = 'transactions'
    transaction_hash = Column(String, primary_key=True)
    block_number = Column(BigInteger, index=True)
    transaction_index = Column(Integer)
    nonce = Column(Integer)
    from_address = Column(String, index=True)
    to_address = Column(String, index=True)
    value_f64 = Column(Numeric)
    input = Column(Text)
    gas_limit = Column(Integer)
    gas_used = Column(Integer)
    gas_price = Column(BigInteger)
    success = Column(Boolean)
    timestamp = Column(TIMESTAMP, index=True)
    __table_args__ = (Index('ix_transactions_block_number_tx_index', 'block_number', 'transaction_index'),)

class Log(Base):
    __tablename__ = 'logs'
    log_index = Column(Integer, primary_key=True)
    transaction_hash = Column(String, primary_key=True, index=True)
    block_number = Column(BigInteger, index=True)
    address = Column(String, index=True)
    topic0 = Column(String, index=True)
    topic1 = Column(String, index=True)
    topic2 = Column(String, index=True)
    topic3 = Column(String, index=True)
    data = Column(Text)

class ERC20Transfer(Base):
    __tablename__ = 'erc20_transfers'
    log_index = Column(Integer, primary_key=True)
    transaction_hash = Column(String, primary_key=True, index=True)
    erc20 = Column(String, index=True)
    from_address = Column(String, index=True)
    to_address = Column(String, index=True)
    value_f64 = Column(Numeric)
    block_number = Column(BigInteger, index=True)

class Trace(Base):
    __tablename__ = 'traces'
    trace_id = Column(String, primary_key=True)
    transaction_hash = Column(String, index=True)
    block_number = Column(BigInteger, index=True)
    transaction_index = Column(Integer)
    from_address = Column(String, index=True)
    to_address = Column(String, index=True)
    value = Column(Numeric)
    input = Column(Text)
    output = Column(Text)
    trace_type = Column(String, index=True)
    call_type = Column(String)
    reward_type = Column(String, nullable=True)
    gas = Column(BigInteger)
    gas_used = Column(BigInteger)
    subtraces = Column(Integer)
    trace_address = Column(String)
    error = Column(Text)
    status = Column(Integer)

    __table_args__ = (
        Index('ix_traces_block_tx_hash', 'block_number', 'transaction_hash'),
    )
