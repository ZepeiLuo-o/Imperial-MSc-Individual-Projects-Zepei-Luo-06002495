# scripts/ingest_data.py (Version 3)
import os
import sys
import pandas as pd
from sqlalchemy import create_engine
from io import StringIO
from tqdm import tqdm
import time

# --- Script Setup ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from athena_backend.config import config
from athena_backend.models import Base

# --- CONFIGURATION ---
DATA_DIRECTORY_ROOT = 'E:\\1_ic_final_project\\4' # <-- 确认这是你的正确路径
DAYS_TO_PROCESS = ['4', '5']

# Maps table names in the database to the CSV filenames
TABLE_FILE_MAP = {
    'blocks': 'ethereum__blocks.csv',
    'transactions': 'ethereum__transactions.csv',
    'logs': 'ethereum__logs.csv',
    'erc20_transfers': 'ethereum__erc20_transfers.csv',
    'traces': 'ethereum__traces.csv',
}

# Maps database columns to the columns found in the CSV files.
COLUMN_MAPPING = {
    'blocks': ['block_number', 'block_hash', 'parent_hash', 'author', 'state_root', 'transactions_root', 'receipts_root', 'gas_used', 'gas_limit', 'timestamp', 'difficulty', 'total_difficulty_f64', 'size', 'base_fee_per_gas'],
    'transactions': ['transaction_hash', 'block_number', 'transaction_index', 'nonce', 'from_address', 'to_address', 'value_f64', 'input', 'gas_limit', 'gas_used', 'gas_price', 'success', 'timestamp'],
    'logs': ['log_index', 'transaction_hash', 'block_number', 'address', 'topic0', 'topic1', 'topic2', 'topic3', 'data'],
    'erc20_transfers': ['log_index', 'transaction_hash', 'erc20', 'from_address', 'to_address', 'value_f64', 'block_number'],
    'traces': ['block_number', 'transaction_hash', 'transaction_index', 'from_address', 'to_address', 'value', 'input', 'output', 'trace_type', 'call_type', 'reward_type', 'gas', 'gas_used', 'subtraces', 'trace_address', 'error', 'status', 'trace_id'],
}

def ingest_data_for_file(filepath: str, table_name: str, engine):
    if not os.path.exists(filepath): return

    print(f"    - Processing file: {os.path.basename(filepath)}")
    conn = engine.raw_connection()
    try:
        cursor = conn.cursor()
        chunk_size = 100000 if table_name == 'traces' else 50000
        chunk_iterator = pd.read_csv(filepath, chunksize=chunk_size, low_memory=False, on_bad_lines='warn')
        
        db_columns = COLUMN_MAPPING[table_name]

        for chunk in chunk_iterator:
            # --- FIX FOR DATA TYPES ---
            # Convert timestamp to datetime
            if 'timestamp' in chunk.columns:
                chunk['timestamp'] = pd.to_datetime(chunk['timestamp'], unit='s', errors='coerce')
            
            # Convert numeric columns that might be read as float/object to nullable integers
            int_cols = ['gas', 'gas_used', 'status', 'subtraces', 'transaction_index']
            for col in int_cols:
                if col in chunk.columns:
                    chunk[col] = pd.to_numeric(chunk[col], errors='coerce').astype('Int64')
            
            # Convert value columns to numeric, coercing errors
            if 'value' in chunk.columns:
                chunk['value'] = pd.to_numeric(chunk['value'], errors='coerce').fillna(0)
            
            chunk_to_load = chunk[[col for col in db_columns if col in chunk.columns]]
            
            buffer = StringIO(); chunk_to_load.to_csv(buffer, index=False, header=False, sep='\t', na_rep='\\N')
            buffer.seek(0)
            
            sql_command = f"COPY {table_name} ({','.join(chunk_to_load.columns)}) FROM STDIN WITH (FORMAT CSV, DELIMITER E'\\t', NULL '\\N')"
            cursor.copy_expert(sql=sql_command, file=buffer)

        conn.commit()
        print(f"    - ✅ Successfully loaded into '{table_name}' table.")
    except Exception as e:
        conn.rollback()
        print(f"\n    [ERROR] Failed to load {os.path.basename(filepath)} into '{table_name}'.\n    Details: {e}\n")
    finally:
        conn.close()

def main():
    print("--- Starting Project Athena Data Ingestion (v5 - Cleaning Fix) ---")
    start_time = time.time()
    try:
        engine = create_engine(config.DATABASE_URI)
        print("Database connection successful.")
    except Exception as e: print(f"Error connecting to database: {e}"); return

    if not os.path.exists(DATA_DIRECTORY_ROOT): print(f"FATAL ERROR: Root data directory not found: {DATA_DIRECTORY_ROOT}"); return
    
    day_directories = DAYS_TO_PROCESS if DAYS_TO_PROCESS else sorted([d for d in os.listdir(DATA_DIRECTORY_ROOT) if os.path.isdir(os.path.join(DATA_DIRECTORY_ROOT, d))], key=int)
    print(f"Processing specified sample days: {day_directories}")
    
    for day in tqdm(day_directories, desc="Total Progress (Days)"):
        day_path = os.path.join(DATA_DIRECTORY_ROOT, str(day))
        print(f"\n--- Processing Day {day} ---")
        for table_name, filename in TABLE_FILE_MAP.items():
            # if table_name != 'traces': continue # Remove this line to ingest all tables again
            filepath = os.path.join(day_path, filename)
            ingest_data_for_file(filepath, table_name, engine)
            
    end_time = time.time(); print(f"\n--- Ingestion Complete ---\nTotal time taken: {((end_time - start_time) / 60):.2f} minutes.")

if __name__ == "__main__":
    main()