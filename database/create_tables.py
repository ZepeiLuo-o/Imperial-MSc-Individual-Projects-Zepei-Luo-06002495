# scripts/create_tables.py
import sys
import os

# This is a bit of a hack to make the script able to find the athena_backend package
# It adds the project's root directory to Python's path.
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from sqlalchemy import create_engine
from athena_backend.config import config
from athena_backend.models import Base

def main():
    """
    Connects to the database and creates all tables defined in models.py.
    """
    print("Connecting to the database...")
    try:
        engine = create_engine(config.DATABASE_URI)
        # The 'connect' method will raise an exception if connection fails.
        connection = engine.connect()
        connection.close()
        print("Database connection successful.")
    except Exception as e:
        print(f"Error: Could not connect to the database.")
        print(f"Please check your .env file and ensure PostgreSQL is running.")
        print(f"Details: {e}")
        return # Exit the script if connection fails

    print("Creating tables...")
    try:
        # This command checks for existing tables and creates only the missing ones.
        Base.metadata.create_all(engine)
        print("Tables created successfully (or already exist).")
        print("You can now connect to the 'postgres' database to see the new tables.")
    except Exception as e:
        print(f"An error occurred during table creation: {e}")

if __name__ == "__main__":
    main()