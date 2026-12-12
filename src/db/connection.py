"""Open a database connection using DATABASE_URL from .env."""
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def get_conn(register_vectors=False):
    """register_vectors=True lets numpy arrays be used as pgvector values."""
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set: copy .env.example to .env and fill it in.")
    conn = psycopg.connect(url, connect_timeout=10)
    if register_vectors:
        from pgvector.psycopg import register_vector
        register_vector(conn)
    return conn
