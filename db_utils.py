# db_utils.py
import os
from sqlalchemy import create_engine, MetaData, Table, Column, Integer, String, Float, Text, DateTime
from sqlalchemy.sql import func

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///data.db")

# sqlite requires connect_args for check_same_thread when used in multiple threads
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args, future=True)
metadata = MetaData()

ocr_results = Table(
    "ocr_results", metadata,
    Column("id", Integer, primary_key=True),
    Column("timestamp", DateTime, server_default=func.now()),
    Column("input_type", String(64)),
    Column("filename", String(255)),
    Column("raw_text", Text),
    Column("label", String(64)),
    Column("value", Float),
    Column("img_path", String(512))
)

def init_db():
    metadata.create_all(engine)

def save_record(record: dict):
    with engine.begin() as conn:
        conn.execute(ocr_results.insert().values(**record))

def fetch_recent(limit=50):
    with engine.connect() as conn:
        res = conn.execute(ocr_results.select().order_by(ocr_results.c.id.desc()).limit(limit))
        rows = [dict(r) for r in res.mappings()]
    return rows
