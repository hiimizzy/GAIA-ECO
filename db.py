import os
import sqlite3
from datetime import datetime

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "data", "gaia_eco.db")


def _get_conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Cria as tabelas"""
    with _get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS air_quality (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                aqi INTEGER,
                pm25 REAL,
                pm10 REAL,
                o3 REAL,
                no2 REAL,
                co REAL,
                so2 REAL,
                temp REAL,
                humidity REAL
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_air_quality_ts
            ON air_quality(timestamp)
        """)
        conn.commit()


def insert_air_quality(row: dict) -> None:
    """Insere um registro de qualidade do ar."""
    with _get_conn() as conn:
        conn.execute("""
            INSERT INTO air_quality
            (timestamp, aqi, pm25, pm10, o3, no2, co, so2, temp, humidity)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            row.get("timestamp", datetime.now()).isoformat()
                if isinstance(row.get("timestamp"), datetime)
                else str(row.get("timestamp", datetime.now())),
            row.get("aqi"),
            row.get("pm25"),
            row.get("pm10"),
            row.get("o3"),
            row.get("no2"),
            row.get("co"),
            row.get("so2"),
            row.get("temp"),
            row.get("humidity"),
        ))
        conn.commit()


def load_air_quality(limit: int = None) -> pd.DataFrame:
    """Retorna o histórico como DataFrame (ordenado por timestamp)."""
    with _get_conn() as conn:
        query = "SELECT * FROM air_quality ORDER BY timestamp ASC"
        if limit:
            query = f"""
                SELECT * FROM (
                    SELECT * FROM air_quality ORDER BY timestamp DESC LIMIT {int(limit)}
                ) ORDER BY timestamp ASC
            """
        df = pd.read_sql_query(query, conn)

    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def last_n_aqi(n: int) -> pd.Series:
    """Retorna os últimos N valores de AQI (para o modelo)."""
    df = load_air_quality(limit=n)
    return df["aqi"]


def migrate_from_csv(csv_path: str) -> int:
    """Migra data/dataset.csv para o SQLite (executa uma vez)."""
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return 0

    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    with _get_conn() as conn:
        # evita duplicar migração
        cur = conn.execute("SELECT COUNT(*) FROM air_quality")
        if cur.fetchone()[0] > 0:
            return 0

        for _, r in df.iterrows():
            conn.execute("""
                INSERT INTO air_quality
                (timestamp, aqi, pm25, pm10, o3, no2, co, so2, temp, humidity)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                r["timestamp"].isoformat(),
                r.get("aqi"),
                r.get("pm25"),
                r.get("pm10"),
                r.get("o3"),
                r.get("no2"),
                r.get("co"),
                r.get("so2"),
                r.get("temp"),
                r.get("humidity"),
            ))
        conn.commit()
    return len(df)