# collect_data.py
import os
from datetime import datetime

import pandas as pd
import requests
from dotenv import load_dotenv

from db import init_db, insert_air_quality, load_air_quality, migrate_from_csv

# Carrega .env ANTES de qualquer coisa 
load_dotenv()

WAQI_TOKEN = os.getenv("WAQI_TOKEN")
CITY_URL = "https://api.waqi.info/feed/brazil/sao-paulo/parque-d.pedro-ii/" 
CSV_LEGACY_PATH = "data/dataset.csv"


# Inicialização do banco 
def bootstrap():
    """Cria tabelas e migra CSV legado (uma única vez)."""
    init_db()
    migrated = migrate_from_csv(CSV_LEGACY_PATH)
    if migrated:
        print(f"✅ {migrated} registros migrados de CSV para SQLite.")

#--------------------------------------------------------
# coleta
def fetch_data() -> dict:
    """Busca dados atuais da API WAQI e retorna dict."""
    if not WAQI_TOKEN:
        raise RuntimeError("WAQI_TOKEN não configurado no arquivo .env")

    response = requests.get(
        CITY_URL,
        params={"token": WAQI_TOKEN},
        timeout=10,
    )
    data = response.json()

    if data.get("status") != "ok":
        raise Exception(f"Erro na API WAQI: {data.get('data')}")

    iaqi = data["data"]["iaqi"]
    return {
        "timestamp": datetime.now(),
        "aqi": data["data"]["aqi"],
        "pm25": iaqi.get("pm25", {}).get("v"),
        "pm10": iaqi.get("pm10", {}).get("v"),
        "o3": iaqi.get("o3", {}).get("v"),
        "no2": iaqi.get("no2", {}).get("v"),
        "co": iaqi.get("co", {}).get("v"),
        "so2": iaqi.get("so2", {}).get("v"),
        "temp": iaqi.get("t", {}).get("v"),
        "humidity": iaqi.get("h", {}).get("v"),
    }


# salvar
def save_data(row: dict) -> pd.DataFrame:
    """Insere um registro no SQLite e retorna o histórico."""
    insert_air_quality(row)
    return load_air_quality()


# ==================================
if __name__ == "__main__":
    bootstrap()
    row = fetch_data()
    df = save_data(row)
    print(f"✅ Dados coletados com sucesso: {datetime.now()}")
    print(f"   Total no banco: {len(df)} registros")