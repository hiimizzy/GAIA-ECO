import streamlit as st
import requests
import pandas as pd
import os
from datetime import datetime
from dotenv import load_dotenv

# CONFIGURAÇÃO DA PÁGINA

st.set_page_config(
    page_title="Qualidade do Ar",
    layout="centered"
)

# CARREGAR VARIÁVEIS DE AMBIENTE

load_dotenv()
WAQI_TOKEN = os.getenv("WAQI_TOKEN")

if not WAQI_TOKEN:
    st.error("Token WAQI não encontrado. Verifique o arquivo .env")
    st.stop()

# CONFIGURAÇÕES

CITY_URL = "https://api.waqi.info/feed/@8490/"  # Parque D. Pedro II
DATA_PATH = "data/dataset.csv"

# FUNÇÕES DA API E BANCO DE DADOS

def fetch_air_quality():
    url = f"{CITY_URL}?token={WAQI_TOKEN}"
    response = requests.get(url, timeout=10)
    data = response.json()

    if data.get("status") != "ok":
        st.error("Erro ao acessar a API WAQI")
        return None

    iaqi = data["data"]["iaqi"]
    row = {
        "timestamp": datetime.now(),
        "aqi": data["data"]["aqi"],
        "pm25": iaqi.get("pm25", {}).get("v"),
        "pm10": iaqi.get("pm10", {}).get("v"),
        "no2": iaqi.get("no2", {}).get("v"),
        "o3": iaqi.get("o3", {}).get("v"),
        "co": iaqi.get("co", {}).get("v"),
        "so2": iaqi.get("so2", {}).get("v"),
        "temp": iaqi.get("t", {}).get("v"),
        "humidity": iaqi.get("h", {}).get("v"),
    }
    return pd.DataFrame([row])

def save_data(df_new):
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    if not os.path.exists(DATA_PATH) or os.stat(DATA_PATH).st_size == 0:
        df_new.to_csv(DATA_PATH, index=False)
        return df_new

    df_old = pd.read_csv(DATA_PATH)
    df_all = pd.concat([df_old, df_new], ignore_index=True)
    df_all.to_csv(DATA_PATH, index=False)
    return df_all

# FUNÇÃO PARA CLASSIFICAR O AQI

def classificar_aqi(aqi):
    if aqi <= 50:
        return "Boa", "🟢"
    elif aqi <= 100:
        return "Moderada", "🟡"
    elif aqi <= 150:
        return "Ruim para Sensíveis", "🟠"
    elif aqi <= 200:
        return "Ruim", "🔴"
    else:
        return "Muito Ruim", "🟣"


# INTERFACE STREAMLIT

st.title("🌫️>⩊< Qualidade do Ar — Parque D. Pedro II (SP)")
st.markdown("Dados em tempo real da estação oficial e histórico local.")
st.divider()

# Barra lateral
with st.sidebar:
    st.header("🧭 Navegação")
    st.markdown("- **Relatos da Comunidade**\n- **Dashboard XAI (LSTM + SHAP)**")
    st.divider()
    st.caption("O botão abaixo busca os dados mais recentes na API oficial (WAQI) e salva no histórico local.")

# Coleta de dados
if st.button("📡 Coletar dados agora", use_container_width=True):
    with st.spinner("Buscando dados na API WAQI..."):
        df_new = fetch_air_quality()
        
    if df_new is not None:
        df_all = save_data(df_new)
        st.success("Dados coletados e salvos com sucesso!")
        st.rerun() # Recarrega a tela para atualizar os gráficos

# VISUALIZAR OS DADOS
if os.path.exists(DATA_PATH) and os.stat(DATA_PATH).st_size > 0:
    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    
    # Pega o registro mais recente para os cards
    ultimo_registro = df.sort_values("timestamp").iloc[-1]
    aqi_atual = int(ultimo_registro["aqi"])
    status, emoji = classificar_aqi(aqi_atual)

    # --- MÉTRICAS PRINCIPAIS (CARDS) ---
    st.subheader("📍 Situação Atual")
    col1, col2, col3, col4 = st.columns(4)
    
    # Exibe as métricas com formatação amigável
    col1.metric("AQI Atual", aqi_atual, help="Índice de Qualidade do Ar")
    col2.metric("Status", f"{emoji} {status}")
    
    # Verifica se o valor existe antes de exibir (evita erro se a API não retornar)
    pm25_val = ultimo_registro["pm25"]
    col3.metric("PM2.5", f"{pm25_val:.1f}" if pd.notna(pm25_val) else "N/A")
    
    temp_val = ultimo_registro["temp"]
    col4.metric("Temp.", f"{temp_val:.1f}°C" if pd.notna(temp_val) else "N/A")

    st.divider()

    # --- GRÁFICOS ---
    st.subheader("📈 Evolução Histórica")
    
    # Filtro rápido para o usuário não se perder se o histórico for muito grande
    opcao_periodo = st.selectbox("Filtrar período:", ["Todo o histórico", "Últimos 7 dias", "Últimas 24 horas"])
    
    df_grafico = df.copy()
    if opcao_periodo == "Últimas 24 horas":
        df_grafico = df[df["timestamp"] >= (df["timestamp"].max() - pd.Timedelta(days=1))]
    elif opcao_periodo == "Últimos 7 dias":
        df_grafico = df[df["timestamp"] >= (df["timestamp"].max() - pd.Timedelta(days=7))]

    # Gráfico 1: Linha do AQI
    st.markdown("**Índice de Qualidade do Ar (AQI)**")
    st.line_chart(df_grafico.set_index("timestamp")["aqi"], color="#2196f3")

    # Gráfico 2: Comparativo de Particulados
    st.markdown("**Partículas Suspensas (PM2.5 e PM10)**")
    # O Streamlit gera um gráfico com múltiplas linhas automaticamente se passarmos um DataFrame
    colunas_poluentes = ["pm25", "pm10"]
    st.line_chart(df_grafico.set_index("timestamp")[colunas_poluentes], color=["#ff4b4b", "#ffa500"])

    st.divider()

    # --- DADOS BRUTOS (Escondidos no expander para não poluir a tela) ---
    with st.expander("📄 Ver tabela com dados brutos"):
        st.dataframe(
            df.sort_values("timestamp", ascending=False), 
            use_container_width=True,
            hide_index=True
        )
        
else:
    st.info("Nenhum dado coletado ainda. Clique no botão acima para iniciar o monitoramento.")