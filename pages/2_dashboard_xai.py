# dashboard_xai.py - COM SHAP KERNEL EXPLAINER 

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import shap
import os
import requests
import joblib
from datetime import datetime, timedelta
from dotenv import load_dotenv
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# CONFIGURAÇÃO DA PÁGINA
st.set_page_config(page_title="GAYA ECO - Monitoramento e IA", layout="wide")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AIR_QUALITY_CSV_PATH = os.path.join(
    BASE_DIR, 'data', 'air_quality_sp.csv'
    )

HISTORY_PATH = os.path.join(
    BASE_DIR, 'data', 'dataset.csv'
)

# 1. CARREGAR MODELO E SCALER
@st.cache_resource
def load_model_and_scaler():
    model = load_model('model.keras')
    window_size = model.input_shape[1]

    try:
        scaler = joblib.load('scaler.pkl')
    except FileNotFoundError:
        st.warning("scaler.pkl não encontrado. Recriando a partir do CSV original...")
        df_raw = pd.read_csv(AIR_QUALITY_CSV_PATH)
        temp = df_raw['aqi'].values

        def df_to_X_y(data, w):
            X = []
            for i in range(len(data) - w):
                X.append([[x] for x in data[i:i+w]])
            return np.array(X)

        X_full = df_to_X_y(temp, window_size)
        X_flat = X_full.reshape(-1, 1)
        scaler = MinMaxScaler()
        scaler.fit(X_flat)
        st.success("Scaler recriado com sucesso!")

    return model, scaler

model, scaler = load_model_and_scaler()
WINDOW_SIZE = model.input_shape[1]


# 2. CONFIGURAÇÕES DA API
load_dotenv()

try:
    WAQI_TOKEN = st.secrets["WAQI_TOKEN"]
except (KeyError, FileNotFoundError):
    WAQI_TOKEN = os.getenv("WAQI_TOKEN", "")

if not WAQI_TOKEN:
    st.error("Token WAQI não configurado.")
    st.stop()

CITY_URL = "https://api.waqi.info/feed/brazil/sao-paulo/parque-d.pedro-ii/"
HISTORY_PATH = "data/dataset.csv"

# 3. FUNÇÕES DE COLETA E HISTÓRICO
def fetch_current_data():
    response = requests.get(CITY_URL, params={"token": WAQI_TOKEN}, timeout=10)
    data = response.json()
    if data.get("status") != "ok":
        raise Exception(f"Erro na API: {data.get('data')}")

    iaqi = data["data"]["iaqi"]
    row = {
        "timestamp": datetime.now(),
        "aqi": data["data"]["aqi"],
        "pm25": iaqi.get("pm25", {}).get("v"),
        "pm10": iaqi.get("pm10", {}).get("v"),
        "o3": iaqi.get("o3", {}).get("v"),
        "no2": iaqi.get("no2", {}).get("v"),
        "temp": iaqi.get("t", {}).get("v"),
        "humidity": iaqi.get("h", {}).get("v"),
    }
    return row

def update_history():
    os.makedirs("data", exist_ok=True)
    new_row = fetch_current_data()
    df_new = pd.DataFrame([new_row])

    if os.path.exists(HISTORY_PATH) and os.path.getsize(HISTORY_PATH) > 0:
        df_old = pd.read_csv(HISTORY_PATH, parse_dates=['timestamp'])
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new

    df_all.to_csv(HISTORY_PATH, index=False)

    aqi_series = df_all['aqi'].values[-WINDOW_SIZE:]
    if len(aqi_series) < WINDOW_SIZE:
        pad = [aqi_series[0]] * (WINDOW_SIZE - len(aqi_series))
        aqi_series = np.concatenate([pad, aqi_series])

    return aqi_series.reshape(-1, 1)

def preprocess_input(raw_seq):
    flat = raw_seq.reshape(-1, 1)
    scaled_flat = scaler.transform(flat)
    return scaled_flat.reshape(1, WINDOW_SIZE, 1)

# 4. EXPLAINER SHAP - KERNEL EXPLAINER
@st.cache_resource
def load_shap_explainer():
    try:
        df_raw = pd.read_csv(AIR_QUALITY_CSV_PATH)
        temp = df_raw['aqi'].values

        def build_windows(data, w):
            X = []
            for i in range(len(data) - w):
                X.append([[x] for x in data[i:i+w]])
            return np.array(X)

        X_all = build_windows(temp, WINDOW_SIZE)
        idx = np.random.choice(len(X_all), min(100, len(X_all)), replace=False)
        background = X_all[idx]

        bg_flat = background.reshape(-1, 1)
        bg_scaled_flat = scaler.transform(bg_flat)
        bg_scaled = bg_scaled_flat.reshape(background.shape)
        background_2d = bg_scaled.reshape(-1, WINDOW_SIZE)
    except Exception as e:
        st.warning(f"Erro ao carregar background real: {e}. Usando aleatório.")
        background_2d = np.random.randn(100, WINDOW_SIZE)

    def model_predict(data_2d):
        X_3d = data_2d.reshape(-1, WINDOW_SIZE, 1)
        return model.predict(X_3d, verbose=0).flatten()

    explainer = shap.KernelExplainer(model_predict, background_2d)
    return explainer

explainer = load_shap_explainer()

# FUNÇÃO AUXILIAR PARA COR DO RISCO
def classificar_risco(prev):
    if prev > 150: return "ALTO", "🔴"
    elif prev > 100: return "MÉDIO", "🟡"
    else: return "BAIXO", "🟢"

# -------------------------------------------------------------------------
# 5. DASHBOARD PRINCIPAL
# -------------------------------------------------------------------------
st.title("🧠 Inteligência Artificial e Qualidade do Ar")
st.markdown("""
    Nesta tela, nossa Inteligência Artificial (IA) analisa os dados do passado para prever o futuro. 
    Abaixo, você pode ver a previsão para a próxima hora e **entender o porquê** dessa previsão.
""")
st.divider()

# Barra lateral com o botão de atualizar
with st.sidebar:
    if st.button("🔄 Atualizar previsão", use_container_width=True):
        st.rerun()
    st.caption("O sistema busca os dados mais recentes da API e roda o modelo preditivo.")

# Coleta de dados e previsão
with st.spinner("Analisando os dados e gerando previsão..."):
    raw_seq = update_history()
    X_input = preprocess_input(raw_seq)
    prediction = model.predict(X_input, verbose=0)[0, 0]

aqi_atual = raw_seq[-1][0]
risco, emoji_risco = classificar_risco(prediction)

# --- CARDS DE MÉTRICAS PRINCIPAIS ---
st.subheader("Resumo da Situação")
col1, col2, col3 = st.columns(3)

col1.metric("AQI Agora", f"{aqi_atual:.0f}", help="O índice de qualidade do ar atual.")
col2.metric("Previsão (Próxima Hora)", f"{prediction:.1f}", help="O que a IA prevê para daqui a 1 hora.")
col3.metric("Nível de Atenção", f"{emoji_risco} {risco}", help="Baseado na previsão da IA.")

# Barra colorida para reforçar o risco visualmente
if risco == "ALTO":
    st.error(f"⚠️ **Alerta:** A previsão indica qualidade do ar RUIM para a próxima hora. Evite atividades físicas ao ar livre.")
elif risco == "MÉDIO":
    st.warning(f"⚠️ **Atenção:** A qualidade do ar pode piorar. Pessoas sensíveis devem tomar cuidado.")
else:
    st.success("✅ **Tudo certo:** A previsão indica que a qualidade do ar deve se manter boa ou aceitável.")

st.divider()

# --- GRÁFICO DO HISTÓRICO ---
st.subheader("📈 O que a IA usou para prever?")
st.markdown(f"A IA olhou para o comportamento do ar nas **últimas {WINDOW_SIZE} horas** para fazer o cálculo:")

timestamps = [datetime.now() - timedelta(hours=i) for i in range(WINDOW_SIZE-1, -1, -1)]
df_hist = pd.DataFrame({"Horário": timestamps, "AQI": raw_seq.flatten()})
st.line_chart(df_hist.set_index("Horário"), color="#2196f3")

st.divider()

# --- EXPLICABILIDADE SHAP ---
st.subheader("🔍 Mas afinal, por que a IA previu isso?")
st.markdown("""
    A Inteligência Artificial não é uma caixa-preta. Clique no botão abaixo para o modelo 
    nos contar **quais momentos do passado** mais influenciaram a previsão de agora.
""")

#---------------------------------------------------------------------
if st.button("🔍 Explicar esta previsão (pode levar até 30s)", type="primary"):
    with st.spinner("Calculando a influência de cada hora passada (SHAP)..."):
        instance_2d = X_input.reshape(1, WINDOW_SIZE)
        shap_values_2d = explainer.shap_values(instance_2d)
        
        if isinstance(shap_values_2d, list):
            shap_vals = shap_values_2d[0][0]
        else:
            shap_vals = shap_values_2d[0]
        input_vals = X_input[0, :, 0]

    # Criando rótulos amigáveis: "Agora", "Há 1h", "Há 2h"...
    horas_atras = []
    for i in range(WINDOW_SIZE-1, -1, -1):
        if i == 0:
            horas_atras.append("Agora")
        else:
            horas_atras.append(f"Há {i}h")
    
    df_shap = pd.DataFrame({
        "Momento": horas_atras,
        "Contribuição SHAP": shap_vals
    })

    # GRÁFICO COLORIDO (Verde ajuda, Vermelho piora)
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ['#ff4b4b' if val > 0 else '#00cc96' for val in df_shap["Contribuição SHAP"]]
    ax.bar(df_shap["Momento"], df_shap["Contribuição SHAP"], color=colors)
    
    ax.set_ylabel("Impacto na Previsão")
    ax.set_title("Como os momentos passados influenciaram a previsão?")
    ax.axhline(0, color='black', linewidth=0.8)
    
    # Remove as bordas superior e direita para ficar mais limpo
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    st.pyplot(fig)

    # RESUMO EM TEXTO SIMPLES
    st.markdown("### 🗣️ Traduzindo o gráfico:")
    
    # Filtra contribuições significativas (ignora ruídos quase zero)
    limite = 0.0001
    pos = df_shap[df_shap["Contribuição SHAP"] > limite].sort_values("Contribuição SHAP", ascending=False)
    neg = df_shap[df_shap["Contribuição SHAP"] < -limite].sort_values("Contribuição SHAP")

    col_ruim, col_bom = st.columns(2)
    
    with col_ruim:
        st.error("**O que piorou a previsão (Barras Vermelhas):**")
        if not pos.empty:
            # Pega até as 3 maiores contribuições positivas
            top_pos = pos.head(3)["Momento"].tolist()
            st.markdown(f"A piora do ar foi influenciada principalmente pelo que aconteceu **{', '.join(top_pos)}**.")
        else:
            st.markdown("Nenhum momento do passado puxou o AQI para cima.")

    with col_bom:
        st.success("**O que ajudou a melhorar o ar (Barras Verdes):**")
        if not neg.empty:
            # Pega até as 3 maiores contribuições negativas
            top_neg = neg.head(3)["Momento"].tolist()
            st.markdown(f"A melhora do ar foi influenciada pelo que aconteceu **{', '.join(top_neg)}**.")
        else:
            st.markdown("Nenhum momento do passado ajudou a reduzir a poluição nesta previsão.")

    # Tabela escondida para quem for muito curioso
    with st.expander("Ver dados exatos"):
        st.dataframe(df_shap, use_container_width=True, hide_index=True)