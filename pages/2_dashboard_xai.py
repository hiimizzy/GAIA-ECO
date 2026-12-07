
# ============================================================
# GAIA ECO - DASHBOARD DE INTELIGÊNCIA ARTIFICIAL E XAI
# LSTM + SHAP KernelExplainer
# ============================================================

import os
from pathlib import Path
from datetime import datetime, timedelta

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
import joblib
import shap

from dotenv import load_dotenv
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler


# ============================================================
# 1. CONFIGURAÇÃO DA PÁGINA E CAMINHOS
# ============================================================

st.set_page_config(
    page_title="GAIA ECO - Monitoramento e IA",
    layout="wide"
)

# A localização deste arquivo é:
# air_quality/pages/dashboard_xai.py
#
# Portanto, parent.parent retorna a raiz air_quality.

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

MODEL_PATH = BASE_DIR / "model.keras"
SCALER_PATH = BASE_DIR / "scaler.pkl"

# CSV original utilizado como referência para o modelo e SHAP
TRAINING_DATA_PATH = DATA_DIR / "dataset.csv"

# Histórico operacional separado do conjunto de treinamento
HISTORY_PATH = DATA_DIR / "live_history.csv"

DATA_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CARREGAMENTO DO MODELO E SCALER
# ============================================================

@st.cache_resource
def load_model_and_scaler():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado: {MODEL_PATH}"
        )

    if not TRAINING_DATA_PATH.exists():
        raise FileNotFoundError(
            f"CSV de treinamento não encontrado: "
            f"{TRAINING_DATA_PATH}"
        )

    model = load_model(str(MODEL_PATH))

    window_size = model.input_shape[1]

    if SCALER_PATH.exists():

        scaler = joblib.load(str(SCALER_PATH))

    else:

        st.warning(
            "scaler.pkl não encontrado. "
            "O scaler será reconstruído usando o CSV original. "
            "Isso pressupõe que o scaler foi originalmente "
            "ajustado com os mesmos dados e procedimento."
        )

        df_raw = pd.read_csv(TRAINING_DATA_PATH)

        if "aqi" not in df_raw.columns:
            raise ValueError(
                "O CSV original precisa possuir a coluna 'aqi'."
            )

        temp = pd.to_numeric(
            df_raw["aqi"], errors="coerce"
        ).dropna().values.reshape(-1, 1)

        if len(temp) == 0:
            raise ValueError(
                "Não existem valores AQI válidos no CSV."
            )

        scaler = MinMaxScaler()
        scaler.fit(temp)

    return model, scaler


try:

    model, scaler = load_model_and_scaler()

    WINDOW_SIZE = model.input_shape[1]

except Exception as e:

    st.error(f"Erro ao carregar modelo ou scaler: {e}")
    st.stop()


# ============================================================
# 3. CONFIGURAÇÃO DA API WAQI
# ============================================================

load_dotenv(dotenv_path=BASE_DIR / ".env")

try:

    WAQI_TOKEN = st.secrets["WAQI_TOKEN"]

except (KeyError, FileNotFoundError):

    WAQI_TOKEN = os.getenv("WAQI_TOKEN", "")


CITY_URL = (
    "https://api.waqi.info/feed/"
    "brazil/sao-paulo/parque-d.pedro-ii/"
)


# ============================================================
# 4. FUNÇÕES DE COLETA DE DADOS
# ============================================================

def fetch_current_data():

    if not WAQI_TOKEN:
        raise ValueError("Token WAQI não configurado.")

    response = requests.get(
        CITY_URL,
        params={"token": WAQI_TOKEN},
        timeout=15
    )

    response.raise_for_status()

    data = response.json()

    if data.get("status") != "ok":
        raise Exception(
            f"Erro retornado pela WAQI: {data.get('data')}"
        )

    iaqi = data["data"].get("iaqi", {})

    row = {

        "timestamp": datetime.now(),

        "aqi": data["data"]["aqi"],

        "pm25": iaqi.get("pm25", {}).get("v"),

        "pm10": iaqi.get("pm10", {}).get("v"),

        "o3": iaqi.get("o3", {}).get("v"),

        "no2": iaqi.get("no2", {}).get("v"),

        "temp": iaqi.get("t", {}).get("v"),

        "humidity": iaqi.get("h", {}).get("v")

    }

    return row


# ============================================================
# 5. CARREGAMENTO DO HISTÓRICO
# ============================================================

def load_historical_data():

    # Prioriza o histórico operacional, se existir.

    if HISTORY_PATH.exists():

        df = pd.read_csv(HISTORY_PATH)

        if "aqi" not in df.columns:
            raise ValueError(
                "O histórico operacional não possui a coluna AQI."
            )

        return df

    # Se ainda não existe histórico operacional,
    # utiliza o CSV original como referência inicial.

    if not TRAINING_DATA_PATH.exists():

        raise FileNotFoundError(
            "Não foi encontrado nenhum histórico de qualidade do ar."
        )

    df = pd.read_csv(TRAINING_DATA_PATH)

    if "aqi" not in df.columns:

        raise ValueError(
            "O dataset.csv precisa possuir a coluna 'aqi'."
        )

    return df


# ============================================================
# 6. ATUALIZAÇÃO DO HISTÓRICO
# ============================================================

def update_history():

    df_all = load_historical_data()

    api_available = False

    try:

        new_row = fetch_current_data()

        df_new = pd.DataFrame([new_row])

        # Mantém somente registros com AQI válido.

        df_all = pd.concat(
            [df_all, df_new],
            ignore_index=True
        )

        df_all["aqi"] = pd.to_numeric(
            df_all["aqi"],
            errors="coerce"
        )

        df_all = df_all.dropna(subset=["aqi"])

        # Salva o histórico operacional separadamente.

        df_all.to_csv(
            HISTORY_PATH,
            index=False
        )

        api_available = True

    except Exception as e:

        st.warning(
            f"Não foi possível atualizar os dados pela WAQI: {e}. "
            "Será utilizado o último histórico disponível. "
            "Esses dados não devem ser interpretados como medições atuais."
        )

    # Extrai a sequência mais recente de AQI.

    aqi_series = pd.to_numeric(
        df_all["aqi"],
        errors="coerce"
    ).dropna().values

    if len(aqi_series) == 0:

        raise ValueError(
            "Não existem dados AQI válidos para realizar a previsão."
        )

    if len(aqi_series) < WINDOW_SIZE:

        st.warning(
            f"O histórico possui apenas {len(aqi_series)} "
            f"registros válidos. O modelo necessita de "
            f"{WINDOW_SIZE} registros. "
            "A previsão utilizará preenchimento dos valores iniciais."
        )

        pad = np.repeat(
            aqi_series[0],
            WINDOW_SIZE - len(aqi_series)
        )

        aqi_series = np.concatenate(
            [pad, aqi_series]
        )

    aqi_series = aqi_series[-WINDOW_SIZE:]

    return aqi_series.reshape(-1, 1), api_available


# ============================================================
# 7. PRÉ-PROCESSAMENTO
# ============================================================

def preprocess_input(raw_seq):

    flat = raw_seq.reshape(-1, 1)

    scaled_flat = scaler.transform(flat)

    return scaled_flat.reshape(
        1,
        WINDOW_SIZE,
        1
    )


# ============================================================
# 8. EXPLAINER SHAP - BACKGROUND REAL
# ============================================================

@st.cache_resource
def load_shap_explainer():

    if not TRAINING_DATA_PATH.exists():

        raise FileNotFoundError(
            "Não foi encontrado o dataset.csv para "
            "construir o background do SHAP."
        )

    df_raw = pd.read_csv(TRAINING_DATA_PATH)

    if "aqi" not in df_raw.columns:

        raise ValueError(
            "O dataset.csv não possui a coluna 'aqi'."
        )

    temp = pd.to_numeric(
        df_raw["aqi"],
        errors="coerce"
    ).dropna().values

    if len(temp) <= WINDOW_SIZE:

        raise ValueError(
            "O dataset.csv não possui registros suficientes "
            "para construir as janelas do SHAP."
        )

    # Constrói janelas temporais com os dados originais.

    X_all = []

    for i in range(len(temp) - WINDOW_SIZE):

        X_all.append(
            temp[i:i + WINDOW_SIZE]
        )

    X_all = np.array(X_all)

    # Seleciona até 100 janelas reais.

    rng = np.random.default_rng(42)

    n_background = min(100, len(X_all))

    indices = rng.choice(
        len(X_all),
        size=n_background,
        replace=False
    )

    background = X_all[indices]

    # Aplica o mesmo scaler utilizado pelo LSTM.

    bg_flat = background.reshape(-1, 1)

    bg_scaled_flat = scaler.transform(bg_flat)

    bg_scaled = bg_scaled_flat.reshape(
        background.shape
    )

    background_2d = bg_scaled.reshape(
        -1,
        WINDOW_SIZE
    )

    # Função que permite ao SHAP consultar o modelo.

    def model_predict(data_2d):

        X_3d = data_2d.reshape(
            -1,
            WINDOW_SIZE,
            1
        )

        predictions = model.predict(
            X_3d,
            verbose=0
        )

        return predictions.flatten()

    explainer = shap.KernelExplainer(
        model_predict,
        background_2d
    )

    return explainer


try:

    explainer = load_shap_explainer()

except Exception as e:

    st.error(
        f"Não foi possível inicializar a explicabilidade SHAP: {e}"
    )

    st.stop()


# ============================================================
# 9. CLASSIFICAÇÃO DO RISCO
# ============================================================

def classificar_risco(prev):

    if prev > 150:

        return "ALTO", "🔴"

    elif prev > 100:

        return "MÉDIO", "🟡"

    else:

        return "BAIXO", "🟢"


# ============================================================
# 10. DASHBOARD PRINCIPAL
# ============================================================

st.title("Inteligência Artificial e Qualidade do Ar")

st.markdown("""
Nesta tela, nossa Inteligência Artificial analisa os dados
históricos de qualidade do ar para produzir uma previsão.

O sistema também utiliza técnicas de Inteligência Artificial
Explicável (XAI), permitindo identificar quais momentos do
histórico mais influenciaram o resultado.
""")

st.divider()


# ============================================================
# 11. BARRA LATERAL
# ============================================================

with st.sidebar:

    st.subheader("Controle do sistema")

    if st.button(
        "Atualizar previsão",
        use_container_width=True
    ):

        st.rerun()

    st.caption(
        "O sistema consulta a API WAQI e executa "
        "o modelo preditivo."
    )


# ============================================================
# 12. COLETA E PREVISÃO
# ============================================================

try:

    with st.spinner(
        "Analisando os dados e gerando previsão..."
    ):

        raw_seq, api_available = update_history()

        X_input = preprocess_input(raw_seq)

        prediction = model.predict(
            X_input,
            verbose=0
        )[0, 0]

except Exception as e:

    st.error(
        f"Não foi possível gerar a previsão: {e}"
    )

    st.stop()


aqi_atual = raw_seq[-1][0]

risco, emoji_risco = classificar_risco(prediction)


# ============================================================
# 13. RESUMO DA SITUAÇÃO
# ============================================================

st.subheader("Resumo da situação")

col1, col2, col3 = st.columns(3)

col1.metric(
    "AQI no último registro",
    f"{aqi_atual:.0f}"
)

col2.metric(
    "Previsão (próxima hora)",
    f"{prediction:.1f}"
)

col3.metric(
    "Nível de atenção",
    f"{emoji_risco} {risco}"
)


if api_available:

    st.success(
        "Consulta à API WAQI realizada nesta execução."
    )

else:

    st.warning(
        "Exibindo previsão baseada no último histórico disponível. "
        "Não foi possível confirmar dados atuais pela API."
    )


if risco == "ALTO":

    st.error(
        "A previsão indica um nível elevado de AQI. "
        "Recomenda-se atenção às condições ambientais."
    )

elif risco == "MÉDIO":

    st.warning(
        "A previsão indica necessidade de atenção "
        "às condições de qualidade do ar."
    )

else:

    st.success(
        "A previsão indica um nível de AQI dentro "
        "da faixa de atenção baixa."
    )


st.divider()


# ============================================================
# 14. HISTÓRICO UTILIZADO PELO MODELO
# ============================================================

st.subheader("O que a IA utilizou para realizar a previsão?")

st.markdown(
    f"O modelo analisou uma sequência de "
    f"**{WINDOW_SIZE} registros** de AQI."
)

timestamps = [
    datetime.now() - timedelta(
        hours=i
    )
    for i in range(WINDOW_SIZE - 1, -1, -1)
]

df_hist = pd.DataFrame({

    "Horário": timestamps,

    "AQI": raw_seq.flatten()

})

st.line_chart(
    df_hist.set_index("Horário"),
    color="#2196f3"
)


st.divider()


# ============================================================
# 15. EXPLICABILIDADE SHAP
# ============================================================

st.subheader(
    "Por que a Inteligência Artificial fez essa previsão?"
)

st.markdown("""
O SHAP é uma técnica de explicabilidade que permite analisar
a contribuição de cada entrada para a previsão do modelo.

Neste caso, ele avalia quais registros da sequência temporal
mais contribuíram para aumentar ou diminuir a saída prevista.

As contribuições são relativas ao comportamento do modelo,
não representam necessariamente uma relação causal com a poluição.
""")


if st.button(
    "Explicar esta previsão",
    type="primary"
):

    try:

        with st.spinner(
            "Calculando as contribuições SHAP..."
        ):

            instance_2d = X_input.reshape(
                1,
                WINDOW_SIZE
            )

            shap_values = explainer.shap_values(
                instance_2d,
                nsamples=100
            )

            if isinstance(shap_values, list):

                shap_values = shap_values[0]

            shap_vals = np.asarray(
                shap_values
            ).squeeze()

            shap_vals = shap_vals.reshape(-1)

            if len(shap_vals) != WINDOW_SIZE:

                raise ValueError(
                    "Formato inesperado dos valores SHAP."
                )

            # Valores originais da sequência de entrada.

            input_vals = raw_seq.flatten()

        # ----------------------------------------------------
        # RÓTULOS TEMPORAIS
        # ----------------------------------------------------

        horas_atras = []

        for i in range(WINDOW_SIZE - 1, -1, -1):

            if i == 0:

                horas_atras.append("Agora")

            else:

                horas_atras.append(
                    f"Há {i}h"
                )

        df_shap = pd.DataFrame({

            "Momento": horas_atras,

            "AQI observado": input_vals,

            "Contribuição SHAP": shap_vals

        })

        # ----------------------------------------------------
        # GRÁFICO SHAP
        # ----------------------------------------------------

        st.markdown(
            "### Influência dos registros históricos"
        )

        fig, ax = plt.subplots(
            figsize=(11, 4)
        )

        colors = [

            "#ff4b4b" if val > 0 else "#00cc96"

            for val in shap_vals

        ]

        ax.bar(
            df_shap["Momento"],
            df_shap["Contribuição SHAP"],
            color=colors
        )

        ax.set_ylabel(
            "Contribuição para a previsão"
        )

        ax.set_xlabel(
            "Registros temporais"
        )

        ax.set_title(
            "Contribuição de cada momento para a saída do modelo"
        )

        ax.axhline(
            0,
            color="black",
            linewidth=0.8
        )

        ax.spines["top"].set_visible(False)

        ax.spines["right"].set_visible(False)

        plt.xticks(rotation=0)

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        # ----------------------------------------------------
        # INTERPRETAÇÃO EM LINGUAGEM SIMPLES
        # ----------------------------------------------------

        st.markdown(
            "### Entendendo a explicação da IA"
        )

        st.markdown("""
**Como interpretar o gráfico:**

- Barras positivas (vermelhas): contribuíram para aumentar
  o valor previsto pelo modelo.
- Barras negativas (verdes): contribuíram para diminuir
  o valor previsto pelo modelo.
- Quanto maior a magnitude da contribuição, maior foi
  sua influência relativa na saída do modelo.
        """)

        limite = 0.0001

        pos = df_shap[
            df_shap["Contribuição SHAP"] > limite
        ].sort_values(
            "Contribuição SHAP",
            ascending=False
        )

        neg = df_shap[
            df_shap["Contribuição SHAP"] < -limite
        ].sort_values(
            "Contribuição SHAP"
        )

        col_ruim, col_bom = st.columns(2)

        with col_ruim:

            st.error(
                "**Contribuições que elevaram a previsão**"
            )

            if not pos.empty:

                top_pos = pos.head(3)

                for _, row in top_pos.iterrows():

                    st.write(
                        f"- {row['Momento']}: "
                        f"AQI observado de "
                        f"{row['AQI observado']:.1f}"
                    )

            else:

                st.write(
                    "Não foram identificadas contribuições "
                    "positivas relevantes."
                )

        with col_bom:

            st.success(
                "**Contribuições que reduziram a previsão**"
            )

            if not neg.empty:

                top_neg = neg.head(3)

                for _, row in top_neg.iterrows():

                    st.write(
                        f"- {row['Momento']}: "
                        f"AQI observado de "
                        f"{row['AQI observado']:.1f}"
                    )

            else:

                st.write(
                    "Não foram identificadas contribuições "
                    "negativas relevantes."
                )

        # ----------------------------------------------------
        # TABELA DETALHADA
        # ----------------------------------------------------

        with st.expander(
            "Consultar valores detalhados da explicação"
        ):

            st.dataframe(
                df_shap,
                use_container_width=True,
                hide_index=True
            )

    except Exception as e:

        st.error(
            f"Não foi possível gerar a explicação SHAP: {e}"
        )


# ============================================================
# 16. RODAPÉ E TRANSPARÊNCIA
# ============================================================

st.divider()

st.caption("""
GAIA ECO — Sistema Inteligente e Participativo de
Monitoramento de Queimadas, Qualidade do Ar e Saúde Ambiental.

Os dados utilizados nesta versão experimental são provenientes
da estação Parque Dom Pedro II, em São Paulo, por meio da API WAQI.

As previsões são experimentais e não substituem medições
oficiais da qualidade do ar.
""")
