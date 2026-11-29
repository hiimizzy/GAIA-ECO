import os
import uuid
from datetime import datetime

import pandas as pd
import streamlit as st

# ──────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Relatos da Comunidade",
    page_icon="💬",
    layout="centered",
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS_PATH = os.path.join(BASE_DIR, "data", "community_reports.csv")

COLUMNS = [
    "id", "timestamp", "nome", "bairro", "categoria",
    "intensidade", "relato", "sintomas",
]

# ──────────────────────────────────────────────────────────────
# PERSISTÊNCIA
# ──────────────────────────────────────────────────────────────
def load_reports() -> pd.DataFrame:
    if os.path.exists(REPORTS_PATH) and os.path.getsize(REPORTS_PATH) > 0:
        df = pd.read_csv(REPORTS_PATH, parse_dates=["timestamp"])
        # garante todas as colunas (compatibilidade futura)
        for col in COLUMNS:
            if col not in df.columns:
                df[col] = None
        return df[COLUMNS]
    return pd.DataFrame(columns=COLUMNS)


def save_report(entry: dict) -> None:
    os.makedirs(os.path.dirname(REPORTS_PATH), exist_ok=True)
    df = load_reports()
    new_row = pd.DataFrame([entry])
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(REPORTS_PATH, index=False)


# ──────────────────────────────────────────────────────────────
# UI — HEADER
# ──────────────────────────────────────────────────────────────
st.title("💬 Relatos da Comunidade")
st.markdown(
    "Este é um espaço colaborativo: compartilhe o que você está sentindo "
    "ou observando na sua região. Os relatos ajudam a cruzar a **percepção "
    "humana** com os dados da estação do Parque D. Pedro II."
)

# FORMULÁRIO

st.subheader("📝 Enviar um relato")

with st.form("form_relato", clear_on_submit=True):
    col1, col2 = st.columns(2)

    with col1:
        nome = st.text_input("Nome (ou apelido)", max_chars=60)
        bairro = st.text_input("Bairro / região", max_chars=80,
                               placeholder="Ex.: Sé, Ipiranga, Liberdade…")

    with col2:
        categoria = st.selectbox(
            "Tipo de relato",
            [
                "Qualidade do ar (fumaça, poeira, odor)",
                "Sintomas respiratórios",
                "Alergia / irritação",
                "Atividade física ao ar livre",
                "Outro",
            ],
        )
        intensidade = st.slider(
            "Como você percebe a intensidade? (1 = leve, 5 = forte)",
            min_value=1, max_value=5, value=3,
        )

    relato = st.text_area(
        "Conte seu relato",
        max_chars=500,
        placeholder="Ex.: Hoje pela manhã o ar estava muito seco, senti coceira no nariz e na garganta…",
    )

    sintomas = st.multiselect(
        "Você sentiu algum destes sintomas? (opcional)",
        [
            "Tosse", "Espirros", "Falta de ar", "Irritação nos olhos",
            "Dor de cabeça", "Cansaço", "Nenhum",
        ],
    )

    submitted = st.form_submit_button("✅ Enviar relato")

    if submitted:
        if not relato.strip():
            st.error("Por favor, escreva o seu relato antes de enviar.")
        else:
            entry = {
                "id": str(uuid.uuid4())[:8],
                "timestamp": datetime.now(),
                "nome": nome.strip() or "Anônimo",
                "bairro": bairro.strip() or "Não informado",
                "categoria": categoria,
                "intensidade": intensidade,
                "relato": relato.strip(),
                "sintomas": "; ".join(sintomas) if sintomas else "",
            }
            save_report(entry)
            st.success("Relato enviado com sucesso! Obrigado por contribuir 💚")
            st.balloons()

st.divider()


# streamlit run pages/1_relatos.py