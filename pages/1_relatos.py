import os
import uuid
from datetime import datetime

import pandas as pd
import streamlit as st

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

# ──────────────────────────────────────────────────────────────
# UI — FORMULÁRIO
# ──────────────────────────────────────────────────────────────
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

# ──────────────────────────────────────────────────────────────
# UI — VISUALIZAÇÃO
# ──────────────────────────────────────────────────────────────
df = load_reports()

if df.empty:
    st.info("Ainda não há relatos. Seja o primeiro a contribuir!")
    st.stop()

st.subheader(f"📊 {len(df)} relato(s) recebido(s)")

# Filtros
col_f1, col_f2 = st.columns(2)
with col_f1:
    filtro_cat = st.multiselect(
        "Filtrar por categoria",
        options=sorted(df["categoria"].dropna().unique().tolist()),
        default=None,
    )
with col_f2:
    filtro_bairro = st.text_input("Filtrar por bairro (contém)").strip().lower()

df_view = df.copy()
if filtro_cat:
    df_view = df_view[df_view["categoria"].isin(filtro_cat)]
if filtro_bairro:
    df_view = df_view[
        df_view["bairro"].fillna("").str.lower().str.contains(filtro_bairro)
    ]

# Métricas resumo
m1, m2, m3 = st.columns(3)
m1.metric("Total de relatos", len(df_view))
m2.metric("Intensidade média", f"{df_view['intensidade'].mean():.1f}" if not df_view.empty else "—")
m3.metric("Bairros distintos", df_view["bairro"].nunique() if not df_view.empty else 0)

# Tabela
st.dataframe(
    df_view.sort_values("timestamp", ascending=False)[
        ["timestamp", "nome", "bairro", "categoria", "intensidade", "relato", "sintomas"]
    ],
    use_container_width=True,
    hide_index=True,
)

# Gráfico de barras por categoria
if not df_view.empty:
    st.subheader("Distribuição por categoria")
    st.bar_chart(df_view["categoria"].value_counts())

    st.subheader("Intensidade média por bairro")
    media_bairro = (
        df_view.groupby("bairro")["intensidade"].mean().sort_values(ascending=False)
    )
    st.bar_chart(media_bairro)