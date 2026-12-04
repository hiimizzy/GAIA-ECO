# app.py
import streamlit as st

st.set_page_config(
    page_title="GAIA ECO - Monitoramento Ambiental",
    page_icon="🌿",
    layout="centered",
)

st.title("🌿 Bem-vindo ao GAIA ECO")
st.markdown("---")

# ── Introdução ──────────────────────────────────────────────
st.markdown("""
### Por que monitorar a qualidade do ar?
Respirar ar limpo é um direito básico, mas muitas vezes invisível.
A poluição atmosférica e as queimadas afetam diretamente a nossa saúde,
especialmente de crianças, idosos e pessoas com problemas respiratórios.
""")

# Aviso de saúde 
st.warning("""
### ⚠️ Por que isso importa para a sua saúde?
A exposição prolongada à poluição do ar está associada a:
- **Problemas respiratórios** (asma, bronquite, tosse crônica)
- **Doenças cardiovasculares** (aumento de pressão e risco de infarto)
- **Irritação nos olhos, nariz e garganta**
- **Piora da qualidade de vida** de crianças e idosos

**Fique atento aos sinais do seu corpo** e consulte um médico se
sentir sintomas persistentes. Respire com consciência. 💚
""")
# ================================================================
st.subheader("💡 Dicas para se proteger da poluição do ar")
col1, col2 = st.columns(2)

with col1:
    st.success("""
    **🏠 Em dias com ar ruim:**
    - Mantenha janelas fechadas
    - Use umidificador ou bacia com água
    - Evite exercícios ao ar livre
    - Hidrate-se bastante
    """)
    st.info("""
    **👶 Grupos mais vulneráveis:**
    - Crianças e idosos
    - Gestantes
    - Pessoas com asma/DPOC
    - Quem tem alergias respiratórias
    """)

with col2:
    st.info("""
    **🚗 Como reduzir sua emissão:**
    - Prefira transporte público ou bicicleta
    - Evite queimar lixo ou folhas
    - Reduza o uso de carro em dias críticos
    - Plante árvores e apoie áreas verdes
    """)
    st.success("""
    **🩺 Quando procurar ajuda:**
    - Falta de ar persistente
    - Tosse com mais de 3 dias
    - Chiado no peito
    - Irritação ocular intensa
    """)

# functions
st.markdown("---")
st.markdown("### 🛠️ O que você encontra por aqui?")

col1, col2 = st.columns(2)

with col1:
    st.info("""
    **📊 Coleta de Dados**
    Veja os dados da estação oficial, a evolução histórica do AQI e
    o comparativo dos principais poluentes.
    """)
    st.success("""
    **🧠 Previsão com IA**
    Nossa IA (LSTM) prevê o AQI da próxima hora com base nas últimas
    horas de dados coletados.
    """)

with col2:
    st.warning("""
    **🔍 Explicabilidade (XAI)**
    Não entregamos apenas números. Usamos SHAP para mostrar *por que*
    a qualidade do ar está piorando ou melhorando.
    """)
    st.success("""
    **🌱 Educação Ambiental**
    Dicas, avisos e orientações para que você possa se proteger e
    contribuir para um ar mais limpo.
    """)

st.markdown("---")
st.markdown("### 🧭 Como navegar?")
st.markdown("""
Utilize o **menu lateral esquerdo** para explorar o sistema:

1. **Coleta de Dados:** Busque os dados mais recentes da estação oficial.
2. **Dashboard XAI:** Veja a previsão da IA e as explicações detalhadas.
""")

st.markdown("---")
st.caption("Desenvolvido por: Isabela Araujo, Pedro Henrique A. Ribeiro, Rodrigo Gadelha e Samya Rodrigues.")
st.caption("Projeto acadêmico focado em Saúde Ambiental e Tecnologia.")