import streamlit as st

# CONFIGURAÇÃO DA PÁGINA
st.set_page_config(
    page_title="GAIA ECO - Monitoramento Ambiental",
    page_icon="🌿",
    layout="centered"
)

# ==========================================
# CABEÇALHO / BOAS-VINDAS
# ==========================================
st.title("🌿 Bem-vindo ao GAIA ECO")
st.subheader("Sistema Inteligente e Participativo de Monitoramento da Qualidade do Ar")
st.markdown("---")

# ==========================================
# A IMPORTÂNCIA DO TEMA
# ==========================================
st.markdown("""
### Por que monitorar a qualidade do ar?
Respirar ar limpo é um direito básico, mas muitas vezes invisível. A poluição atmosférica e as queimadas afetam diretamente a nossa saúde, especialmente de crianças, idosos e pessoas com problemas respiratórios. 

O **GAIA ECO** nasceu da necessidade de levar informação acessível e atualizada para a população de **Redenção (PA)** e regiões próximas. Nosso objetivo é transformar dados complexos em alertas simples e ações preventivas.
""")

# -------------------------------------------------------
st.markdown("### 🛠️ O que você encontra por aqui?")

col1, col2 = st.columns(2)

with col1:
    st.info("""
    **📊 Dashboard e Previsões**
    Acompanhe o Índice de Qualidade do Ar (AQI) em tempo real e veja a previsão das próximas horas, gerada por Inteligência Artificial (LSTM).
    """)
    
    st.success("""
    **🧠 Explicabilidade (XAI)**
    Não entregamos apenas números. Usamos IA explicável (SHAP) para mostrar *por que* a qualidade do ar está piorando ou melhorando.
    """)

with col2:
    st.warning("""
    **💬 Participação da Comunidade**
    Você é a peça chave! Nosso formulário permite que moradores relatem sintomas ou avistamentos de fumaça, cruzando a percepção humana com os dados das máquinas.
    """)
    

st.markdown("---")

# ==========================================
# CHAMADA PARA AÇÃO (COMO USAR)
# ==========================================
st.markdown("### 🧭 Como navegar?")
st.markdown("""
Utilize o **menu lateral esquerdo** para explorar o sistema:

1. **Relatos da Comunidade:** Adicione sua percepção sobre o ar da sua região.
2. **Dashboard XAI:** Veja os dados da estação, as previsões da IA e as explicações detalhadas.
""")

# Rodapé discreto
st.markdown("---")
st.caption("Desenvolvido por: Isabela Araujo, Pedro Henrique A. Ribeiro, Rodrigo Gadelha e Samya Rodrigues.")
st.caption("Projeto acadêmico focado em Saúde Ambiental e Tecnologia.")